from io import BytesIO

import torch
from fastapi.testclient import TestClient
from PIL import Image

from unfake import api
from unfake.heatmap import scan
from unfake.model import NATIVE, UnfakeModel


def test_majority_overrides_average():
    result = api.summarize([[0.49, 0.49, 1.0]])
    assert result["ai_score"] > 0.5
    assert result["verdict"] == "real"
    assert (result["real_votes"], result["ai_votes"]) == (2, 1)
    assert api.summarize([[0.0], [0.51], [0.51]])["verdict"] == "ai"
    assert api.summarize([[0.5, 0.2]])["verdict"] == "inconclusive"
    assert api.summarize([[0.5]])["verdict"] == "ai"


def test_center_prediction_is_independent(monkeypatch):
    # A bright center between four dark crop centers must not add a fifth vote.
    def model(batch):
        return batch[:, 0, 112, 112].float() - 127

    monkeypatch.setattr(api, "get_model", lambda: model)
    for width, height in [(320, 240), (2400, 600), (90, 90)]:
        photo = Image.new("RGB", (width, height))
        photo.putpixel((width // 2, height // 2), (255, 255, 255))
        image = BytesIO()
        photo.save(image, format="PNG")
        result = api.score(image.getvalue(), heatmap=True)
        assert result["center_verdict"] == "ai" and result["center_score"] > 0.99
        grid = result["heatmap"]
        assert result["ai_votes"] + result["real_votes"] == len(grid["xs"]) * len(grid["ys"])
        if width == 90:
            assert result["verdict"] == "ai" and result["ai_votes"] == 1
        else:
            assert result["verdict"] == "real" and result["ai_votes"] == 0


def test_upload_and_model_detection(tmp_path, monkeypatch):
    path = tmp_path / NATIVE
    monkeypatch.setattr(api, "WEIGHTS", path)
    torch.set_num_threads(2)
    with TestClient(api.app) as client:
        for url in ("/", "/style.css", "/app.js"):
            assert client.get(url).is_success
        assert client.get("/health").status_code == 503
        torch.save(UnfakeModel().state_dict(), path)
        assert client.get("/health").is_success
        assert client.post("/predict", content=b"bad").status_code == 422
        image = BytesIO()
        Image.new("RGB", (320, 240)).save(image, format="JPEG")
        response = client.post("/predict", content=image.getvalue())
        assert 0 <= response.json()["ai_score"] <= 1
        mapped = client.post("/predict?heatmap=true", content=image.getvalue()).json()
        grid = mapped.pop("heatmap")
        assert mapped == response.json()
        assert mapped.pop("center_verdict") in ("ai", "real")
        assert 0 <= mapped.pop("center_score") <= 1
        assert mapped == api.summarize(grid["scores"])
        assert grid["xs"] == [0, 96]
        assert grid["ys"] == [0, 16]
        monkeypatch.setattr(api, "MAX_BYTES", 5)
        assert client.post("/predict", content=b"123456").status_code == 413
    api.detector.cache_clear()


def test_scan_alignment_and_size_limit():
    # A bright right edge should produce higher scores only on the right.
    def brightness(batch):
        assert batch.shape[1:] == (3, 224, 224)
        return batch.float().mean((1, 2, 3)) / 255

    image = Image.new("RGB", (1254, 1254))
    image.paste("white", (1030, 0, 1254, 1254))
    result = scan(brightness, image)
    assert len(result["xs"]) == len(result["ys"]) == 7
    assert all(row[0] == 0.5 < row[-1] for row in result["scores"])
    large = scan(brightness, Image.new("RGB", (3600, 300)))
    assert large["resized"] and large["width"] == 1800
    assert len(large["xs"]) == 10 and large["ys"] == [0]
    small = scan(brightness, Image.new("L", (100, 100)))
    assert small["scores"] == [[0.5]]
