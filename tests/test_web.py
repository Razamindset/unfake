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
        assert mapped == response.json() == api.summarize(grid["scores"])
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
