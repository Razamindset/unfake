from io import BytesIO

import torch
from fastapi.testclient import TestClient
from PIL import Image

from unfake import api
from unfake.model import NATIVE, UnfakeModel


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
        monkeypatch.setattr(api, "MAX_BYTES", 5)
        assert client.post("/predict", content=b"123456").status_code == 413
    api.detector.cache_clear()
