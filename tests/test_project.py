import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from unfake import evaluate, train
from unfake.api import app
from unfake.images import prepare
from unfake.model import NATIVE, UnfakeModel


def test_native_crop():
    image = Image.new("RGB", (500, 400))
    image.paste("white", (138, 88, 362, 312))
    center = prepare(image)
    assert center.min() > 2
    crops = prepare(image, multi=True)
    assert crops.shape == (5, 3, 224, 224)
    assert torch.equal(crops[-1], center)
    assert crops[0].min() < 0
    assert prepare(Image.new("L", (19, 37))).shape == center.shape


def test_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("UNFAKE_CHECKPOINT", str(tmp_path / NATIVE))
    with TestClient(app) as client:
        for url in ("/", "/app.js", "/style.css"):
            assert client.get(url).status_code == 200
        assert client.get("/health").status_code == 503
        assert client.post("/predict", content=b"").status_code == 503


def test_training_to_api(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    data, run = tmp_path / "data", tmp_path / "run"
    for generator in ("imagenet_adm", "imagenet_midjourney"):
        for label, color in (("ai", "red"), ("nature", "green")):
            folder = data / generator / "train" / label
            folder.mkdir(parents=True)
            for i in range(10 if generator == "imagenet_adm" else 1):
                Image.new("RGB", (80, 96), color).save(folder / f"{i}.png")

    # Exercise both stages with the real architecture and no network downloads.
    monkeypatch.setattr(train, "UnfakeModel", lambda pretrained: UnfakeModel())
    history = train.train(data, run, workers=0, warmup=1, epochs=1)
    assert len(history) == 2
    splits = json.loads((run / "splits.json").read_text())
    assert [len(rows) for rows in splits.values()] == [15, 3, 2, 2]
    assert all("midjourney" in path for path in splits["midjourney"])
    report = evaluate.evaluate(data, run, workers=0, stress=True)
    assert set(report["jpeg"]) == {"90", "70", "50", "30"}
    assert "five_crop" in report
    assert json.loads((run / "metrics.json").read_text()) == report

    monkeypatch.setenv("UNFAKE_CHECKPOINT", str(run / NATIVE))
    with TestClient(app) as client:
        assert client.get("/health").is_success
        assert client.post("/predict", content=b"invalid").status_code == 422
        assert (
            client.post("/predict", content=bytes(10 * 1024**2 + 1)).status_code == 413
        )
        raw = (data / splits["seen"][0]).read_bytes()
        score = client.post("/predict", content=raw).json()["ai_score"]
        assert score == pytest.approx(
            float(np.load(run / "seen.npz")["scores"][0]), abs=1e-5
        )
