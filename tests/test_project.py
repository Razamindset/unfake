import json

import numpy as np
import torch
from PIL import Image

from unfake import evaluate, train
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


def test_training_and_evaluation(tmp_path, monkeypatch, capsys):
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
    history = train.train(data, run, batch_size=8, workers=0, warmup=1, epochs=1)
    logs = capsys.readouterr().out
    assert logs.index("Batch 1/2") < logs.index("Batch 2/2") < logs.index("Validating")
    assert "Validation batch 1/1" in logs
    assert "Saved best checkpoint" in logs
    assert "Fine-tune epoch 1/1" in logs
    assert len(history) == 2
    splits = json.loads((run / "splits.json").read_text())
    assert [len(rows) for rows in splits.values()] == [15, 3, 2, 2]
    assert all("midjourney" in path for path in splits["midjourney"])
    report = evaluate.evaluate(data, run, workers=0, stress=True)
    assert set(report["jpeg"]) == {"90", "70", "50", "30"}
    assert "five_crop" in report
    assert json.loads((run / "metrics.json").read_text()) == report

    assert (run / NATIVE).is_file()
    for name in ("seen", "midjourney"):
        with np.load(run / f"{name}.npz") as results:
            scores = results["scores"]
            assert len(scores) == len(splits[name])
            assert np.all((scores >= 0) & (scores <= 1))
