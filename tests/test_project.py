import json

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor

from unfake import evaluate, train
from unfake.dataset import make_loader
from unfake.images import prepare
from unfake.model import NATIVE, UnfakeModel


def test_native_crop():
    image = Image.new("RGB", (500, 400))
    image.paste("white", (138, 88, 362, 312))
    center = prepare(image)
    assert center.dtype == torch.uint8
    assert center.min() == 255
    crops = prepare(image, multi=True)
    assert crops.shape == (5, 3, 224, 224)
    assert torch.equal(crops[-1], center)
    assert crops[0].min() == 0
    assert prepare(Image.new("L", (19, 37))).shape == center.shape


def test_model_normalization():
    image = Image.new("RGB", (224, 224), (21, 128, 253))
    model = UnfakeModel()
    model.net = torch.nn.Identity()
    expected = normalize(to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    torch.testing.assert_close(model(prepare(image)[None])[0], expected)
    assert not model.state_dict()  # Normalization adds no checkpoint keys.


def test_kaggle_loader_settings():
    loader = make_loader([], 256, 4, "cuda", reuse=True)
    assert loader.batch_size == 256
    assert loader.pin_memory and loader.persistent_workers
    multi = make_loader([], 256, 0, "cuda", multi=True)
    assert multi.batch_size == 51
    assert not multi.persistent_workers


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
    logs = capsys.readouterr()
    assert "Warmup epoch 1/1" in logs.err
    assert "loss=" in logs.err
    assert "Validation" in logs.err
    assert "Saved best checkpoint" in logs.out
    if not torch.cuda.is_available():
        assert logs.out.count("First batch processed | cpu=8") == 2
    assert "Fine-tune epoch 1/1" in logs.err
    saved_logs = (run / "progress.log").read_text(encoding="utf-8")
    assert saved_logs == logs.out
    assert saved_logs.index("waiting for the first batch") < saved_logs.index(
        "batch 1/2"
    )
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


def test_resume_mid_finetune(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "UnfakeModel", lambda pretrained: UnfakeModel())
    data = tmp_path / "data"
    for label in ("ai", "nature"):
        folder = data / label
        folder.mkdir(parents=True)
        Image.new("RGB", (224, 224), "green").save(folder / "image.png")
    rows = [
        (data / label / "image.png", i, "adm")
        for i, label in enumerate(("ai", "nature"))
    ]
    monkeypatch.setattr(
        train, "split_data", lambda root: {"train": rows, "validation": rows}
    )
    options = {"workers": 0, "warmup": 1, "epochs": 2}
    expected = train.train(data, tmp_path / "full", **options)
    original = train.train_epoch

    def interrupt(*args):
        if "Fine-tune epoch 2" in args[-2]:
            raise KeyboardInterrupt
        return original(*args)

    monkeypatch.setattr(train, "train_epoch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train.train(data, tmp_path / "partial", **options)
    monkeypatch.setattr(train, "train_epoch", original)
    latest = tmp_path / "partial/latest.pt"
    result = train.train(data, tmp_path / "continued", resume_from=latest, **options)
    assert result == expected
    full = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    resumed = torch.load(tmp_path / "continued/latest.pt", weights_only=True)
    for key, tensor in full["model"].items():
        assert torch.equal(tensor, resumed["model"][key])
