import json
import random
from pathlib import Path
from time import monotonic

import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import Images, split_data
from .evaluate import metrics, predict
from .model import NATIVE, UnfakeModel


def train_epoch(model, loader, optimizer, device, scaler):
    total = 0.0
    model.train()
    if not next(model.net.features.parameters()).requires_grad:
        model.net.features.eval()  # Freeze batch statistics during warmup.
    batches = len(loader)
    seen = 0
    start = monotonic()
    for step, (images, labels) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            logits = model(images.to(device)).float()
        # Smooth the two targets to 0.05 and 0.95 to reduce overconfidence.
        targets = labels.float().to(device) * 0.9 + 0.05
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach().item() * len(images)
        seen += len(images)
        if step == 1 or step == batches or step % max(1, batches // 10) == 0:
            elapsed = monotonic() - start
            print(
                f"  Batch {step}/{batches} | loss {total / seen:.4f} | {elapsed:.0f}s elapsed",
                flush=True,
            )
    return total / seen


def fit(model, loaders, device, checkpoint, warmup, epochs):
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best = -1
    history = []
    for frozen, count in [(True, warmup), (False, epochs)]:
        model.net.features.requires_grad_(not frozen)
        groups = [
            {
                "params": model.net.classifier.parameters(),
                "lr": 1e-3 if frozen else 5e-4,
            }
        ]
        if not frozen:
            groups.append({"params": model.net.features.parameters(), "lr": 1e-4})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=count)
        stale = 0
        stage = "warmup" if frozen else "fine-tune"
        for epoch in range(count):
            print(f"{stage.capitalize()} epoch {epoch + 1}/{count}", flush=True)
            loss = train_epoch(model, loaders["train"], optimizer, device, scaler)
            print("Validating...", flush=True)
            scores = metrics(*predict(model, loaders["validation"], device))
            history.append({"loss": loss, "stage": stage, **scores})
            print(
                f"Validation AUC {scores['auc']:.4f} | accuracy {scores['accuracy']:.2%}",
                flush=True,
            )
            if scores["auc"] > best:
                best = scores["auc"]
                torch.save(model.state_dict(), checkpoint)
                print(f"Saved best checkpoint to {checkpoint}", flush=True)
                stale = 0
            else:
                stale += 1
            if not frozen:
                schedule.step()
                if stale >= 3:
                    print("Early stopping after 3 epochs without improvement.", flush=True)
                    break
    return history


def train(data, output, *, batch_size=32, workers=2, warmup=3, epochs=10):
    """Train in a new run directory and return validation metrics by epoch."""
    data, output = Path(data), Path(output)
    if warmup < 0 or epochs < 1:
        raise ValueError("Use nonnegative warmup and at least one fine-tuning epoch.")

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Preparing dataset from {data} on {device}...", flush=True)
    splits = split_data(data)
    print(
        f"Training images {len(splits['train']):,} | validation images {len(splits['validation']):,}"
        f" | batch size {batch_size} | workers {workers}",
        flush=True,
    )
    loaders = {
        name: DataLoader(
            Images(rows, training=name == "train"),
            shuffle=name == "train",
            batch_size=batch_size,
            num_workers=workers,
        )
        for name, rows in splits.items()
        if name in ("train", "validation")
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        name: [p.relative_to(data).as_posix() for p, _, _ in rows]
        for name, rows in splits.items()
    }
    (output / "splits.json").write_text(json.dumps(manifest), encoding="utf-8")

    checkpoint = output / NATIVE
    print("Loading pretrained EfficientNet-B0...", flush=True)
    model = UnfakeModel(pretrained=True).to(device)
    history = fit(model, loaders, device, checkpoint, warmup, epochs)
    (output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return history
