import json
import random
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .dataset import make_loader, split_data
from .evaluate import metrics, predict
from .model import NATIVE, UnfakeModel, parallelize


def first_batch(model, images, log):
    # Each replica runs this hook after its forward pass.
    counts = {}

    def record_batch(module, inputs, output):
        counts[str(output.device)] = len(output)

    base = model.module if isinstance(model, nn.DataParallel) else model
    with base.register_forward_hook(record_batch):
        logits = model(images)
    split = ", ".join(f"{device}={size}" for device, size in sorted(counts.items()))
    log(f"First batch processed | {split}")
    return logits


def train_epoch(model, loader, optimizer, device, scaler, description, log):
    total = torch.zeros((), device=device)
    seen = 0
    log(f"{description} | waiting for the first batch")
    progress = tqdm(loader, desc=description, unit="batch", mininterval=1)
    for step, (images, labels) in enumerate(progress, 1):
        if step == 1:
            log(f"Loaded {len(images)} images | starting first training step")
        optimizer.zero_grad(set_to_none=True)
        logits = first_batch(model, images, log) if step == 1 else model(images)
        # Smooth the two targets to 0.05 and 0.95 to reduce overconfidence.
        targets = labels.to(device, dtype=torch.float32, non_blocking=True) * 0.9 + 0.05
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach() * len(images)
        seen += len(images)
        if step == 1 or step % 10 == 0 or step == len(loader):
            loss_text = f"{total.item() / seen:.4f}"
            progress.set_postfix(loss=loss_text, refresh=False)
            if step == 1 or step % 100 == 0 or step == len(loader):
                log(f"{description} | batch {step}/{len(loader)} | loss {loss_text}")
    return total.item() / seen


def fit(base, loaders, device, checkpoint, warmup, epochs, log):
    model = parallelize(base, device)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best = -1
    history = []
    for frozen, count in [(True, warmup), (False, epochs)]:
        base.net.features.requires_grad_(not frozen)
        groups = [
            {
                "params": base.net.classifier.parameters(),
                "lr": 1e-3 if frozen else 5e-4,
            }
        ]
        if not frozen:
            groups.append({"params": base.net.features.parameters(), "lr": 1e-4})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=count)
        stale = 0
        stage = "warmup" if frozen else "fine-tune"
        for epoch in range(count):
            model.train()
            if frozen:
                base.net.features.eval()  # Freeze batch statistics during warmup.
            description = f"{stage.capitalize()} epoch {epoch + 1}/{count}"
            loss = train_epoch(
                model, loaders["train"], optimizer, device, scaler, description, log
            )
            log("Validating...")
            scores = metrics(*predict(model, loaders["validation"]))
            history.append({"loss": loss, "stage": stage, **scores})
            log(
                f"Validation AUC {scores['auc']:.4f} | accuracy {scores['accuracy']:.2%}",
            )
            if scores["auc"] > best:
                best = scores["auc"]
                torch.save(base.state_dict(), checkpoint)
                log(f"Saved best checkpoint to {checkpoint}")
                stale = 0
            else:
                stale += 1
            if not frozen:
                schedule.step()
                if stale >= 3:
                    log("Early stopping after 3 epochs without improvement.")
                    break
    return history


def train(data, output, *, batch_size=32, workers=2, warmup=3, epochs=10):
    """Train in a new run directory and return validation metrics by epoch."""
    data, output = Path(data), Path(output)
    if warmup < 0 or epochs < 1:
        raise ValueError("Use nonnegative warmup and at least one fine-tuning epoch.")

    output.mkdir(parents=True, exist_ok=False)

    def log(message):
        print(message, flush=True)
        with (output / "progress.log").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Preparing dataset from {data} on {device}...")
    splits = split_data(data)
    log(
        f"Training images {len(splits['train']):,} | validation images {len(splits['validation']):,}"
        f" | batch size {batch_size} | workers {workers}",
    )
    loaders = {
        name: make_loader(
            rows, batch_size, workers, device, reuse=True, training=name == "train"
        )
        for name, rows in splits.items()
        if name in ("train", "validation")
    }
    manifest = {
        name: [p.relative_to(data).as_posix() for p, _, _ in rows]
        for name, rows in splits.items()
    }
    (output / "splits.json").write_text(json.dumps(manifest), encoding="utf-8")

    checkpoint = output / NATIVE
    log("Loading pretrained EfficientNet-B0...")
    model = UnfakeModel(pretrained=True)
    history = fit(model, loaders, device, checkpoint, warmup, epochs, log)
    (output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return history
