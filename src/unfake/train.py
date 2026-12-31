import json
import random
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .checkpoint import atomic_save, load_run, save_run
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


def fit(base, loaders, device, output, config, state, log):
    model = parallelize(base, device)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    history = state.get("history", [])
    best = max((row["auc"] for row in history), default=-1)
    best_weights = state.get("best_weights")
    if state:
        base.load_state_dict(state["model"])
        scaler.load_state_dict(state["scaler"])
        atomic_save(best_weights, output / NATIVE)
        random.setstate(state["random"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            for index, rng in enumerate(state["cuda_rng"][: torch.cuda.device_count()]):
                torch.cuda.set_rng_state(rng, index)
        log(f"Resuming after {len(history)} completed epochs.")

    for frozen, count in [(True, config["warmup"]), (False, config["epochs"])]:
        stage = "warmup" if frozen else "fine-tune"
        start = sum(row["stage"] == stage for row in history)
        if start == count:
            continue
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
        if start:
            optimizer.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["scheduler"])
            stale = state["stale"]
            if not frozen and stale >= 3:
                break
        for epoch in range(start, count):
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
                best_weights = {
                    k: v.detach().cpu().clone() for k, v in base.state_dict().items()
                }
                atomic_save(best_weights, output / NATIVE)
                log(f"Saved best checkpoint to {output / NATIVE}")
                stale = 0
            else:
                stale += 1
            if not frozen:
                schedule.step()
            save_run(
                output,
                config,
                history,
                base,
                best_weights,
                optimizer,
                schedule,
                scaler,
                stale,
            )
            log(f"Resume checkpoint saved to {output / 'latest.pt'}")
            if not frozen and stale >= 3:
                log("Early stopping after 3 epochs without improvement.")
                break
    return history


def train(
    data, output, *, batch_size=32, workers=2, warmup=3, epochs=10, resume_from=None
):
    """Train from scratch or resume from a completed epoch in latest.pt."""
    data, output = Path(data), Path(output)
    if warmup < 0 or epochs < 1:
        raise ValueError("Use nonnegative warmup and at least one fine-tuning epoch.")

    resume = Path(resume_from) if resume_from is not None else None
    same_run = (
        resume is not None and resume.resolve() == (output / "latest.pt").resolve()
    )
    output.mkdir(parents=True, exist_ok=same_run)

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
    config = {"batch_size": batch_size, "warmup": warmup, "epochs": epochs}
    state = load_run(resume, config, manifest)
    (output / "splits.json").write_text(json.dumps(manifest), encoding="utf-8")
    log(
        "Loading saved weights..." if state else "Loading pretrained EfficientNet-B0..."
    )
    model = UnfakeModel(pretrained=not state)
    if state and not same_run:
        atomic_save(state, output / "latest.pt")
        (output / "history.json").write_text(json.dumps(state["history"], indent=2))
    return fit(model, loaders, device, output, config, state, log)
