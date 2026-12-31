import hashlib
import json
import random

import torch


def atomic_save(value, path):
    # An interrupted write must leave the previous checkpoint usable.
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_run(path, config, manifest):
    files = json.dumps(manifest, sort_keys=True).encode()
    config["split_digest"] = hashlib.sha256(files).hexdigest()
    if path is None:
        return {}
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "config" not in state:
        raise ValueError("Resume requires latest.pt, not the best model weights.")
    if state["config"] != config:
        raise ValueError(
            "Use the original dataset, batch size, warmup and epoch count."
        )
    return state


def save_run(
    output, config, history, model, best_weights, optimizer, scheduler, scaler, stale
):
    # Include the best model so a single file works in a fresh Kaggle session.
    state = {
        "config": config,
        "history": history,
        "model": model.state_dict(),
        "best_weights": best_weights,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "stale": stale,
        "random": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    atomic_save(state, output / "latest.pt")
    (output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
