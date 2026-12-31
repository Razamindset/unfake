import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .dataset import Images, split_data
from .model import NATIVE, load_model


@torch.inference_mode()
def predict(model, loader, device, phase="Validation"):
    model.eval()
    labels, scores = [], []
    batches = len(loader)
    for step, (images, target) in enumerate(loader, 1):
        # Average probabilities across crops, never across different images.
        batch = len(images)
        logits = model(images.reshape(-1, *images.shape[-3:]).to(device))
        scores.extend(logits.sigmoid().view(batch, -1).mean(1).tolist())
        labels.extend(target.tolist())
        if step == 1 or step == batches or step % max(1, batches // 4) == 0:
            print(f"  {phase} batch {step}/{batches}", flush=True)
    return np.array(labels), np.array(scores)


def metrics(labels, scores, threshold=0.5):
    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0
    )
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def evaluate(data, output, *, batch_size=32, workers=2, stress=False):
    """Score the best checkpoint on both test sets and save the report."""
    data, output = Path(data), Path(output)
    splits = split_data(data)
    saved = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    for name, rows in splits.items():
        if saved[name] != [p.relative_to(data).as_posix() for p, _, _ in rows]:
            raise ValueError(
                f"{name} split changed. Use the original training dataset."
            )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(output / NATIVE).to(device)

    def run(name, **options):
        dataset = Images(splits[name], **options)
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
        phase = f"{name} (five crops)" if options.get("multi") else name
        return predict(model, loader, device, phase)

    report = {}
    for name in ("seen", "midjourney"):
        labels, scores = run(name)
        np.savez(output / f"{name}.npz", labels=labels, scores=scores)
        report[name] = metrics(labels, scores)
        print(name, report[name], flush=True)
        if name == "seen":
            generators = np.array([g for _, _, g in splits[name]])
            report["generators"] = {
                g: metrics(labels[generators == g], scores[generators == g])
                for g in np.unique(generators)
            }

    if stress:
        report["five_crop"] = metrics(*run("midjourney", multi=True))
        report["jpeg"] = {}
        for quality in (90, 70, 50, 30):
            print("JPEG quality", quality, flush=True)
            report["jpeg"][str(quality)] = {
                name: metrics(*run(name, quality=quality))
                for name in ("seen", "midjourney")
            }

    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
