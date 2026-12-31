from pathlib import Path

import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .images import prepare

LABELS = {"nature": 0, "real": 0, "ai": 1, "fake": 1, "generated": 1}


def split_data(root: Path):
    seen, unseen = [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        parts = path.relative_to(root).parts
        generator, folders = parts[0], parts[1:-1]
        labels = {LABELS[f.lower()] for f in folders if f.lower() in LABELS}
        if len(labels) != 1:
            raise ValueError(
                f"Expected a single class folder under the generator for {path}"
            )
        group = unseen if generator.lower() == "imagenet_midjourney" else seen
        group.append((path, labels.pop(), generator))

    if not seen or not unseen:
        raise ValueError(
            "Point to Tiny GenImage with generator folders including imagenet_midjourney."
        )

    for generator in {g for _, _, g in seen + unseen}:
        if len({label for _, label, g in seen + unseen if g == generator}) != 2:
            raise ValueError(f"Missing real or AI images in {generator}")

    def split(rows, fraction):
        strata = [(generator, label) for _, label, generator in rows]
        return train_test_split(
            rows, test_size=fraction, random_state=42, stratify=strata
        )

    train, rest = split(seen, 0.25)
    validation, test = split(rest, 0.40)
    return {
        "train": train,
        "validation": validation,
        "seen": test,
        "midjourney": unseen,
    }


def init_worker(worker_id):
    # Avoid competing OpenCV thread pools in the loader processes.
    cv2.setNumThreads(1)


def make_loader(rows, batch_size, workers, device, *, reuse=False, **options):
    # Keep the number of crops per forward pass bounded during five-crop tests.
    if options.get("multi"):
        batch_size = max(1, batch_size // 5)
    return DataLoader(
        Images(rows, **options),
        batch_size=batch_size,
        shuffle=options.get("training", False),
        num_workers=workers,
        worker_init_fn=init_worker,
        persistent_workers=reuse and workers > 0,
        pin_memory=device == "cuda",
    )


class Images(Dataset):
    def __init__(self, rows, **options):
        self.rows = rows
        self.options = options

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, _ = self.rows[index]
        with Image.open(path) as image:
            return prepare(image, **self.options), float(label)
