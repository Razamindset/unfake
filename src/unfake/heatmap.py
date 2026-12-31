"""Score overlapping windows separately from the center-crop prediction."""

from math import ceil

import numpy as np
import torch
from PIL import Image

from .images import SIZE, prepare

MAX_SIDE = 1800
STRIDE = 180


def offsets(length):
    # Spread the windows evenly so the last one always meets the far edge.
    end = max(0, length - SIZE)
    return np.linspace(0, end, ceil(end / STRIDE) + 1).round().astype(int).tolist()


@torch.inference_mode()
def scan(model, image):
    # Bound CPU work to 100 crops. Only the exploratory map uses this resize.
    resized = max(image.size) > MAX_SIDE
    if resized:
        image = image.copy()
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

    width, height = image.size
    xs, ys = offsets(width), offsets(height)
    scores = []
    for y in ys:
        # Batch one row at a time. prepare() reflects borders on small crops.
        patches = [
            prepare(image.crop((x, y, min(x + SIZE, width), min(y + SIZE, height))))
            for x in xs
        ]
        scores.append(model(torch.stack(patches)).sigmoid().tolist())

    return {
        "width": width,
        "height": height,
        "size": SIZE,
        "resized": resized,
        "xs": xs,
        "ys": ys,
        "scores": scores,
    }
