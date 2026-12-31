import random

import cv2
import numpy as np
import torch
from torchvision.transforms.functional import normalize, to_tensor

SIZE = 224


def jpeg(pixels, quality):
    bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    _, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def augment(crop):
    if random.random() < 0.5:
        crop = cv2.flip(crop, 1)
    if random.random() < 0.15:
        size = random.choice([3, 5])
        crop = cv2.GaussianBlur(crop, (size, size), 0)
    if random.random() < 0.5:
        crop = jpeg(crop, random.randint(30, 95))
    return crop


def tensor(crop):
    return normalize(to_tensor(crop), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def prepare(image, *, training=False, quality=None, multi=False):
    pixels = np.asarray(image.convert("RGB"))
    if quality:
        pixels = jpeg(pixels, quality)

    # Only reflect missing borders. Resizing can erase generation artifacts.
    h, w = pixels.shape[:2]
    dy, dx = max(0, SIZE - h), max(0, SIZE - w)
    pixels = cv2.copyMakeBorder(
        pixels, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_REFLECT_101
    )
    bottom, right = pixels.shape[0] - SIZE, pixels.shape[1] - SIZE
    y, x = bottom // 2, right // 2
    if training:
        y, x = random.randint(0, bottom), random.randint(0, right)
    crop = pixels[y : y + SIZE, x : x + SIZE]
    if multi:
        corners = [
            tensor(pixels[i : i + SIZE, j : j + SIZE])
            for i in (0, bottom)
            for j in (0, right)
        ]
        return torch.stack([*corners, tensor(crop)])
    return tensor(augment(crop) if training else crop)
