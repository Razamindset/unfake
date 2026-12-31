import pickle
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from .heatmap import scan
from .images import prepare
from .model import NATIVE, load_model

MAX_BYTES = 10 * 1024 * 1024


app = FastAPI(title="Unfake")
WEIGHTS = Path("checkpoints") / NATIVE
lock = Lock()


@lru_cache(maxsize=1)
def detector(modified):
    # Only read a completed checkpoint, and reload it when the file changes.
    try:
        return load_model(WEIGHTS)
    except (
        RuntimeError,
        OSError,
        EOFError,
        ValueError,
        TypeError,
        pickle.UnpicklingError,
    ):
        raise HTTPException(
            503, "Could not load the model. Check the weights file."
        ) from None


def get_model():
    if not WEIGHTS.is_file():
        raise HTTPException(503, "Waiting for model weights")
    with lock:
        return detector(WEIGHTS.stat().st_mtime_ns)


@app.get("/health")
def health():
    get_model()
    return {"ready": True}


@torch.inference_mode()
def score(data, heatmap=False):
    model = get_model()
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            w, h = image.size
            # Bound both decoded memory and the padded crop buffer.
            if w * h > 20_000_000 or max(w, h) > 32 * min(w, h):
                raise HTTPException(
                    413, "Use an image up to 20 MP and 32:1 in either direction."
                )
            if getattr(image, "is_animated", False):
                raise HTTPException(422, "Choose a still image.")
            # Match the orientation used by browser previews, including phone photos.
            photo = ImageOps.exif_transpose(image)
            tensor = prepare(photo)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "Choose a valid JPEG, PNG or WebP image.") from None

    logit = model(tensor.unsqueeze(0))
    result = {"ai_score": logit.sigmoid().item()}
    if heatmap:
        result["heatmap"] = scan(model, photo)
    return result


@app.post("/predict")
async def predict(request: Request, heatmap: bool = False):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose a file up to 10 MiB.")
        data.extend(chunk)
    return await run_in_threadpool(score, data, heatmap)


app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))
