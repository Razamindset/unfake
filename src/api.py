import pickle
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from .heatmap import scan
from .images import prepare
from .model import NATIVE, load_model

MAX_BYTES = 10 * 1024 * 1024


app = FastAPI(title="Unfake")
WEIGHTS = Path("checkpoints") / NATIVE
EXAMPLES = Path("examples")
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


def samples():
    # Only expose supported images, never arbitrary paths supplied by a client.
    for folder in (EXAMPLES, EXAMPLES / "local"):
        if not folder.is_dir() or folder.is_symlink():
            continue
        for path in sorted(folder.iterdir()):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                yield path.relative_to(EXAMPLES).as_posix(), path


@app.get("/examples")
def examples():
    return [key for key, _ in samples()]


@app.get("/examples/{key:path}")
def example(key: str):
    path = dict(samples()).get(key)
    if path is None:
        raise HTTPException(404, "Example unavailable.")
    return FileResponse(path)


def summarize(scores):
    crops = [score for row in scores for score in row]
    ai = sum(score >= 0.5 for score in crops)
    real = len(crops) - ai
    verdict = "inconclusive" if ai == real else ("ai" if ai > real else "real")
    return {
        "verdict": verdict,
        "ai_score": sum(crops) / len(crops),
        "ai_votes": ai,
        "real_votes": real,
    }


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
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "Choose a valid JPEG, PNG or WebP image.") from None

    grid = scan(model, photo)
    result = summarize(grid["scores"])
    # Compare with the evaluation crop at native resolution, outside the vote.
    center_score = model(prepare(photo).unsqueeze(0)).sigmoid().item()
    result["center_score"] = center_score
    result["center_verdict"] = "ai" if center_score >= 0.5 else "real"
    if heatmap:
        result["heatmap"] = grid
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
