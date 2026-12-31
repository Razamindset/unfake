import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from .images import prepare
from .model import NATIVE, load_model

MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("UNFAKE_CHECKPOINT", f"checkpoints/{NATIVE}"))
    app.state.checkpoint = path.name
    app.state.model = load_model(path) if path.is_file() else None
    yield


app = FastAPI(title="Unfake", lifespan=lifespan)


@app.get("/health")
def health():
    if app.state.model is None:
        raise HTTPException(503, "Model weights are missing. See README.md for setup.")
    return {"ready": True, "checkpoint": app.state.checkpoint}


@torch.inference_mode()
def score(data):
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
            tensor = prepare(image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "Choose a valid JPEG, PNG or WebP image.") from None

    logit = app.state.model(tensor.unsqueeze(0))
    return {"ai_score": logit.sigmoid().item()}


@app.post("/predict")
async def predict(request: Request):
    health()
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose a file up to 10 MiB.")
        data.extend(chunk)
    return await run_in_threadpool(score, data)


app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))
