"""REST API for the driver behaviour classifier.

    uvicorn driver_behaviour.api:app --app-dir src --port 8000

Set MODEL_WEIGHTS to a trained checkpoint (default: models/best.pt).
Endpoints:
    GET  /health    service status and whether a model is loaded
    GET  /classes   the 10 classes, with which ones count as unsafe
    POST /predict   multipart image upload -> predicted behaviour
"""

from __future__ import annotations

import io
import os
import threading
import time

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from . import __version__
from .classes import CLASSES, DESCRIPTIONS, UNSAFE

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Driver Behaviour Classification API",
    version=__version__,
    description="Classifies an in-car camera image into one of 10 driver behaviours.",
)

_predictor = None
_lock = threading.Lock()


def get_predictor():
    """Load the model on first use. Returns None when no weights file exists,
    so the service still starts and /health can report it."""
    global _predictor
    if _predictor is None:
        weights = os.getenv("MODEL_WEIGHTS", "models/best.pt")
        if not os.path.isfile(weights):
            return None
        with _lock:
            if _predictor is None:
                from .service import Predictor
                _predictor = Predictor(weights, imgsz=int(os.getenv("IMG_SIZE", "224")))
    return _predictor


@app.get("/health")
def health(predictor=Depends(get_predictor)):
    return {"status": "ok", "model_loaded": predictor is not None, "version": __version__}


@app.get("/classes")
def classes():
    return [{"name": c, "description": DESCRIPTIONS[c], "unsafe": c in UNSAFE} for c in CLASSES]


@app.post("/predict")
def predict(file: UploadFile = File(...), predictor=Depends(get_predictor)):
    # A plain (non-async) endpoint: FastAPI runs it in a worker thread, so a slow
    # model call does not block other requests.
    if predictor is None:
        raise HTTPException(503, "No model loaded. Set MODEL_WEIGHTS to a trained best.pt file.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large.")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "The file is not a readable image.")
    start = time.perf_counter()
    result = predictor.predict(image)
    result["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result
