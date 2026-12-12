"""Load a trained checkpoint once and classify single images with it."""

from __future__ import annotations

import threading

from PIL import Image

from .classes import UNSAFE


class Predictor:
    def __init__(self, weights: str, imgsz: int = 224, device: str | None = None):
        from ultralytics import YOLO  # imported here so the API can start (and be tested) without it

        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.device = device
        self.names = [self.model.names[i] for i in range(len(self.model.names))]
        # An Ultralytics model is not thread-safe, and FastAPI calls predict() from
        # worker threads, so requests take turns. At ~17 ms per image that is fine.
        self._lock = threading.Lock()

    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        with self._lock:
            r = self.model.predict(image.convert("RGB"), imgsz=self.imgsz, device=self.device, verbose=False)[0]
        probs = r.probs.data.cpu().tolist()
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_k]
        label = self.names[order[0]]
        return {
            "label": label,
            "confidence": round(probs[order[0]], 4),
            "unsafe": label in UNSAFE,
            "top": [{"label": self.names[i], "confidence": round(probs[i], 4)} for i in order],
        }
