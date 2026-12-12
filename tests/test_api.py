import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour import api  # noqa: E402
from driver_behaviour.api import MAX_UPLOAD_BYTES, app, get_predictor  # noqa: E402


class FakePredictor:
    """Stands in for the YOLOv8 model so the API can be tested without weights."""

    def __init__(self):
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        assert image.size == (64, 48)
        return {"label": "drowsy", "confidence": 0.91, "unsafe": True,
                "top": [{"label": "drowsy", "confidence": 0.91}]}


def _png(size=(64, 48)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake():
    predictor = FakePredictor()
    app.dependency_overrides[get_predictor] = lambda: predictor
    yield predictor
    app.dependency_overrides.clear()


@pytest.fixture
def no_model():
    app.dependency_overrides[get_predictor] = lambda: None
    yield
    app.dependency_overrides.clear()


client = TestClient(app)


def test_health_reports_model(fake):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_health_without_model(no_model):
    assert client.get("/health").json()["model_loaded"] is False


def test_classes():
    body = client.get("/classes").json()
    assert len(body) == 10
    unsafe = {c["name"]: c["unsafe"] for c in body}
    assert unsafe["drowsy"] is True
    assert unsafe["checking_mirror"] is False
    assert unsafe["safe_driving"] is False


def test_predict(fake):
    r = client.post("/predict", files={"file": ("frame.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "drowsy" and body["unsafe"] is True
    assert body["inference_ms"] >= 0
    assert fake.calls == 1


def test_predict_rejects_non_image(fake):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert fake.calls == 0


def test_predict_rejects_large_upload(fake):
    r = client.post("/predict", files={"file": ("big.png", b"0" * (MAX_UPLOAD_BYTES + 1), "image/png")})
    assert r.status_code == 413


def test_predict_rejects_huge_dimensions(fake, monkeypatch):
    # A small file can still decode to a giant image; Pillow's limit is lowered so the 64x48 test image trips it.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    r = client.post("/predict", files={"file": ("frame.png", _png(), "image/png")})
    assert r.status_code == 413
    assert fake.calls == 0


def test_predict_without_model(no_model):
    r = client.post("/predict", files={"file": ("frame.png", _png(), "image/png")})
    assert r.status_code == 503


def test_missing_weights_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_predictor", None)
    monkeypatch.setenv("MODEL_WEIGHTS", str(tmp_path / "missing.pt"))
    assert get_predictor() is None
