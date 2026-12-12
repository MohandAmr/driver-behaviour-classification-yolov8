FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# OpenCV (pulled in by Ultralytics) needs these system libraries.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch keeps the image small; installed first so Ultralytics reuses it.
COPY requirements-api.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements-api.txt

COPY src ./src

RUN useradd --create-home appuser
USER appuser

# Mount the trained weights at /models/best.pt (see README).
ENV PYTHONPATH=/app/src \
    MODEL_WEIGHTS=/models/best.pt

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "driver_behaviour.api:app", "--host", "0.0.0.0", "--port", "8000"]
