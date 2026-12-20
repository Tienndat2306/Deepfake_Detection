FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    DECISION_THRESHOLD=0.527 \
    ARCHIVE_MAX_SESSIONS=30 \
    ARCHIVE_MAX_MB=500 \
    CHECKPOINT_URL=https://github.com/Tienndat2306/Deepfake_Detection/releases/download/v1.0.0/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000 — compatible with Hugging Face Spaces & production containers)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install PyTorch first (defaults to lean CPU wheel; override TORCH_INDEX_URL for CUDA)
RUN pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" torch torchvision

COPY requirements.txt .
RUN pip install \
    timm>=0.9.16 \
    numpy>=1.24 \
    pandas>=2.0 \
    albumentations>=1.4.0 \
    opencv-python-headless>=4.8.0 \
    Pillow>=10.0 \
    PyYAML>=6.0 \
    mediapipe>=0.10.14 \
    scikit-learn>=1.3 \
    matplotlib>=3.7 \
    tqdm>=4.66 \
    Flask>=3.0 \
    Werkzeug>=3.0 \
    gunicorn>=22.0

COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser evaluation ./evaluation
COPY --chown=appuser:appuser inference ./inference
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser preprocess ./preprocess
COPY --chown=appuser:appuser checkpoints ./checkpoints
COPY --chown=appuser:appuser scripts/ensure_checkpoint.py ./scripts/ensure_checkpoint.py

RUN mkdir -p /app/app/static/uploads /app/checkpoints \
    && chown -R appuser:appuser /app/app/static/uploads /app/checkpoints

USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/health')" || exit 1

CMD ["sh", "-c", "python scripts/ensure_checkpoint.py && gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 300 app:app"]
