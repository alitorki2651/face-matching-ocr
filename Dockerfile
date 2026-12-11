ARG BASE_IMAGE=mirror-docker.runflare.com/library/python:3.10-slim
FROM ${BASE_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models \
    EASYOCR_MODEL_DIR=/app/models/easyocr \
    TEMP_DIR=/tmp/id_verification_tmp \
    ONNX_PROVIDERS=CPUExecutionProvider \
    ENABLE_GPU=false \
    CUDA_VISIBLE_DEVICES="" \
    HIP_VISIBLE_DEVICES="" \
    ROCR_VISIBLE_DEVICES="" \
    OPENCV_OPENCL_DEVICE=disabled

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-fas \
    ffmpeg \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch first to avoid pulling multi-GB CUDA wheels by default
RUN pip install --upgrade pip wheel setuptools && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-cache-dir .

ARG PREFETCH_MODELS=true
RUN mkdir -p /app/models /app/models/easyocr && \
    if [ "$PREFETCH_MODELS" = "true" ]; then \
        python scripts/download_models.py --model-dir /app/models --easyocr-dir /app/models/easyocr; \
    fi

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /tmp/id_verification_tmp && \
    chown -R appuser:appuser /app /tmp/id_verification_tmp && \
    chmod 700 /tmp/id_verification_tmp

USER appuser

EXPOSE 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9090/health/ready', timeout=5)"

CMD ["uvicorn", "id_verification.main:app", "--host", "0.0.0.0", "--port", "9090", "--workers", "1"]

