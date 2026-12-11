# Iranian National ID Card OCR & Identity Verification Service

Production-ready, 100% offline-capable REST microservice for extracting Persian identity fields from both **New Smart National ID Cards (`کارت هوشمند ملی`)** and **Old National ID Cards (`کارت شناسائی ملی`)**, verifying user selfies against the card portrait, and performing multi-layer video face & liveness verification.

---

## Core Capabilities

- **Dual-Format National ID OCR**
  - Automatic card boundary localization & perspective dewarping (`boundary.py`).
  - Visual 4-way orientation detection (`0°`, `90°`, `180°`, `270°`) independent of EXIF tags (`orientation.py`).
  - Automatic format classification (`new_smart` vs. `old_paper`) (`classifier.py`).
  - Format-specific preprocessing: illumination normalization for smart cards and blue/cyan guilloché pattern suppression + upscaling for old laminated cards (`preprocessor.py`).
  - Layout-adaptive Persian OCR (`EasyOCR fa` + optional `Tesseract fas` numeric cross-check) returning normalized English digits (`0–9`), normalized Jalali birth dates (`YYYY/MM/DD`), preserved original Persian strings, per-field confidence scores, and Mod-11 National ID checksum validation (`ocr_engine.py`, `validators.py`).
- **Face Image Verification**
  - OpenCV **YuNet** (MIT) face detection & 5-point similarity alignment (`detector.py`).
  - Strict single-face, resolution, sharpness (Laplacian variance), border clipping, and exposure quality gates (`quality.py`).
  - **AuraFace-v1** (Apache-2.0) 512-d L2-normalized ONNX face embeddings with configurable verify & manual-review thresholds (`embedder.py`, `verifier.py`).
- **Face Video Verification & Liveness Detection**
  - Multi-frame face tracking & embedding stability checks (`tracker.py`).
  - **Passive anti-spoofing:** `MiniFASNetV2` + `MiniFASNetV1SE` ONNX multi-scale ensemble (`passive.py`).
  - **Temporal & replay forensics:** Static still-image detection, 2D planar motion detection, and FFT screen moiré checks (`temporal.py`).
  - **Optional active challenge tokens:** Unpredictable single-use challenge sequences (`blink`, `turn_left`, `turn_right`, `look_up`, `look_down`) verified via MediaPipe `FaceLandmarker` EAR & 3D `solvePnP` head pose (`active.py`).
  - Stateless synchronous request execution accepting OCR data directly in `/verify` requests without running OCR twice.
- **Security & Privacy**
  - Magic-byte content inspection (rejects disguised/malformed uploads), decompression-bomb guards, UUID-isolated `0700` temp storage with immediate deletion, API key / Bearer JWT authentication, in-memory sliding-window rate limiting, single-use in-memory challenge nonce replay protection, and PII/biometric-redacted JSON audit logging.

---

## Quick Start (Local Development)

### 1. System Prerequisites
- Python `>=3.10`
- Optional system tools for full numeric cross-checking & media support:
  ```bash
  sudo apt-get install -y tesseract-ocr tesseract-ocr-fas ffmpeg
  ```

### 2. Install Dependencies
```bash
python3 -m virtualenv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -e ".[dev]"
```

### 3. Download Offline Models
```bash
python scripts/download_models.py --model-dir ./models
```

### 4. Configure Environment & Run API
```bash
cp .env.example .env

# Debug mode (auto-reload + auto-fills x-api-key, authorization, x-request-id in /docs)
./scripts/run_debug.sh
# or: python scripts/run_api.py --debug

# Without debug mode (no reload, no auto-filled debug headers)
./scripts/run_no_debug.sh
# or: python scripts/run_api.py --no-debug
```

VS Code / IDE launch configurations (`API Server (Debug)` and `API Server (Without Debug)`) are also available in `.vscode/launch.json`.

Interactive OpenAPI docs (disabled automatically when `APP_ENV=production`) are available at `http://localhost:9090/docs`.

---

## Docker Compose Deployment

```bash
# Production mode (port 9090; set APP_ENV=production, LIVENESS_ENABLED=true, and strong API_KEYS / CHALLENGE_SIGNING_KEY in env or .env)
docker compose up --build -d

# Development/debug mode with liveness disabled (enables /docs and auto-fills x-api-key, authorization, x-request-id)
# Overrides .env via shell environment; omit --build if source code has not changed
APP_ENV=development DEBUG=true LIVENESS_ENABLED=false docker compose up --build
```

> **Note:** Docker Compose expands `${VAR:-default}` in `docker-compose.yml` using `.env` before applying `:-default` fallbacks. Because `.env.example` sets `DEBUG=false` and `LIVENESS_ENABLED=true`, running bare `docker compose up` with a `.env` copied from `.env.example` will not auto-fill `x-api-key` and `authorization` in `/docs` unless you pass the variables inline above or set `APP_ENV=development` and `DEBUG=true` in `.env`.

This runs:
- `api`: Stateless FastAPI service with pre-baked offline CPU models (`PREFETCH_MODELS=true`) and `512m` `tmpfs` (`0700`) for temporary video processing

---

## Running Tests & Benchmarks

```bash
# Run unit & integration tests
pytest -v

# Run empirical evaluation on sample assets
python scripts/evaluate_dataset.py
```

---

## Documentation
- [Application Integration Guide](docs/INTEGRATION.md)
- [Architecture & Pipeline Design](docs/ARCHITECTURE.md)
- [REST API Reference](docs/API.md)
- [Model Evaluation & Licensing Analysis](docs/MODEL_EVALUATION.md)
