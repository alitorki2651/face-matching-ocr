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
  - Synchronous or asynchronous Redis/ARQ job execution (`worker.py`).
- **Security & Privacy**
  - Magic-byte content inspection (rejects disguised/malformed uploads), decompression-bomb guards, UUID-isolated `0700` temp storage with immediate deletion, API key / Bearer JWT authentication, sliding-window rate limiting, AES-256-GCM encrypted short-lived session store, and PII/biometric-redacted JSON audit logging.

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

Interactive OpenAPI docs (disabled automatically when `APP_ENV=production`) are available at `http://localhost:8000/docs`.

---

## Docker Compose Deployment (Production)

```bash
# Set strong ENCRYPTION_KEY, API_KEYS, CHALLENGE_SIGNING_KEY in environment or .env
docker compose up --build -d
```

This runs:
- `redis`: ephemeral rate-limit, encrypted session TTL store, and async job broker
- `api`: FastAPI service with `512m` `tmpfs` (`0700`) for temporary video processing
- `worker`: ARQ async worker sharing Redis and pre-baked offline models (`PREFETCH_MODELS=true`)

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
- [Architecture & Pipeline Design](docs/ARCHITECTURE.md)
- [REST API Reference](docs/API.md)
- [Model Evaluation & Licensing Analysis](docs/MODEL_EVALUATION.md)

