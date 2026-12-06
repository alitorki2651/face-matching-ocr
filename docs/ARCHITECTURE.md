# Architecture & Pipeline Design

## Service Topology

The service is structured as a standalone, stateless, containerized microservice under `src/id_verification/`:

- `api/`: FastAPI routers, auth/rate-limiting dependencies, request validation, and health probes.
- `core/`: Security (API Key & JWT auth, `ChallengeTokenManager` with in-memory `ChallengeReplayGuard`), magic-byte file verification & auto-purging `TempStorageManager`, in-memory sliding-window `RateLimiter`, CPU runtime enforcement, and PII-redacted `structlog` logging.
- `pipelines/card/`: Independent stages for card localization/dewarping, 4-way orientation detection, format classification (`new_smart` vs. `old_paper`), format-specific image preprocessing, anchor-guided Persian OCR, and Mod-11 / Jalali validation.
- `pipelines/face/`: YuNet detection, 5-point similarity alignment (`112x112`), quality assessment, and `AuraFace-v1` ONNX embedding verification.
- `pipelines/liveness/`: Video frame sampling, multi-frame face tracking, `MiniFASNetV2`/`MiniFASNetV1SE` passive anti-spoofing, temporal anti-static/2D-vs-3D/FFT-moiré forensics, and MediaPipe `FaceLandmarker` active challenge validation.
- `services/`: `VerificationService` coordinating synchronous stateless workflows without mixing OCR confidence, face similarity, and liveness confidence into a single opaque score, and accepting OCR data directly from `/verify` requests instead of re-running OCR.

## Card Layout Handling (Both Formats)

| Aspect | New Smart Card (`new_smart`) | Old Card (`old_paper`) |
|---|---|---|
| Header & Landmarks | `کارت هوشمند ملی`, flag top-left, gold chip bottom-left | `کارت شناسائی ملی` (red), top-left green emblem, cyan guilloché mesh |
| Portrait | Color/desaturated on left half | Grayscale oval on left half, often laminated glare |
| Field Order (Top → Bottom) | `شماره ملی` → `نام` → `نام خانوادگی` → `نام پدر` → `تاریخ تولد` → `پایان اعتبار` | `شماره ملی` (`XXX-XXXXXX-X`) → `نام` → `نام خانوادگی` → `تاریخ تولد` → `شماره شناسنامه` → `نام پدر` |
| Preprocessing | Lab CLAHE illumination flattening + unsharp masking | Lanczos upscaling + blue-biased cyan guilloché suppression + background division |

## Security & Data Minimization

- All uploaded files are verified by magic bytes and decoded via Pillow/OpenCV rather than trusting extensions.
- Images remain in memory; videos are written only under `TEMP_DIR` (`0700` permissions, `tmpfs` in Docker) with UUID names and deleted immediately inside `finally` blocks plus a periodic TTL sweeper.
- Requests are stateless: no Redis, no server-side sessions, and no persisted biometric or PII state.
- Logs strictly redact citizen names, national ID numbers, birth dates, credentials, and embedding vectors.
