# Application Integration Guide

This guide provides everything an external application (backend service, KYC orchestrator, web BFF, or mobile API gateway) needs to integrate with the **Iranian National ID Card OCR & Identity Verification Service**.

---

## Table of Contents

1. [Service Overview & Architecture for Integrators](#1-service-overview--architecture-for-integrators)
2. [Authentication, Request Tracing & Rate Limiting](#2-authentication-request-tracing--rate-limiting)
3. [Recommended End-to-End Integration Flow](#3-recommended-end-to-end-integration-flow)
4. [Media & Input Requirements](#4-media--input-requirements)
5. [REST API Reference & Schemas](#5-rest-api-reference--schemas)
   - [Health Probes](#51-health-probes)
   - [Extract National ID Information (`POST /api/v1/national-id/extract`)](#52-extract-national-id-information)
   - [Verify Face Image (`POST /api/v1/national-id/verify-face`)](#53-verify-face-image)
   - [Issue Active Liveness Challenge (`POST /api/v1/national-id/liveness/challenge`)](#54-issue-active-liveness-challenge)
   - [Verify Face Video & Liveness (`POST /api/v1/national-id/verify-video`)](#55-verify-face-video--liveness)
   - [Complete Identity Verification (`POST /api/v1/national-id/verify`)](#56-complete-identity-verification)
6. [Decision Logic & Thresholds](#6-decision-logic--thresholds)
7. [Error Handling & Bilingual Error Catalog](#7-error-handling--bilingual-error-catalog)
8. [Client Integration Examples](#8-client-integration-examples)
9. [Deployment, Timeouts & Operational Considerations](#9-deployment-timeouts--operational-considerations)

---

## 1. Service Overview & Architecture for Integrators

The service exposes a **stateless, synchronous HTTP/REST API** (default port `9090`) under `/api/v1/national-id/*` plus health endpoints under `/health/*`.

### Key Integration Characteristics

- **100% Stateless Execution:** The service does not store citizen PII, images, videos, face embeddings, or KYC sessions in a database or Redis. Each verification request must carry all required artifacts directly.
- **No Duplicate OCR Cost in `/verify`:** The complete verification endpoint (`POST /api/v1/national-id/verify`) accepts the caller-supplied/user-confirmed OCR text fields (`national_id`, `first_name`, `last_name`, `father_name`, `birth_date`, optional `card_type`) instead of re-running OCR on the card image.
- **Dual Card Format Support:** Automatically handles both **New Smart National ID Cards (`new_smart` / کارت هوشمند ملی)** and **Old Laminated National ID Cards (`old_paper` / کارت شناسائی ملی)**, including automatic boundary dewarping and 4-way visual orientation correction (`0°`, `90°`, `180°`, `270°`).
- **Separate Calibration Scores:** OCR confidences, face similarity scores, and liveness signals are never blended into an opaque score; all metrics are returned separately alongside explicit status enums.
- **Bilingual Error & Challenge Messages:** All domain errors and active liveness instructions include both English (`*_en`) and Persian (`*_fa`) fields.
- **Server-to-Server Recommended:** Keep API keys and JWT signing secrets on your backend/BFF; do not embed service credentials in public browser or mobile clients.
- **Security Headers on All Responses:** Every response automatically sets:
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Cache-Control: no-store`
  - `Pragma: no-cache`

---

## 2. Authentication, Request Tracing & Rate Limiting

All `/api/v1/national-id/*` endpoints require authentication. Health endpoints (`/health/live`, `/health/ready`) do not require credentials and are not rate-limited.

### 2.1 Authentication Methods

Send **one** of the following headers on every `/api/v1/national-id/*` request:

1. **API Key Header**
   ```http
   X-API-Key: <configured-api-key>
   ```
   - Validated via constant-time comparison against comma-separated keys in `API_KEYS`.

2. **Bearer JWT Header (`HS256` by default)**
   ```http
   Authorization: Bearer <signed-jwt>
   ```
   - Signed with `JWT_SECRET_KEY` using `JWT_ALGORITHM` (default `HS256`).
   - Standard claims such as `exp` (expiration) are validated if present.
   - The `sub` claim (defaulting to `"jwt-client"` if omitted) is hashed to derive the client's rate-limit identity (`jwt:<sha256-prefix>`).
   - **Important:** Outside local debug mode (`DEBUG=true` with `APP_ENV != production`), `JWT_SECRET_KEY` must be explicitly configured; otherwise Bearer authentication returns `401 UNAUTHORIZED` (`UNAUTHORIZED_BEARER_NOT_CONFIGURED`).

> **Precedence Rule:** If both `X-API-Key` and `Authorization` headers are present, `X-API-Key` is evaluated first. If the supplied `X-API-Key` is invalid, the request is rejected with `401` even if `Authorization` is valid.

### 2.2 Request Correlation (`X-Request-ID`)

- You may pass an optional `X-Request-ID: <your-correlation-id>` header on any request.
- If provided (and non-whitespace), the service echoes it back in the `request_id` response field and logs it in redacted JSON audit logs.
- If omitted, the service generates a 32-character UUID4 hex string.
- Note: `POST /api/v1/national-id/liveness/challenge` and HTTP error responses (`400`, `401`, `413`, `415`, `429`) do not include a `request_id` field in the JSON body.

### 2.3 Rate Limiting

- Enforced per anonymized client credential (`apikey:<hash>` or `jwt:<hash>`) using an **in-memory sliding window** (`RATE_LIMIT_REQUESTS` requests per `RATE_LIMIT_WINDOW_SECONDS`; default `60` requests per `60` seconds).
- Exceeding the limit returns **HTTP `429 Too Many Requests`** with:
  - Response header: `Retry-After: <seconds>`
  - JSON body: `{"code": "RATE_LIMIT_EXCEEDED", "message_en": "...", "message_fa": "...", "field": null}`
- Setting `RATE_LIMIT_REQUESTS <= 0` disables rate limiting (useful if an upstream API gateway enforces quotas).

### 2.4 CORS

- CORS middleware is enabled only when `CORS_ALLOWED_ORIGINS` is non-empty (comma-separated origins).
- Configured with `allow_credentials=False`, `allow_methods=["GET", "POST"]`, and `allow_headers=["Authorization", "X-API-Key", "X-Request-ID"]`.

---

## 3. Recommended End-to-End Integration Flow

Because OCR is the slowest CPU step (~30–40s on low-core CPU; faster on 8+ vCPU) and users occasionally need to correct an OCR character or retake a blurry card photo, integrate using the following 4-step KYC flow:

```mermaid
sequenceDiagram
    autonumber
    participant User as End User (Web/Mobile)
    participant App as Integrating Backend
    participant IDSvc as National ID Service

    User->>App: 1. Upload National ID Card Photo
    App->>IDSvc: POST /api/v1/national-id/extract (national_card_image)
    IDSvc-->>App: Extracted OCR fields, confidences, national_id_valid, portrait_detected
    App-->>User: Display extracted fields for review/edit (or prompt card retake)

    opt Optional Pre-Check Before Video
        User->>App: 2. Capture Selfie Photo
        App->>IDSvc: POST /api/v1/national-id/verify-face (face_image, national_card_image)
        IDSvc-->>App: verified, match_score, selfie_quality, status
        App-->>User: Confirm selfie quality or ask for retake
    end

    User->>App: 3. Start Video Liveness Step
    App->>IDSvc: POST /api/v1/national-id/liveness/challenge?num_actions=2
    IDSvc-->>App: challenge_token (120s TTL, single-use), challenges, instructions_en/fa
    App-->>User: Show randomized actions (e.g., blink + turn left) & record 2–6s video

    User->>App: 4. Submit Selfie + Video + Confirmed Card Fields
    App->>IDSvc: POST /api/v1/national-id/verify (images, video, confirmed OCR fields, challenge_token)
    IDSvc-->>App: overall_status (VERIFIED | REJECTED | MANUAL_REVIEW), detailed sub-results
    App-->>User: Final KYC outcome (Approved / Rejected / Pending Manual Review)
```

### Flow Best Practices & Critical Gotchas

1. **Always inspect JSON status fields — HTTP `200 OK` does NOT mean "verified":**
   - Transport/auth/file errors return `4xx` (`400`, `401`, `413`, `415`, `422`, `429`).
   - Business/biometric rejections (`FACE_MISMATCH`, `LIVENESS_FAILED`, `CHALLENGE_REPLAYED`, `INVALID_NATIONAL_ID`, `MANUAL_REVIEW`, etc.) return **HTTP `200 OK`** with `verified: false` and structured `status` / `overall_status` / `errors[]`.

2. **Check `portrait_detected` after `/extract`:**
   - If `/extract` returns `portrait_detected: false`, downstream face/video matching will fail with `CARD_PORTRAIT_NOT_DETECTED`. Ask the user to retake a sharper, glare-free photo of the card immediately.

3. **Challenge tokens are single-use and consumed eagerly:**
   - `challenge_token` has a default TTL of `120` seconds (`CHALLENGE_TTL_SECONDS`) and is protected against replay by an in-memory nonce store (`ChallengeReplayGuard`).
   - During `/verify-video` and `/verify`, the token is validated and consumed **before** video decoding or portrait checks run. If the request fails later (e.g., `VIDEO_TOO_FEW_FRAMES`, `LIVENESS_FAILED`, `CARD_PORTRAIT_NOT_DETECTED`), that `challenge_token` is **already consumed**. Your client must request a **new** challenge token before retrying.

4. **Front-camera video mirroring (`LIVENESS_ACTIVE_MIRRORED_VIDEO`):**
   - By default (`LIVENESS_ACTIVE_MIRRORED_VIDEO=false`), `turn_left` and `turn_right` expect **un-mirrored** camera frames (turning toward the subject's physical left moves their nose toward image-right).
   - Many mobile/browser selfie recorders produce horizontally mirrored MP4/WebM streams. Either un-mirror on the client/gateway before upload or set `LIVENESS_ACTIVE_MIRRORED_VIDEO=true` on the service.

5. **Multi-replica deployment note:**
   - `ChallengeReplayGuard` and `RateLimiter` live in process memory (`Dockerfile` runs `--workers 1`).
   - If you deploy multiple service replicas behind a load balancer, ensure all replicas share the same `CHALLENGE_SIGNING_KEY`, and use **sticky sessions** (or route a user's `/liveness/challenge` and subsequent `/verify` call to the same replica) if strict cross-replica replay protection is required.

---

## 4. Media & Input Requirements

All uploaded files are inspected via **magic bytes** (`_detect_mime`), **never** by filename extension.

### 4.1 Image Requirements (`national_card_image`, `face_image`)

| Constraint | Default / Rule | HTTP Status & Error Code on Violation |
|---|---|---|
| Empty upload | `> 0` bytes required | `400` `EMPTY_FILE` |
| Container / MIME (magic bytes) | JPEG (`image/jpeg`) or PNG (`image/png`) only | `415` `UNSUPPORTED_IMAGE_FORMAT` |
| Max byte size | `10 MB` (`MAX_IMAGE_BYTES=10485760`) | `413` `FILE_TOO_LARGE` |
| Max pixel count | `25,000,000` pixels (`MAX_IMAGE_PIXELS`) | `400` `IMAGE_RESOLUTION_TOO_LARGE` |
| Minimum dimensions | `>= 64 × 64` px (after EXIF transpose) | `400` `IMAGE_TOO_SMALL` |
| Corrupted / unreadable image | Must decode cleanly via Pillow | `400` `MALFORMED_IMAGE` |
| Selfie quality gates (pipeline) | Single face, `>= 64×64` px (`FACE_MIN_SIZE_PX`), not clipped >15% at borders, Laplacian blur `>= 35.0` (`FACE_MIN_LAPLACIAN_VAR`), mean brightness `35.0–235.0` | `200` with `LOW_QUALITY_*` / `FACE_NOT_DETECTED` / `MULTIPLE_FACES_DETECTED` |
| Card portrait minimum width | `>= 42` px (`CARD_PORTRAIT_MIN_SIZE_PX`) | `200` with `CARD_PORTRAIT_NOT_DETECTED` |

> **EXIF Handling:** Images are automatically EXIF-transposed (`ImageOps.exif_transpose`) and re-encoded into memory as BGR arrays, stripping all EXIF/GPS metadata.

### 4.2 Video Requirements (`face_video`)

| Constraint | Default / Rule | HTTP Status & Error Code on Violation |
|---|---|---|
| Empty upload | `> 0` bytes required | `400` `EMPTY_FILE` |
| Container / MIME (magic bytes) | MP4 (`video/mp4`), QuickTime MOV (`video/quicktime`), WebM (`video/webm`) *(Matroska `video/x-matroska` is also accepted by magic-byte check)* | `415` `UNSUPPORTED_VIDEO_FORMAT` |
| Max byte size | `30 MB` (`MAX_VIDEO_BYTES=31457280`) | `413` `FILE_TOO_LARGE` |
| Stream & minimum resolution | Valid container & first frame, `width >= 160`, `height >= 160`, `fps > 0`, `frame_count > 0` | `400` `MALFORMED_VIDEO` |
| Minimum duration | `>= 1.5s` (`MIN_VIDEO_DURATION_SECONDS`) | `400` `VIDEO_TOO_SHORT` |
| Maximum duration | `<= 15.0s` (`MAX_VIDEO_DURATION_SECONDS`) | `400` `VIDEO_TOO_LONG` |
| Decoded frames & face presence | At least `4` sampled frames (out of up to `24` uniform samples), single face detected in `>= max(3, int(0.35 * sampled_frames))` frames | `200` with `VIDEO_TOO_FEW_FRAMES` / `VIDEO_FACE_NOT_DETECTED` / `MULTIPLE_FACES_DETECTED` |
| Video quality gates (pipeline) | Mean face width `>= 64` px, mean Laplacian blur `>= max(18.0, 0.6 * FACE_MIN_LAPLACIAN_VAR)` (`21.0` default), mean face brightness `30.0–240.0` | `200` with `VIDEO_QUALITY_INSUFFICIENT` |

**Recommended client capture settings for best pass rates & speed:**
- **Video:** `480p` or `720p`, `15–30 fps`, `2.5–6.0 seconds` duration, MP4 (H.264) or WebM, front-lit environment, single person centered, performing natural small head movements or requested challenge actions.
- **Card Photo:** Full card visible, good lighting without glare over the portrait or digits, minimum ~800px card width recommended.

### 4.3 Caller-Supplied OCR Field Normalization (`/verify`)

When sending OCR text fields to `POST /api/v1/national-id/verify`:
- **`national_id`:** Accepts Persian digits (`۰-۹`), Arabic-Indic digits (`٠-٩`), ASCII digits (`0-9`), and hyphenated old-card format (`XXX-XXXXXX-X`). Non-digits are stripped; 8- or 9-digit inputs are left-padded with zeros to 10 digits, then validated against the Iranian Mod-11 checksum and repeated-digit rejection.
- **`birth_date`:** Accepts Persian, Arabic-Indic, or ASCII digits in `YYYY/MM/DD`, `YYYY-MM-DD`, `YYYY\MM\DD`, `YYYY|MM|DD`, `YYYY.MM.DD`, or compact `YYYYMMDD` (8 digits). Normalized to ASCII `YYYY/MM/DD` (Jalali year must be in `1270..1410` and valid via `jdatetime`).
- **`first_name`, `last_name`, `father_name`:** Normalized across Arabic/Persian Unicode variants (`ي`→`ی`, `ك`→`ک`, `ة`/`ۀ`→`ه`, ZWNJ collapsed to space, diacritics/tatweel stripped). Non-Persian characters are preserved in `/verify` (`strip_non_persian_names=False`).
- **`card_type` & `challenge_token`:** Optional form fields; empty or whitespace-only values are treated as `null` (`None`).

---

## 5. REST API Reference & Schemas

### 5.1 Health Probes

#### `GET /health/live`
Process liveness probe (no auth, no rate limit).

- **200 OK:**
  ```json
  { "status": "alive" }
  ```

#### `GET /health/ready`
Model & verification service readiness probe (no auth, no rate limit). Use this for Kubernetes/Docker readiness checks (`Dockerfile` sets `start-period=60s` while ONNX/EasyOCR/MediaPipe models load).

- **200 OK:**
  ```json
  { "status": "ready" }
  ```
- **503 Service Unavailable:**
  ```json
  { "status": "not_ready", "models_loaded": false }
  ```

---

### 5.2 Extract National ID Information

`POST /api/v1/national-id/extract`

Extracts and validates identity fields from a photo/scan of an Iranian National ID card (new smart or old laminated format).

#### Request
- **Content-Type:** `multipart/form-data`
- **Headers:** `X-API-Key` or `Authorization: Bearer ...`, optional `X-Request-ID`
- **Form Fields:**
  - `national_card_image` *(file, required)*: JPEG or PNG image of the front of the National ID card.

#### Response (`200 OK` — `ExtractResponse`)

| Field | Type | Description |
|---|---|---|
| `request_id` | `string` | Request correlation ID (echoed from `X-Request-ID` or generated UUID hex). |
| `card_type` | `enum` | `new_smart`, `old_paper`, or `unknown`. |
| `card_orientation_corrected_deg` | `integer` | Counter-clockwise rotation applied to orient card upright (`0`, `90`, `180`, `270`). |
| `national_id` | `string \| null` | Normalized 10-digit ASCII National ID (e.g. `"0499370899"`). |
| `first_name` | `string \| null` | Normalized Persian first name. |
| `last_name` | `string \| null` | Normalized Persian last name. |
| `father_name` | `string \| null` | Normalized Persian father's name. |
| `birth_date` | `string \| null` | Normalized ASCII Jalali date (`"YYYY/MM/DD"`). |
| `original_values` | `object` | Raw/Persian-digit values (`national_id`, `first_name`, `last_name`, `father_name`, `birth_date`). |
| `field_confidences` | `object` | Per-field OCR confidence `[0.0, 1.0]` for each of the 5 fields. |
| `national_id_valid` | `boolean` | `true` if `national_id` passes Iranian Mod-11 checksum & format validation. |
| `portrait_detected` | `boolean` | `true` if a usable face portrait (`width >= 24px`) was detected on the card's left half. |
| `extraction_status` | `enum` | `SUCCESS`, `PARTIAL`, `MANUAL_REVIEW`, or `FAILED`. |
| `errors` | `array<ErrorDetail>` | Bilingual error/warning list (`[]` when `SUCCESS`). |

#### Example Response
```json
{
  "request_id": "req-101",
  "card_type": "new_smart",
  "card_orientation_corrected_deg": 90,
  "national_id": "0499370899",
  "first_name": "علی",
  "last_name": "ترکی",
  "father_name": "جواد",
  "birth_date": "1378/07/21",
  "original_values": {
    "national_id": "۰۴۹۹۳۷۰۸۹۹",
    "first_name": "علی",
    "last_name": "ترکی",
    "father_name": "جواد",
    "birth_date": "۱۳۷۸/۰۷/۲۱"
  },
  "field_confidences": {
    "national_id": 0.95,
    "first_name": 0.92,
    "last_name": 0.91,
    "father_name": 0.90,
    "birth_date": 0.93
  },
  "national_id_valid": true,
  "portrait_detected": true,
  "extraction_status": "SUCCESS",
  "errors": []
}
```

#### `extraction_status` Rules
- `FAILED`: `3` or more required fields (`national_id`, `first_name`, `last_name`, `father_name`, `birth_date`) could not be read.
- `PARTIAL`: `1` or `2` required fields are missing.
- `MANUAL_REVIEW`: All 5 fields were read, **but** `national_id_valid` is `false`, `birth_date` failed Jalali validation, `portrait_detected` is `false`, or any field's OCR confidence is below `OCR_MIN_FIELD_CONFIDENCE` (`0.40`).
- `SUCCESS`: All 5 fields extracted above confidence threshold, National ID Mod-11 valid, Jalali birth date valid, and card portrait detected.

---

### 5.3 Verify Face Image

`POST /api/v1/national-id/verify-face`

Detects and quality-checks a user's selfie image, extracts the portrait from the National ID card image, and compares their `AuraFace-v1` 512-d embeddings.

#### Request
- **Content-Type:** `multipart/form-data`
- **Headers:** `X-API-Key` or `Authorization: Bearer ...`, optional `X-Request-ID`
- **Form Fields:**
  - `face_image` *(file, required)*: JPEG or PNG selfie image.
  - `national_card_image` *(file, required)*: JPEG or PNG National ID card image.

#### Response (`200 OK` — `VerifyFaceResponse`)

| Field | Type | Description |
|---|---|---|
| `request_id` | `string` | Request correlation ID. |
| `verified` | `boolean` | `true` only when `status == "VERIFIED"`. |
| `match_score` | `float` | Clamped cosine similarity `[0.0, 1.0]`. (`0.0` if quality/detection failed.) |
| `threshold` | `float` | Configured verification threshold (`FACE_VERIFY_THRESHOLD`, default `0.36`). |
| `review_threshold` | `float` | Configured manual review threshold (`FACE_REVIEW_THRESHOLD`, default `0.28`). |
| `status` | `enum` | `VERIFIED`, `NOT_MATCHED`, `FACE_NOT_DETECTED`, `LOW_QUALITY`, or `INCONCLUSIVE`. |
| `selfie_quality` | `FaceQualityMetrics` | Detected metrics (`face_count`, `face_width_px`, `face_height_px`, `blur_laplacian_var`, `mean_brightness`, `detection_confidence`). |
| `card_portrait_quality` | `FaceQualityMetrics \| null` | Portrait metrics from the ID card (`null` if card portrait not detected). |
| `errors` | `array<ErrorDetail>` | Bilingual diagnostic details. |

#### Example Response
```json
{
  "request_id": "req-102",
  "verified": true,
  "match_score": 0.4585,
  "threshold": 0.36,
  "review_threshold": 0.28,
  "status": "VERIFIED",
  "selfie_quality": {
    "face_count": 1,
    "face_width_px": 412,
    "face_height_px": 520,
    "blur_laplacian_var": 148.25,
    "mean_brightness": 134.8,
    "detection_confidence": 0.9812
  },
  "card_portrait_quality": {
    "face_count": 1,
    "face_width_px": 156,
    "face_height_px": 198,
    "blur_laplacian_var": 92.4,
    "mean_brightness": 122.1,
    "detection_confidence": 0.9415
  },
  "errors": []
}
```

---

### 5.4 Issue Active Liveness Challenge

`POST /api/v1/national-id/liveness/challenge`

Issues an unpredictable, short-lived, single-use signed JWT `challenge_token` and randomized facial action instructions in English and Persian. Returns HTTP `400` (`LIVENESS_DISABLED`) when `LIVENESS_ENABLED=false`.

#### Request
- **Headers:** `X-API-Key` or `Authorization: Bearer ...`
- **Query Parameter:**
  - `num_actions` *(integer, optional, default `2`, range `1..4`)*: Number of random actions to issue. Out-of-range values return HTTP `422`.

#### Response (`200 OK` — `ChallengeResponse`)

| Field | Type | Description |
|---|---|---|
| `challenge_token` | `string` | HS256-signed JWT containing nonce `jti`, `challenges`, `iat`, `exp`. Default TTL: `120s`. |
| `challenges` | `array<ChallengeAction>` | Action codes (`blink`, `turn_left`, `turn_right`, `look_up`, `look_down`). |
| `challenges_fa` | `array<string>` | Persian action labels corresponding 1:1 with `challenges`. |
| `expires_at` | `datetime` | UTC ISO-8601 expiration timestamp. |
| `instructions_en` | `array<string>` | Human-readable English instructions. |
| `instructions_fa` | `array<string>` | Human-readable Persian instructions. |

#### Challenge Action Catalog

| Action Enum | `challenges_fa` | `instructions_en` | `instructions_fa` |
|---|---|---|---|
| `blink` | پلک زدن | Blink both eyes naturally once. | یک بار به‌طور طبیعی پلک بزنید. |
| `turn_left` | چرخش سر به چپ | Slowly turn your head to the left. | سر خود را به آرامی به سمت چپ بچرخانید. |
| `turn_right` | چرخش سر به راست | Slowly turn your head to the right. | سر خود را به آرامی به سمت راست بچرخانید. |
| `look_up` | نگاه به بالا | Slightly tilt your head upward. | سر خود را کمی به سمت بالا بگیرید. |
| `look_down` | نگاه به پایین | Slightly tilt your head downward. | سر خود را کمی به سمت پایین بگیرید. |

#### Example Response
```json
{
  "challenge_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "challenges": ["blink", "turn_left"],
  "challenges_fa": ["پلک زدن", "چرخش سر به چپ"],
  "expires_at": "2026-12-08T00:02:00Z",
  "instructions_en": [
    "Blink both eyes naturally once.",
    "Slowly turn your head to the left."
  ],
  "instructions_fa": [
    "یک بار به‌طور طبیعی پلک بزنید.",
    "سر خود را به آرامی به سمت چپ بچرخانید."
  ]
}
```

---

### 5.5 Verify Face Video & Liveness

`POST /api/v1/national-id/verify-video`

Runs multi-frame face tracking, passive anti-spoofing (`MiniFASNetV2` + `MiniFASNetV1SE`), temporal & screen-moiré forensics, optional active challenge verification (MediaPipe `FaceLandmarker`), and face matching against the National ID card portrait.

#### Request
- **Content-Type:** `multipart/form-data`
- **Headers:** `X-API-Key` or `Authorization: Bearer ...`, optional `X-Request-ID`
- **Form Fields:**
  - `face_video` *(file, required)*: MP4, MOV, or WebM video (`1.5s–15.0s`, `<= 30 MB`, `>= 160×160`).
  - `national_card_image` *(file, required)*: JPEG or PNG National ID card image.
  - `challenge_token` *(string, optional)*: Token from `/liveness/challenge`. **Required** if server sets `LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`.

#### Response (`200 OK` — `VerifyVideoResponse`)

| Field | Type | Description |
|---|---|---|
| `request_id` | `string` | Request correlation ID. |
| `verified` | `boolean` | `true` only when `status == "VERIFIED"`. |
| `match_score` | `float` | Cosine similarity `[0.0, 1.0]` between card portrait and video face embedding centroid (computed from up to 8 sharpest frames). |
| `threshold` | `float` | Configured `FACE_VERIFY_THRESHOLD` (`0.36`). |
| `liveness_enabled` | `boolean` | Whether server-side liveness detection (`LIVENESS_ENABLED`) was enabled for this request. |
| `liveness_score` | `float` | Passive liveness score if `liveness_passed=true`, capped at `min(passive_liveness_score, 0.35)` if any liveness check failed, or `0.0` when `LIVENESS_ENABLED=false`. |
| `liveness_passed` | `boolean` | `true` only when `LIVENESS_ENABLED=true` and passive, temporal, embedding-consistency, tracking, and (if applicable) active challenge checks all pass. |
| `challenge_verified` | `boolean \| null` | `true`/`false` if `challenge_token` was supplied; `null` if no challenge token was used. |
| `spoof_signals` | `SpoofSignals` | Detailed anti-spoof diagnostics (see below). |
| `video_quality` | `VideoQualityMetrics` | `duration_seconds`, `fps`, `width`, `height`, `sampled_frames`, `valid_face_frames`, `mean_blur_laplacian_var`. |
| `status` | `enum` | `VERIFIED`, `NOT_MATCHED`, `LIVENESS_FAILED`, `FACE_NOT_DETECTED`, `VIDEO_QUALITY_INSUFFICIENT`, `MULTIPLE_FACES_DETECTED`, or `INCONCLUSIVE`. |
| `errors` | `array<ErrorDetail>` | Bilingual failure reasons. |

**`spoof_signals` Fields:**
- `static_frame_detected` *(bool)*: Frozen/still photo video detected.
- `passive_spoof_detected` *(bool)*: `passive_liveness_score < LIVENESS_PASSIVE_THRESHOLD` (`0.55`).
- `screen_replay_suspected` *(bool)*: Periodic LCD moiré spectral energy exceeded threshold (`> 0.34`).
- `planar_2d_motion_suspected` *(bool)*: Strong 2D bounding-box translation without 3D internal landmark perspective shift.
- `tracking_consistent` *(bool)*: Face tracking continuity `>= VIDEO_MIN_TRACK_CONSISTENCY` (`0.75`) and intra-video embedding consistency (`mean >= 0.65`, `min >= 0.50`).
- `multiple_faces_detected` *(bool)*: More than one face detected in any sampled frame.
- `temporal_motion_score` *(float)*: Frame-to-frame / face-patch pixel motion score.
- `passive_liveness_score` *(float)*: Raw `MiniFASNet` ensemble probability `[0.0, 1.0]`.
- `tracking_consistency_ratio` *(float)*: Ratio of continuously tracked face frames `[0.0, 1.0]`.

#### Example Response
```json
{
  "request_id": "req-103",
  "verified": true,
  "match_score": 0.4593,
  "threshold": 0.36,
  "liveness_score": 0.9996,
  "liveness_passed": true,
  "challenge_verified": true,
  "spoof_signals": {
    "static_frame_detected": false,
    "passive_spoof_detected": false,
    "screen_replay_suspected": false,
    "planar_2d_motion_suspected": false,
    "tracking_consistent": true,
    "multiple_faces_detected": false,
    "temporal_motion_score": 0.03067,
    "passive_liveness_score": 0.9996,
    "tracking_consistency_ratio": 1.0
  },
  "video_quality": {
    "duration_seconds": 6.0,
    "fps": 30.0,
    "width": 720,
    "height": 1280,
    "sampled_frames": 24,
    "valid_face_frames": 24,
    "mean_blur_laplacian_var": 88.45
  },
  "status": "VERIFIED",
  "errors": []
}
```

---

### 5.6 Complete Identity Verification

`POST /api/v1/national-id/verify`

Executes the consolidated KYC check in a single stateless call: validates caller-supplied OCR identity data, localizes/orients the National ID card portrait, runs selfie face verification, and runs video face + liveness verification.

#### Request
- **Content-Type:** `multipart/form-data`
- **Headers:** `X-API-Key` or `Authorization: Bearer ...`, optional `X-Request-ID`

| Field | Kind | Required | Description |
|---|---|---|---|
| `national_card_image` | `file` | **Yes** | JPEG or PNG National ID card image. |
| `face_image` | `file` | **Yes** | JPEG or PNG selfie image. |
| `face_video` | `file` | Conditional | MP4, MOV, or WebM liveness video. Required when `LIVENESS_ENABLED=true`; optional when `LIVENESS_ENABLED=false` (omitting it sets `video_verification` to `null`). |
| `national_id` | `string` (form) | **Yes** | 10-digit National ID (Persian/Arabic/ASCII digits; hyphenated old format accepted). |
| `first_name` | `string` (form) | **Yes** | Citizen's first name. |
| `last_name` | `string` (form) | **Yes** | Citizen's last name. |
| `father_name` | `string` (form) | **Yes** | Citizen's father's name. |
| `birth_date` | `string` (form) | **Yes** | Jalali birth date (`YYYY/MM/DD`, `YYYY-MM-DD`, or `YYYYMMDD`, Persian or ASCII digits). |
| `card_type` | `string` (form) | No | `new_smart`, `old_paper`, or `unknown`. If omitted/blank, classified visually from the card image. |
| `challenge_token` | `string` (form) | Conditional | Token from `/liveness/challenge`. Required if `LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`. |

> **Note:** Omitting any required file or text form field returns HTTP `422 Unprocessable Entity` from FastAPI validation.

#### Response (`200 OK` — `CompleteVerificationResponse`)

| Field | Type | Description |
|---|---|---|
| `request_id` | `string` | Request correlation ID. |
| `overall_status` | `enum` | `VERIFIED`, `REJECTED`, or `MANUAL_REVIEW`. |
| `verified` | `boolean` | `true` only when `overall_status == "VERIFIED"`. |
| `manual_review_required` | `boolean` | `true` only when `overall_status == "MANUAL_REVIEW"`. |
| `ocr` | `ExtractResponse` | Validated & normalized identity payload (`field_confidences` set to `1.0` for present normalized fields and `0.0` for empty/unparsed fields). |
| `face_verification` | `VerifyFaceResponse` | Selfie-to-card verification result. |
| `video_verification` | `VerifyVideoResponse` | Video-to-card + liveness verification result. |
| `errors` | `array<ErrorDetail>` | Combined errors from `ocr`, `face_verification`, and `video_verification`. |

#### Example Response
```json
{
  "request_id": "kyc-2026-0001",
  "overall_status": "VERIFIED",
  "verified": true,
  "manual_review_required": false,
  "ocr": {
    "request_id": "kyc-2026-0001",
    "card_type": "new_smart",
    "card_orientation_corrected_deg": 0,
    "national_id": "0499370899",
    "first_name": "علی",
    "last_name": "ترکی",
    "father_name": "جواد",
    "birth_date": "1378/07/21",
    "original_values": {
      "national_id": "۰۴۹۹۳۷۰۸۹۹",
      "first_name": "علی",
      "last_name": "ترکی",
      "father_name": "جواد",
      "birth_date": "۱۳۷۸/۰۷/۲۱"
    },
    "field_confidences": {
      "national_id": 1.0,
      "first_name": 1.0,
      "last_name": 1.0,
      "father_name": 1.0,
      "birth_date": 1.0
    },
    "national_id_valid": true,
    "portrait_detected": true,
    "extraction_status": "SUCCESS",
    "errors": []
  },
  "face_verification": { "...VerifyFaceResponse..." },
  "video_verification": { "...VerifyVideoResponse..." },
  "errors": []
}
```

---

## 6. Decision Logic & Thresholds

### Face & Video Cosine Similarity Bands (Default Configuration)

| Score Band (`match_score`) | Face Endpoint `status` | Video Endpoint `status` (if liveness & tracking pass) |
|---|---|---|
| `>= 0.36` (`FACE_VERIFY_THRESHOLD`) | `VERIFIED` (`verified=true`) | `VERIFIED` (`verified=true`) |
| `0.28 <= score < 0.36` (`FACE_REVIEW_THRESHOLD`) | `INCONCLUSIVE` (`verified=false`) | `INCONCLUSIVE` (`verified=false`) |
| `< 0.28` | `NOT_MATCHED` (`verified=false`) | `NOT_MATCHED` (`verified=false`) |

### Complete Verification (`overall_status`) Evaluation Order

1. **`REJECTED` (`verified=false`, `manual_review_required=false`)** if **any** hard rejection occurs:
   - `ocr.national_id_valid == false`
   - `ocr.extraction_status == "FAILED"`
   - `face_verification.status == "NOT_MATCHED"`
   - `video_verification.status` is `"NOT_MATCHED"`, `"LIVENESS_FAILED"`, or `"MULTIPLE_FACES_DETECTED"`
2. **`VERIFIED` (`verified=true`, `manual_review_required=false`)** only if **all** succeed:
   - `ocr.extraction_status == "SUCCESS"` AND `ocr.national_id_valid == true` AND `ocr.portrait_detected == true`
   - `face_verification.verified == true`
   - When `LIVENESS_ENABLED=true`: `video_verification.verified == true` AND `video_verification.liveness_passed == true`
   - When `LIVENESS_ENABLED=false`: `video_verification` is `null` (when `face_video` is omitted) or `video_verification.verified == true`
3. **`MANUAL_REVIEW` (`verified=false`, `manual_review_required=true`)** for all remaining cases:
   - E.g. borderline similarity (`INCONCLUSIVE`), `LOW_QUALITY` selfie, `FACE_NOT_DETECTED`, `VIDEO_QUALITY_INSUFFICIENT`, `TRACKING_INCONCLUSIVE`, invalid `birth_date` (when National ID is valid), or `missing_count` 1–2 on OCR fields.

### Suggested Downstream Business Routing

- **`VERIFIED`:** Auto-approve KYC step.
- **`REJECTED`:** Reject verification attempt; inspect `errors[].code` to decide whether to allow retry (e.g., `CHALLENGE_EXPIRED`, `ACTIVE_CHALLENGE_FAILED`, `INVALID_NATIONAL_ID`) or flag fraud/spoofing (e.g., `PASSIVE_LIVENESS_FAILED`, `SCREEN_REPLAY_SUSPECTED`, `FACE_MISMATCH`).
- **`MANUAL_REVIEW`:** Route captured assets to human compliance review or prompt the user to re-capture clearer media if the error code is a quality/detection issue (`LOW_QUALITY_*`, `VIDEO_QUALITY_INSUFFICIENT`, `FACE_NOT_DETECTED`).

---

## 7. Error Handling & Bilingual Error Catalog

### 7.1 HTTP Error Payload Shapes

#### Domain Exceptions (`400`, `401`, `413`, `415`, `429`)
All `VerificationError` responses share a uniform bilingual JSON format:
```json
{
  "code": "UNSUPPORTED_IMAGE_FORMAT",
  "message_en": "Image 'face_image' must be a valid JPEG or PNG file (detected: application/pdf).",
  "message_fa": "تصویر «تصویر چهره» باید یک فایل معتبر JPEG یا PNG باشد (فرمت تشخیص‌داده‌شده: application/pdf).",
  "field": null
}
```
> Note: On top-level HTTP exceptions raised during upload reading or auth, `field` may be `null` (the affected field name is embedded in `message_en` / `message_fa`). Inside `200 OK` `errors[]` lists, `field` is populated when applicable (e.g. `"national_id"`, `"face_image"`, `"face_video"`, `"challenge_token"`).

#### Request Schema Validation Errors (`422 Unprocessable Entity`)
Missing required multipart fields or invalid query/enum parameters (e.g., `num_actions=10` or `card_type=invalid`) return FastAPI's standard validation payload:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "national_id"],
      "msg": "Field required",
      "input": null
    }
  ]
}
```

### 7.2 Complete Error Code Reference

#### Authentication & Rate Limiting (HTTP `401` / `429`)
| Code | HTTP Status | Meaning |
|---|---|---|
| `UNAUTHORIZED` | `401` | Missing credentials, invalid `X-API-Key`, invalid/expired Bearer JWT, or Bearer auth not configured (`JWT_SECRET_KEY` empty outside debug mode). |
| `RATE_LIMIT_EXCEEDED` | `429` | Client exceeded `RATE_LIMIT_REQUESTS` in `RATE_LIMIT_WINDOW_SECONDS`. Inspect `Retry-After` response header. |

#### Upload & Media Validation (HTTP `400` / `413` / `415` or `200` for decoded video frames)
| Code | HTTP Status | Meaning |
|---|---|---|
| `EMPTY_FILE` | `400` | Uploaded file is 0 bytes. |
| `FILE_TOO_LARGE` | `413` | Image exceeds `MAX_IMAGE_BYTES` (`10 MB`) or video exceeds `MAX_VIDEO_BYTES` (`30 MB`). |
| `UNSUPPORTED_IMAGE_FORMAT` | `415` | Magic bytes are not JPEG or PNG. |
| `UNSUPPORTED_VIDEO_FORMAT` | `415` | Magic bytes are not MP4, MOV, WebM (or MKV). |
| `IMAGE_RESOLUTION_TOO_LARGE` | `400` | Image exceeds `MAX_IMAGE_PIXELS` (`25,000,000` pixels). |
| `MALFORMED_IMAGE` | `400` | Image is corrupted or cannot be decoded. |
| `IMAGE_TOO_SMALL` | `400` | Image dimensions are below `64 × 64` px. |
| `MALFORMED_VIDEO` | `400` | Video container/stream cannot be opened, has unsupported codec, invalid FPS/frame count, or `< 160 × 160` px. |
| `VIDEO_TOO_SHORT` | `400` | Video duration is under `MIN_VIDEO_DURATION_SECONDS` (`1.5s`). |
| `VIDEO_TOO_LONG` | `400` | Video duration exceeds `MAX_VIDEO_DURATION_SECONDS` (`15.0s`). |
| `LIVENESS_DISABLED` | `400` | Returned by `/liveness/challenge` when `LIVENESS_ENABLED=false`. |
| `VIDEO_TOO_FEW_FRAMES` | `200` | Fewer than 4 frames could be decoded from the video. |

#### Card OCR & Field Validation (`errors[]` in `200 OK`)
| Code | Meaning |
|---|---|
| `CARD_FORMAT_UNKNOWN` | Could not classify card as `new_smart` or `old_paper` (only emitted by `/extract`). |
| `CARD_PORTRAIT_NOT_DETECTED` | Portrait photo could not be reliably detected on the National ID card. |
| `INVALID_NATIONAL_ID` | Failed Mod-11 / format validation (`EMPTY_NATIONAL_ID`, `NO_DIGITS_FOUND`, `INVALID_LENGTH`, `REPEATED_DIGITS`, `CHECKSUM_MISMATCH`). |
| `INVALID_BIRTH_DATE` | Failed Jalali date parsing/validation (`EMPTY_BIRTH_DATE`, `UNPARSEABLE_DATE`, `YEAR_OUT_OF_RANGE`, `INVALID_JALALI_DATE`). |
| `MISSING_FIELD` | Required field could not be read or was empty. |
| `LOW_OCR_CONFIDENCE` | Field OCR confidence is below `OCR_MIN_FIELD_CONFIDENCE` (`0.40`). |

#### Face Quality & Matching (`errors[]` in `200 OK`)
| Code | Meaning |
|---|---|
| `FACE_NOT_DETECTED` | No usable face detected in selfie or across enough video frames. |
| `MULTIPLE_FACES_DETECTED` | More than 1 face detected in selfie or video. |
| `LOW_QUALITY_FACE_TOO_SMALL` | Detected face bounding box is `< FACE_MIN_SIZE_PX` (`64` px). |
| `LOW_QUALITY_FACE_CLIPPED` | Face extends >15% beyond image borders. |
| `LOW_QUALITY_BLURRY` | Face Laplacian variance `< FACE_MIN_LAPLACIAN_VAR` (`35.0`). |
| `LOW_QUALITY_LIGHTING` | Face mean brightness outside `35.0–235.0`. |
| `LOW_QUALITY` | Generic selfie quality fallback code. |
| `FACE_MATCH_INCONCLUSIVE` | Selfie similarity is in the manual-review band (`[0.28, 0.36)`). |
| `FACE_MISMATCH` | Selfie similarity is below `FACE_REVIEW_THRESHOLD` (`< 0.28`). |

#### Video Liveness & Challenges (`errors[]` in `200 OK`)
| Code | Meaning |
|---|---|
| `CHALLENGE_TOKEN_REQUIRED` | Server policy (`LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`) requires `challenge_token`. |
| `CHALLENGE_EXPIRED` | `challenge_token` passed `CHALLENGE_TTL_SECONDS` (`120s`). |
| `CHALLENGE_REPLAYED` | `challenge_token` nonce (`jti`) was already used in a previous request. |
| `CHALLENGE_INVALID` | Invalid signature, malformed claims, or unsupported challenge action. |
| `VIDEO_QUALITY_INSUFFICIENT` | Video face size, blur, or brightness failed quality thresholds. |
| `STATIC_IMAGE_DETECTED` | Video lacks natural temporal pixel/landmark motion. |
| `PLANAR_SPOOF_SUSPECTED` | Bounding box translates rigidly in 2D without 3D perspective change. |
| `SCREEN_REPLAY_SUSPECTED` | High-frequency periodic screen moiré artifacts detected. |
| `PASSIVE_LIVENESS_FAILED` | `MiniFASNet` passive anti-spoof score `< LIVENESS_PASSIVE_THRESHOLD` (`0.55`). |
| `FACE_TRACKING_INCONSISTENT` | Intra-video face embeddings vary too much (possible face swap/cut). |
| `TRACKING_INCONCLUSIVE` | Face tracking continuity ratio `< VIDEO_MIN_TRACK_CONSISTENCY` (`0.75`). |
| `ACTIVE_CHALLENGE_FAILED` | One or more requested actions were not detected in the video. Sub-reasons embedded in `message_en`/`message_fa`: `ACTIVE_LIVENESS_MODEL_UNAVAILABLE`, `INSUFFICIENT_LANDMARK_FRAMES`, `CHALLENGE_BLINK_NOT_DETECTED`, `CHALLENGE_TURN_LEFT_NOT_DETECTED`, `CHALLENGE_TURN_RIGHT_NOT_DETECTED`, `CHALLENGE_LOOK_UP_NOT_DETECTED`, `CHALLENGE_LOOK_DOWN_NOT_DETECTED`. |
| `VIDEO_FACE_MATCH_INCONCLUSIVE` | Video face similarity is in `[0.28, 0.36)`. |
| `VIDEO_FACE_MISMATCH` | Video face similarity is `< 0.28`. |

---

## 8. Client Integration Examples

### 8.1 cURL Examples

```bash
BASE_URL="http://localhost:9090"
API_KEY="dev-local-api-key-change-me"

# 1. Readiness check
curl -s "${BASE_URL}/health/ready"

# 2. Extract OCR fields from National ID card
curl -s -X POST "${BASE_URL}/api/v1/national-id/extract" \
  -H "X-API-Key: ${API_KEY}" \
  -H "X-Request-ID: demo-extract-001" \
  -F "national_card_image=@example_national_cards/nationalCard1.jpg"

# 3. Issue active liveness challenge (2 random actions)
curl -s -X POST "${BASE_URL}/api/v1/national-id/liveness/challenge?num_actions=2" \
  -H "X-API-Key: ${API_KEY}"

# 4. Complete KYC verification
curl -s -X POST "${BASE_URL}/api/v1/national-id/verify" \
  -H "X-API-Key: ${API_KEY}" \
  -H "X-Request-ID: demo-verify-001" \
  -F "national_card_image=@example_national_cards/nationalCard1.jpg" \
  -F "face_image=@example_self_images/self1.jpg" \
  -F "face_video=@example_self_videos/self_verification_1.mp4" \
  -F "national_id=0850207533" \
  -F "first_name=علی" \
  -F "last_name=ترکی" \
  -F "father_name=جواد" \
  -F "birth_date=1378/07/21" \
  -F "card_type=new_smart" \
  -F "challenge_token=<TOKEN_FROM_STEP_3>"
```

### 8.2 Python Backend Client (`httpx`)

```python
import time
from pathlib import Path
import httpx
import jwt  # optional, if authenticating via Bearer JWT instead of X-API-Key


class NationalIdClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        jwt_secret: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._jwt_secret = jwt_secret
        self._client = httpx.Client(base_url=self._base_url, timeout=timeout_seconds)

    def _auth_headers(self, request_id: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        elif self._jwt_secret:
            now = int(time.time())
            token = jwt.encode(
                {"sub": "kyc-backend", "iat": now, "exp": now + 300},
                self._jwt_secret,
                algorithm="HS256",
            )
            headers["Authorization"] = f"Bearer {token}"
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    def _request_with_retry(self, method: str, path: str, **kwargs) -> dict:
        resp = self._client.request(method, path, **kwargs)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "5"))
            time.sleep(retry_after)
            resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def extract_card(self, card_path: Path, request_id: str | None = None) -> dict:
        with card_path.open("rb") as f:
            return self._request_with_retry(
                "POST",
                "/api/v1/national-id/extract",
                headers=self._auth_headers(request_id),
                files={"national_card_image": (card_path.name, f, "image/jpeg")},
            )

    def issue_challenge(self, num_actions: int = 2) -> dict:
        return self._request_with_retry(
            "POST",
            f"/api/v1/national-id/liveness/challenge?num_actions={num_actions}",
            headers=self._auth_headers(),
        )

    def verify_complete(
        self,
        *,
        card_path: Path,
        selfie_path: Path,
        video_path: Path,
        ocr_fields: dict[str, str],
        challenge_token: str | None = None,
        request_id: str | None = None,
    ) -> dict:
        data = {
            "national_id": ocr_fields["national_id"],
            "first_name": ocr_fields["first_name"],
            "last_name": ocr_fields["last_name"],
            "father_name": ocr_fields["father_name"],
            "birth_date": ocr_fields["birth_date"],
        }
        if ocr_fields.get("card_type"):
            data["card_type"] = ocr_fields["card_type"]
        if challenge_token:
            data["challenge_token"] = challenge_token

        with (
            card_path.open("rb") as card_f,
            selfie_path.open("rb") as selfie_f,
            video_path.open("rb") as video_f,
        ):
            return self._request_with_retry(
                "POST",
                "/api/v1/national-id/verify",
                headers=self._auth_headers(request_id),
                files={
                    "national_card_image": (card_path.name, card_f, "image/jpeg"),
                    "face_image": (selfie_path.name, selfie_f, "image/jpeg"),
                    "face_video": (video_path.name, video_f, "video/mp4"),
                },
                data=data,
            )

    def close(self) -> None:
        self._client.close()
```

### 8.3 Node.js / TypeScript Backend Client (`fetch`, Node 18+)

```typescript
import fs from "node:fs";
import path from "node:path";

interface VerifyParams {
  baseUrl: string;
  apiKey: string;
  requestId?: string;
  cardImagePath: string;
  selfieImagePath: string;
  faceVideoPath: string;
  nationalId: string;
  firstName: string;
  lastName: string;
  fatherName: string;
  birthDate: string;
  cardType?: "new_smart" | "old_paper" | "unknown";
  challengeToken?: string;
}

function fileBlob(filePath: string, mimeType: string): Blob {
  const bytes = fs.readFileSync(filePath);
  return new Blob([bytes], { type: mimeType });
}

export async function verifyCompleteIdentity(params: VerifyParams) {
  const form = new FormData();
  form.append("national_card_image", fileBlob(params.cardImagePath, "image/jpeg"), path.basename(params.cardImagePath));
  form.append("face_image", fileBlob(params.selfieImagePath, "image/jpeg"), path.basename(params.selfieImagePath));
  form.append("face_video", fileBlob(params.faceVideoPath, "video/mp4"), path.basename(params.faceVideoPath));

  form.append("national_id", params.nationalId);
  form.append("first_name", params.firstName);
  form.append("last_name", params.lastName);
  form.append("father_name", params.fatherName);
  form.append("birth_date", params.birthDate);
  if (params.cardType) form.append("card_type", params.cardType);
  if (params.challengeToken) form.append("challenge_token", params.challengeToken);

  const headers: Record<string, string> = {
    "X-API-Key": params.apiKey,
  };
  if (params.requestId) {
    headers["X-Request-ID"] = params.requestId;
  }

  const res = await fetch(`${params.baseUrl.replace(/\/$/, "")}/api/v1/national-id/verify`, {
    method: "POST",
    headers,
    body: form,
    signal: AbortSignal.timeout(90_000),
  });

  const payload = await res.json();
  if (!res.ok) {
    // Domain HTTP error (400/401/413/415/429) or FastAPI 422
    throw new Error(`HTTP ${res.status}: ${JSON.stringify(payload)}`);
  }
  return payload;
}
```

---

## 9. Deployment, Timeouts & Operational Considerations

### 9.1 Latency & Timeout Sizing

The service strictly enforces **CPU-only inference** (`ENABLE_GPU=false`, `ONNX_PROVIDERS=CPUExecutionProvider`). Empirical latency measurements on a 2-core / 4-thread CPU host (see [Model Evaluation](MODEL_EVALUATION.md)) and recommended client/proxy timeouts:

| Endpoint | Observed / Estimated Low-Core CPU Latency | Recommended Client / Reverse-Proxy Timeout |
|---|---|---|
| `GET /health/*` | `< 10ms` (lightweight state/JSON response) | `5s` |
| `POST /liveness/challenge` | `< 10ms` (JWT signing only) | `10s` |
| `POST /verify-face` | `~1.0–1.5s` (observed in `MODEL_EVALUATION.md`) | `15–30s` |
| `POST /verify-video` | `~5.49s` (observed on 6s / 24-frame sample in `MODEL_EVALUATION.md`) | `30–60s` |
| `POST /verify` | `~7s` estimated (combines face + video pipelines; skips EasyOCR) | `45–60s` |
| `POST /extract` | `~30–40s` (observed in `MODEL_EVALUATION.md`; faster on 8+ vCPU) | `90–120s` |

> **Reverse Proxy Note:** Ensure Nginx/Envoy/Ingress `proxy_read_timeout` and `client_max_body_size` allow at least `55 MB` multipart uploads (card image + selfie image + 30 MB video + form data) and `120s` response timeouts.

### 9.2 Key Service Configuration Variables (`.env`)

| Variable | Default | Notes for Integrating Teams |
|---|---|---|
| `APP_ENV` | `development` | Set to `production` in prod; disables `/docs` and `/redoc` and enforces production debug safeguards. |
| `API_KEYS` | `dev-local-api-key-change-me` | Comma-separated API keys for `X-API-Key` auth. Rotate with strong random secrets in production. |
| `JWT_SECRET_KEY` | `""` | HS256 secret for `Authorization: Bearer` tokens. Must be non-empty in production if using Bearer auth. |
| `CHALLENGE_SIGNING_KEY` | `dev-challenge-secret-change-me` | Secret for signing active liveness `challenge_token`s. Must be shared across replicas. |
| `CHALLENGE_TTL_SECONDS` | `120` | Validity window for active liveness challenge tokens. |
| `LIVENESS_ENABLED` | `true` | Set `false` to disable passive, temporal, and active liveness checks (skips loading liveness models, returns `400 LIVENESS_DISABLED` on `/liveness/challenge`, and makes `face_video` optional on `/verify`). |
| `LIVENESS_REQUIRE_ACTIVE_CHALLENGE` | `false` | Set `true` to reject `/verify-video` and `/verify` requests that omit `challenge_token`. |
| `LIVENESS_ACTIVE_MIRRORED_VIDEO` | `false` | Set `true` if client front-camera video streams are horizontally mirrored. |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `60` / `60` | Sliding-window rate limit per credential. Set `RATE_LIMIT_REQUESTS=0` to delegate rate limiting to an upstream gateway. |
| `MAX_IMAGE_BYTES` / `MAX_VIDEO_BYTES` | `10485760` / `31457280` | Upload size caps (10 MB images, 30 MB video). |
| `FACE_VERIFY_THRESHOLD` / `FACE_REVIEW_THRESHOLD` | `0.36` / `0.28` | Cosine similarity thresholds separating `VERIFIED`, `INCONCLUSIVE`, and `NOT_MATCHED`. |
| `LIVENESS_PASSIVE_THRESHOLD` | `0.55` | Minimum `MiniFASNet` ensemble probability for passive liveness. |
| `OCR_MIN_FIELD_CONFIDENCE` | `0.40` | Minimum per-field confidence in `/extract` before flagging `MANUAL_REVIEW`. |
| `CORS_ALLOWED_ORIGINS` | `""` | Comma-separated origins if browser apps call the API directly (not recommended with static `X-API-Key`). |
