# REST API Reference

All `/api/v1/national-id/*` endpoints require either:
- `X-API-Key: <configured-api-key>`
- `Authorization: Bearer <HS256-JWT>`

---

## 1. Extract National ID Information
`POST /api/v1/national-id/extract` (`multipart/form-data`)

- **Inputs:**
  - `national_card_image` (file, JPEG/PNG, required)
  - `create_session` (bool, optional, default `false`) — issues short-lived encrypted `session_id` for subsequent face/video checks
- **Key Outputs:**
  - `card_type`: `new_smart | old_paper | unknown`
  - `card_orientation_corrected_deg`: `0 | 90 | 180 | 270`
  - `national_id`, `first_name`, `last_name`, `father_name`, `birth_date` (normalized)
  - `original_values` (preserved Persian strings)
  - `field_confidences` (`0.0–1.0` per field)
  - `national_id_valid` (Mod-11 checksum boolean)
  - `portrait_detected` (bool)
  - `extraction_status`: `SUCCESS | PARTIAL | MANUAL_REVIEW | FAILED`

---

## 2. Verify Face Image
`POST /api/v1/national-id/verify-face` (`multipart/form-data`)

- **Inputs:**
  - `face_image` (file, JPEG/PNG, required)
  - `national_card_image` (file, optional if `session_id` provided)
  - `session_id` (string, optional if `national_card_image` provided)
- **Key Outputs:**
  - `verified` (bool), `match_score`, `threshold`, `review_threshold`
  - `status`: `VERIFIED | NOT_MATCHED | FACE_NOT_DETECTED | LOW_QUALITY | INCONCLUSIVE`
  - `selfie_quality`, `card_portrait_quality`, `errors`

---

## 3. Issue Unpredictable Active Liveness Challenge
`POST /api/v1/national-id/liveness/challenge?num_actions=2`

- **Outputs:** Single-use signed `challenge_token`, randomized `challenges` (`blink`, `turn_left`, `turn_right`, `look_up`, `look_down`), Persian action labels `challenges_fa`, `expires_at`, English `instructions`, and Persian `instructions_fa`.

---

## 4. Verify Face Video & Liveness
`POST /api/v1/national-id/verify-video` (`multipart/form-data`)

- **Inputs:**
  - `face_video` (file, MP4/MOV/WebM, required)
  - `national_card_image` OR `session_id`
  - `challenge_token` (string, optional unless `LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`)
  - `async_mode` (query bool, optional; automatically triggered if video exceeds `VIDEO_SYNC_MAX_BYTES`)
- **Sync Output:**
  - `verified`, `match_score`, `threshold`, `liveness_score`, `liveness_passed`, `challenge_verified`
  - `spoof_signals` (`static_frame_detected`, `passive_spoof_detected`, `screen_replay_suspected`, `planar_2d_motion_suspected`, `tracking_consistent`, `multiple_faces_detected`)
  - `status`: `VERIFIED | NOT_MATCHED | LIVENESS_FAILED | FACE_NOT_DETECTED | VIDEO_QUALITY_INSUFFICIENT | MULTIPLE_FACES_DETECTED | INCONCLUSIVE`
- **Async Output (`202 Accepted`):** `job_id`, `status: "PENDING"`, `poll_url`

---

## 5. Complete Identity Verification
`POST /api/v1/national-id/verify` (`multipart/form-data`)

- **Inputs:** `national_card_image`, `face_image`, `face_video`, optional `challenge_token`, optional `async_mode`
- **Outputs:** Consolidated `ocr`, `face_verification`, `video_verification`, `overall_status` (`VERIFIED | REJECTED | MANUAL_REVIEW | PROCESSING`), `verified`, `manual_review_required`, `errors`.

---

## 6. Poll Async Job & Health Probes
- `GET /api/v1/national-id/jobs/{job_id}` — Poll `PENDING | PROCESSING | COMPLETED | FAILED`
- `GET /health/live` — Process liveness
- `GET /health/ready` — Model & Redis readiness

