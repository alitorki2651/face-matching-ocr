# REST API Reference

> For end-to-end integration flows, authentication setup, media constraints, complete error catalog, and client code examples, see the [Application Integration Guide](INTEGRATION.md).

All `/api/v1/national-id/*` endpoints require either:
- `X-API-Key: <configured-api-key>`
- `Authorization: Bearer <HS256-JWT>`

---

## 1. Extract National ID Information
`POST /api/v1/national-id/extract` (`multipart/form-data`)

- **Inputs:**
  - `national_card_image` (file, JPEG/PNG, required)
- **Key Outputs:**
  - `card_type`: `new_smart | old_paper | unknown`
  - `card_orientation_corrected_deg`: `0 | 90 | 180 | 270`
  - `national_id`, `first_name`, `last_name`, `father_name`, `birth_date` (normalized)
  - `original_values` (preserved Persian strings)
  - `field_confidences` (`0.0–1.0` per field)
  - `national_id_valid` (Mod-11 checksum boolean)
  - `portrait_detected` (bool)
  - `extraction_status`: `SUCCESS | PARTIAL | MANUAL_REVIEW | FAILED`
  - `errors`: list of `{ code, message_en, message_fa, field }` objects

---

## 2. Verify Face Image
`POST /api/v1/national-id/verify-face` (`multipart/form-data`)

- **Inputs:**
  - `face_image` (file, JPEG/PNG, required)
  - `national_card_image` (file, JPEG/PNG, required)
- **Key Outputs:**
  - `verified` (bool), `match_score`, `threshold`, `review_threshold`
  - `status`: `VERIFIED | NOT_MATCHED | FACE_NOT_DETECTED | LOW_QUALITY | INCONCLUSIVE`
  - `selfie_quality`, `card_portrait_quality`, `errors`

---

## 3. Issue Unpredictable Active Liveness Challenge
`POST /api/v1/national-id/liveness/challenge?num_actions=2`

- **Outputs:** Single-use signed `challenge_token`, randomized `challenges` (`blink`, `turn_left`, `turn_right`, `look_up`, `look_down`), Persian action labels `challenges_fa`, `expires_at`, English `instructions_en`, and Persian `instructions_fa`.
- **Note:** Returns HTTP `400` (`LIVENESS_DISABLED`) when `LIVENESS_ENABLED=false`.

---

## 4. Verify Face Video & Liveness
`POST /api/v1/national-id/verify-video` (`multipart/form-data`)

- **Inputs:**
  - `face_video` (file, MP4/MOV/WebM, required)
  - `national_card_image` (file, JPEG/PNG, required)
  - `challenge_token` (string, optional unless `LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`)
- **Outputs:**
  - `verified`, `match_score`, `threshold`, `liveness_enabled`, `liveness_score`, `liveness_passed`, `challenge_verified`
  - `spoof_signals` (`static_frame_detected`, `passive_spoof_detected`, `screen_replay_suspected`, `planar_2d_motion_suspected`, `tracking_consistent`, `multiple_faces_detected`)
  - `status`: `VERIFIED | NOT_MATCHED | LIVENESS_FAILED | FACE_NOT_DETECTED | VIDEO_QUALITY_INSUFFICIENT | MULTIPLE_FACES_DETECTED | INCONCLUSIVE`
  - When `LIVENESS_ENABLED=false`, video face matching still runs while passive, temporal, and active challenge checks are skipped (`liveness_enabled=false`, `liveness_passed=false`, `liveness_score=0.0`).

---

## 5. Complete Identity Verification
`POST /api/v1/national-id/verify` (`multipart/form-data`)

- **Inputs:**
  - `national_card_image` (file, JPEG/PNG, required — used for portrait matching)
  - `face_image` (file, JPEG/PNG, required)
  - `face_video` (file, MP4/MOV/WebM, required when `LIVENESS_ENABLED=true`; optional when `LIVENESS_ENABLED=false`)
  - `national_id` (form field, required — normalized & validated via Mod-11 checksum)
  - `first_name` (form field, required)
  - `last_name` (form field, required)
  - `father_name` (form field, required)
  - `birth_date` (form field, required — normalized & validated as Jalali date)
  - `card_type` (form field, optional — `new_smart | old_paper | unknown`)
  - `challenge_token` (form field, optional unless `LIVENESS_REQUIRE_ACTIVE_CHALLENGE=true`)
- **Outputs:** Consolidated `ocr` (validated from request data), `face_verification`, `video_verification`, `overall_status` (`VERIFIED | REJECTED | MANUAL_REVIEW`), `verified`, `manual_review_required`, `errors` (`{ code, message_en, message_fa, field }`).

---

## Error Responses

All domain HTTP exceptions (`400`, `401`, `413`, `415`, `429`) and `errors[]` entries return both English and Persian messages:

```json
{
  "code": "RATE_LIMIT_EXCEEDED",
  "message_en": "Rate limit exceeded. Retry after 60 seconds.",
  "message_fa": "تعداد درخواست‌ها از حد مجاز فراتر رفته است. لطفاً پس از 60 ثانیه دوباره تلاش کنید.",
  "field": null
}
```

---

## 6. Health Probes
- `GET /health/live` — Process liveness
- `GET /health/ready` — Model & service readiness
