"""Integration tests for stateless FastAPI REST endpoints, auth, rate-limits, and request OCR."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from tests.conftest import encode_jpeg, write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.exceptions import ChallengeError, VerificationError
from id_verification.core.security import ChallengeTokenManager
from id_verification.main import create_app
from id_verification.pipelines.card.pipeline import build_validated_extract_response
from id_verification.schemas.common import (
    CardType,
    ChallengeAction,
    ErrorDetail,
    ExtractionStatus,
    FaceVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import (
    ExtractResponse,
    FieldConfidences,
    OcrDataInput,
    OriginalFieldValues,
)
from id_verification.schemas.verification import CompleteVerificationResponse
from id_verification.schemas.video import ChallengeResponse, SpoofSignals, VerifyVideoResponse
from id_verification.services.verification_service import _compute_overall_decision


class _StubService:
    def __init__(self, challenge_mgr: ChallengeTokenManager, settings: Settings) -> None:
        self._chal = challenge_mgr
        self._settings = settings

    def extract_national_id(self, card_bytes: bytes, request_id: str) -> ExtractResponse:
        return ExtractResponse(
            request_id=request_id,
            card_type=CardType.NEW_SMART,
            card_orientation_corrected_deg=90,
            national_id="0499370899",
            first_name="علی",
            last_name="ترکی",
            father_name="جواد",
            birth_date="1378/07/21",
            original_values=OriginalFieldValues(
                national_id="۰۴۹۹۳۷۰۸۹۹",
                first_name="علی",
                last_name="ترکی",
                father_name="جواد",
                birth_date="۱۳۷۸/۰۷/۲۱",
            ),
            field_confidences=FieldConfidences(
                national_id=0.95,
                first_name=0.92,
                last_name=0.91,
                father_name=0.90,
                birth_date=0.93,
            ),
            national_id_valid=True,
            portrait_detected=True,
            extraction_status=ExtractionStatus.SUCCESS,
        )

    def verify_face(self, face_bytes: bytes, request_id: str, card_bytes: bytes) -> VerifyFaceResponse:
        return VerifyFaceResponse(
            request_id=request_id,
            verified=True,
            match_score=0.72,
            threshold=0.40,
            review_threshold=0.32,
            status=FaceVerificationStatus.VERIFIED,
        )

    def issue_liveness_challenge(self, num_actions: int = 2) -> ChallengeResponse:
        if not self._settings.liveness_enabled:
            raise VerificationError.from_template("LIVENESS_DISABLED", status_code=400)
        issued = self._chal.issue(num_actions=num_actions)
        return ChallengeResponse(
            challenge_token=issued.challenge_token,
            challenges=issued.challenges,
            challenges_fa=issued.challenges_fa,
            expires_at=issued.expires_at,
            instructions_en=issued.instructions_en,
            instructions_fa=issued.instructions_fa,
        )

    def verify_video(
        self,
        video_bytes: bytes,
        request_id: str,
        card_bytes: bytes,
        challenge_token: str | None = None,
    ) -> VerifyVideoResponse:
        if not self._settings.liveness_enabled:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=True,
                match_score=0.69,
                threshold=0.40,
                liveness_enabled=False,
                liveness_score=0.0,
                liveness_passed=False,
                challenge_verified=None,
                spoof_signals=SpoofSignals(tracking_consistent=True, tracking_consistency_ratio=1.0),
                status=VideoVerificationStatus.VERIFIED,
            )
        if challenge_token:
            try:
                self._chal.consume(challenge_token)
            except ChallengeError as exc:
                return VerifyVideoResponse(
                    request_id=request_id,
                    verified=False,
                    threshold=0.40,
                    status=VideoVerificationStatus.LIVENESS_FAILED,
                    errors=[
                        ErrorDetail(
                            code=exc.code,
                            field="challenge_token",
                            message_en=exc.message_en,
                            message_fa=exc.message_fa,
                        )
                    ],
                )
        return VerifyVideoResponse(
            request_id=request_id,
            verified=True,
            match_score=0.69,
            threshold=0.40,
            liveness_score=0.88,
            liveness_passed=True,
            challenge_verified=True if challenge_token else None,
            spoof_signals=SpoofSignals(passive_liveness_score=0.88, tracking_consistency_ratio=1.0),
            status=VideoVerificationStatus.VERIFIED,
        )

    def verify_complete(
        self,
        card_bytes: bytes,
        face_bytes: bytes,
        video_bytes: bytes | None,
        request_id: str,
        ocr_data: OcrDataInput,
        challenge_token: str | None = None,
    ) -> CompleteVerificationResponse:
        ocr = build_validated_extract_response(
            request_id=request_id,
            card_type=ocr_data.card_type or CardType.NEW_SMART,
            orientation_deg=0,
            portrait_detected=True,
            raw_national_id=ocr_data.national_id,
            raw_first_name=ocr_data.first_name,
            raw_last_name=ocr_data.last_name,
            raw_father_name=ocr_data.father_name,
            raw_birth_date=ocr_data.birth_date,
            strip_non_persian_names=False,
            emit_unknown_card_error=False,
        )
        face = self.verify_face(face_bytes, request_id, card_bytes=card_bytes)
        vid = (
            self.verify_video(
                video_bytes, request_id, card_bytes=card_bytes, challenge_token=challenge_token
            )
            if video_bytes is not None
            else None
        )
        overall, verified, manual_review = _compute_overall_decision(
            ocr,
            face,
            vid,
            liveness_enabled=self._settings.liveness_enabled,
        )
        return CompleteVerificationResponse(
            request_id=request_id,
            overall_status=overall,
            verified=verified,
            manual_review_required=manual_review,
            ocr=ocr,
            face_verification=face,
            video_verification=vid,
            errors=[*ocr.errors, *face.errors, *(vid.errors if vid is not None else [])],
        )


def _make_stub_client(test_settings: Settings) -> TestClient:
    chal = ChallengeTokenManager(test_settings.challenge_signing_key)
    stub = _StubService(chal, test_settings)
    app = create_app(settings=test_settings, service_override=stub)
    return TestClient(app)


def test_auth_and_security_headers(test_settings: Settings) -> None:
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))
    with _make_stub_client(test_settings) as client:
        # Health endpoints remain accessible and do not report Redis status
        live_res = client.get("/health/live")
        assert live_res.status_code == 200
        ready_res = client.get("/health/ready")
        assert ready_res.status_code == 200
        assert ready_res.json() == {"status": "ready"}

        # Protected endpoints fail closed without API key / JWT
        unauth = client.post(
            "/api/v1/national-id/extract",
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert unauth.status_code == 401
        unauth_json = unauth.json()
        assert unauth_json["code"] == "UNAUTHORIZED"
        assert "message" not in unauth_json
        assert isinstance(unauth_json["message_en"], str) and unauth_json["message_en"].strip()
        assert isinstance(unauth_json["message_fa"], str) and unauth_json["message_fa"].strip()
        assert unauth.headers["X-Content-Type-Options"] == "nosniff"
        assert unauth.headers["Cache-Control"] == "no-store"


def test_stateless_extract_face_video_and_complete_verify_flow(test_settings: Settings) -> None:
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))
    frames = [np.full((200, 200, 3), i * 10 % 255, dtype=np.uint8) for i in range(24)]
    vid_bytes = write_mp4_bytes(frames, fps=12.0)
    headers = {"X-API-Key": "test-api-key"}

    with _make_stub_client(test_settings) as client:
        # 1. Extract OCR fields directly (no server session_id)
        r_ext = client.post(
            "/api/v1/national-id/extract",
            headers=headers,
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert r_ext.status_code == 200
        ext_data = r_ext.json()
        assert ext_data["national_id_valid"] is True
        assert "session_id" not in ext_data

        # 2. Verify face requires national_card_image directly in the request
        r_face_missing_card = client.post(
            "/api/v1/national-id/verify-face",
            headers=headers,
            files={"face_image": ("selfie.jpg", img_bytes, "image/jpeg")},
        )
        assert r_face_missing_card.status_code == 422

        r_face = client.post(
            "/api/v1/national-id/verify-face",
            headers=headers,
            files={
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
            },
        )
        assert r_face.status_code == 200
        assert r_face.json()["status"] == "VERIFIED"

        # 3. Issue liveness challenge and verify video synchronously with card upload
        r_chal = client.post("/api/v1/national-id/liveness/challenge?num_actions=2", headers=headers)
        assert r_chal.status_code == 200
        chal_json = r_chal.json()
        chal_token = chal_json["challenge_token"]
        assert all(c in [a.value for a in ChallengeAction] for c in chal_json["challenges"])
        assert "instructions" not in chal_json
        assert len(chal_json["challenges_fa"]) == len(chal_json["challenges"])
        assert len(chal_json["instructions_fa"]) == len(chal_json["instructions_en"])
        assert all(isinstance(item, str) and item.strip() for item in chal_json["instructions_en"])
        assert all(isinstance(item, str) and item.strip() for item in chal_json["challenges_fa"])
        assert all(isinstance(item, str) and item.strip() for item in chal_json["instructions_fa"])

        r_vid = client.post(
            "/api/v1/national-id/verify-video",
            headers=headers,
            files={
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
            },
            data={"challenge_token": chal_token},
        )
        assert r_vid.status_code == 200
        assert r_vid.json()["status"] == "VERIFIED"

        # Challenge replay must be rejected in memory
        r_vid_replay = client.post(
            "/api/v1/national-id/verify-video",
            headers=headers,
            files={
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
            },
            data={"challenge_token": chal_token},
        )
        assert r_vid_replay.status_code == 200
        replay_json = r_vid_replay.json()
        assert replay_json["status"] == "LIVENESS_FAILED"
        assert replay_json["errors"][0]["code"] == "CHALLENGE_REPLAYED"
        assert "message" not in replay_json["errors"][0]
        assert replay_json["errors"][0]["message_en"].strip()
        assert replay_json["errors"][0]["message_fa"].strip()

        # 4. Complete verification accepts OCR fields directly from request
        r_verify = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
            },
            data={
                "national_id": "۰۴۹۹۳۷۰۸۹۹",
                "first_name": "علی",
                "last_name": "ترکی",
                "father_name": "جواد",
                "birth_date": "۱۳۷۸/۰۷/۲۱",
                "card_type": "",
            },
        )
        assert r_verify.status_code == 200
        verify_json = r_verify.json()
        assert verify_json["overall_status"] == "VERIFIED"
        assert verify_json["verified"] is True
        assert verify_json["ocr"]["national_id"] == "0499370899"
        assert verify_json["ocr"]["birth_date"] == "1378/07/21"
        assert verify_json["ocr"]["national_id_valid"] is True

        # Invalid National ID checksum in request rejects overall verification
        r_verify_bad_id = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
            },
            data={
                "national_id": "0499370898",
                "first_name": "علی",
                "last_name": "ترکی",
                "father_name": "جواد",
                "birth_date": "1378/07/21",
                "card_type": "new_smart",
            },
        )
        assert r_verify_bad_id.status_code == 200
        bad_id_json = r_verify_bad_id.json()
        assert bad_id_json["overall_status"] == "REJECTED"
        assert bad_id_json["verified"] is False
        assert bad_id_json["ocr"]["national_id_valid"] is False
        assert bad_id_json["errors"]
        assert "message" not in bad_id_json["errors"][0]
        assert bad_id_json["errors"][0]["message_en"].strip()
        assert bad_id_json["errors"][0]["message_fa"].strip()

        # Omitting required OCR fields returns 422
        r_verify_missing = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
            },
            data={"national_id": "0499370899"},
        )
        assert r_verify_missing.status_code == 422

        # Omitting face_video when liveness is enabled returns 422
        r_verify_missing_video = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
            },
            data={
                "national_id": "0499370899",
                "first_name": "علی",
                "last_name": "ترکی",
                "father_name": "جواد",
                "birth_date": "1378/07/21",
            },
        )
        assert r_verify_missing_video.status_code == 422

        # Jobs route is removed
        assert client.get("/api/v1/national-id/jobs/any-id", headers=headers).status_code == 404


def test_liveness_disabled_config_endpoints(test_settings: Settings) -> None:
    disabled_cfg = test_settings.model_copy(update={"liveness_enabled": False})
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))
    frames = [np.full((200, 200, 3), i * 10 % 255, dtype=np.uint8) for i in range(24)]
    vid_bytes = write_mp4_bytes(frames, fps=12.0)
    headers = {"X-API-Key": "test-api-key"}

    with _make_stub_client(disabled_cfg) as client:
        r_chal = client.post("/api/v1/national-id/liveness/challenge", headers=headers)
        assert r_chal.status_code == 400
        chal_err = r_chal.json()
        assert chal_err["code"] == "LIVENESS_DISABLED"
        assert chal_err["message_en"].strip() and chal_err["message_fa"].strip()

        r_vid = client.post(
            "/api/v1/national-id/verify-video",
            headers=headers,
            files={
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
            },
        )
        assert r_vid.status_code == 200
        vid_json = r_vid.json()
        assert vid_json["verified"] is True
        assert vid_json["status"] == "VERIFIED"
        assert vid_json["liveness_enabled"] is False
        assert vid_json["liveness_passed"] is False
        assert vid_json["liveness_score"] == 0.0

        # /verify succeeds without face_video when liveness is disabled
        r_verify_no_video = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
            },
            data={
                "national_id": "0499370899",
                "first_name": "علی",
                "last_name": "ترکی",
                "father_name": "جواد",
                "birth_date": "1378/07/21",
            },
        )
        assert r_verify_no_video.status_code == 200
        no_vid_json = r_verify_no_video.json()
        assert no_vid_json["overall_status"] == "VERIFIED"
        assert no_vid_json["verified"] is True
        assert no_vid_json["video_verification"] is None

        # /verify also works when face_video is provided with liveness disabled
        r_verify_with_video = client.post(
            "/api/v1/national-id/verify",
            headers=headers,
            files={
                "national_card_image": ("card.jpg", img_bytes, "image/jpeg"),
                "face_image": ("selfie.jpg", img_bytes, "image/jpeg"),
                "face_video": ("vid.mp4", vid_bytes, "video/mp4"),
            },
            data={
                "national_id": "0499370899",
                "first_name": "علی",
                "last_name": "ترکی",
                "father_name": "جواد",
                "birth_date": "1378/07/21",
            },
        )
        assert r_verify_with_video.status_code == 200
        with_vid_json = r_verify_with_video.json()
        assert with_vid_json["overall_status"] == "VERIFIED"
        assert with_vid_json["verified"] is True
        assert with_vid_json["video_verification"]["liveness_enabled"] is False
        assert with_vid_json["video_verification"]["verified"] is True


def test_rate_limit_blocks_excess_requests(test_settings: Settings) -> None:
    tight = test_settings.model_copy(update={"rate_limit_requests": 2, "rate_limit_window_seconds": 60})
    headers = {"X-API-Key": "test-api-key"}
    with _make_stub_client(tight) as client:
        assert client.post("/api/v1/national-id/liveness/challenge", headers=headers).status_code == 200
        assert client.post("/api/v1/national-id/liveness/challenge", headers=headers).status_code == 200
        limited = client.post("/api/v1/national-id/liveness/challenge", headers=headers)
        assert limited.status_code == 429
        limited_json = limited.json()
        assert limited_json["code"] == "RATE_LIMIT_EXCEEDED"
        assert "message" not in limited_json
        assert limited_json["message_en"].strip()
        assert limited_json["message_fa"].strip()


def test_debug_mode_autofills_swagger_headers_and_supports_bearer_auth(test_settings: Settings) -> None:
    debug_cfg = test_settings.model_copy(
        update={
            "app_env": "development",
            "debug": True,
            "jwt_secret_key": "",
        }
    )
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))

    with _make_stub_client(debug_cfg) as client:
        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        assert '"tryItOutEnabled": true' in docs_res.text

        schema = client.get("/openapi.json").json()
        params = {
            p["name"]: p
            for p in schema["paths"]["/api/v1/national-id/extract"]["post"]["parameters"]
        }
        assert params["x-api-key"]["schema"]["default"] == "test-api-key"
        assert params["authorization"]["schema"]["default"].startswith("Bearer ")
        assert params["x-request-id"]["schema"]["default"].startswith("debug-")

        # Pre-filled headers work together
        res_all = client.post(
            "/api/v1/national-id/extract",
            headers={
                "X-API-Key": params["x-api-key"]["schema"]["default"],
                "Authorization": params["authorization"]["schema"]["default"],
                "X-Request-ID": params["x-request-id"]["schema"]["default"],
            },
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert res_all.status_code == 200
        assert res_all.json()["request_id"] == params["x-request-id"]["schema"]["default"]

        # Pre-filled Bearer token also works on its own when x-api-key is omitted
        res_bearer_only = client.post(
            "/api/v1/national-id/extract",
            headers={
                "Authorization": params["authorization"]["schema"]["default"],
                "X-Request-ID": params["x-request-id"]["schema"]["default"],
            },
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert res_bearer_only.status_code == 200

        # Clearing both auth headers still enforces authentication
        res_unauth = client.post(
            "/api/v1/national-id/extract",
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert res_unauth.status_code == 401


def test_non_debug_and_production_do_not_autofill_swagger_headers(test_settings: Settings) -> None:
    non_debug_cfg = test_settings.model_copy(update={"app_env": "development", "debug": False})
    with _make_stub_client(non_debug_cfg) as client:
        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        assert "tryItOutEnabled" not in docs_res.text

        schema = client.get("/openapi.json").json()
        params = {
            p["name"]: p
            for p in schema["paths"]["/api/v1/national-id/extract"]["post"]["parameters"]
        }
        for name in ("x-api-key", "authorization", "x-request-id"):
            assert "default" not in params[name]["schema"]
            assert "example" not in params[name]

    prod_cfg = test_settings.model_copy(update={"app_env": "production", "debug": True})
    assert prod_cfg.is_debug_mode is False
    with _make_stub_client(prod_cfg) as client:
        assert client.get("/docs").status_code == 404
        schema = client.get("/openapi.json").json()
        params = {
            p["name"]: p
            for p in schema["paths"]["/api/v1/national-id/extract"]["post"]["parameters"]
        }
        for name in ("x-api-key", "authorization", "x-request-id"):
            assert "default" not in params[name]["schema"]


def test_runner_build_launch_spec_debug_and_no_debug() -> None:
    import pytest
    from scripts.run_api import build_launch_spec

    default_cmd, _ = build_launch_spec(debug=False, base_env={})
    assert "9090" in default_cmd

    debug_cmd, debug_env = build_launch_spec(debug=True, port=8010, base_env={})
    assert debug_env["DEBUG"] == "true"
    assert debug_env["APP_ENV"] == "development"
    assert debug_env["LOG_LEVEL"] == "DEBUG"
    assert "--reload" in debug_cmd
    assert "8010" in debug_cmd

    prod_cmd, prod_env = build_launch_spec(debug=False, port=8010, base_env={})
    assert prod_env["DEBUG"] == "false"
    assert "--reload" not in prod_cmd

    with pytest.raises(ValueError):
        build_launch_spec(debug=True, app_env="production", base_env={})


def test_http_errors_return_bilingual_fields(test_settings: Settings) -> None:
    tiny_limit_cfg = test_settings.model_copy(update={"max_image_bytes": 1024})
    with _make_stub_client(tiny_limit_cfg) as client:
        bad_key = client.post(
            "/api/v1/national-id/liveness/challenge",
            headers={"X-API-Key": "invalid-key"},
        )
        assert bad_key.status_code == 401
        bad_key_json = bad_key.json()
        assert bad_key_json["code"] == "UNAUTHORIZED"
        assert "message" not in bad_key_json
        assert bad_key_json["message_en"].strip() and bad_key_json["message_fa"].strip()

        bad_bearer = client.post(
            "/api/v1/national-id/liveness/challenge",
            headers={"Authorization": "Bearer not-a-jwt"},
        )
        assert bad_bearer.status_code == 401
        bad_bearer_json = bad_bearer.json()
        assert bad_bearer_json["code"] == "UNAUTHORIZED"
        assert "message" not in bad_bearer_json
        assert bad_bearer_json["message_en"].strip() and bad_bearer_json["message_fa"].strip()

        empty_upload = client.post(
            "/api/v1/national-id/extract",
            headers={"X-API-Key": "test-api-key"},
            files={"national_card_image": ("empty.jpg", b"", "image/jpeg")},
        )
        assert empty_upload.status_code == 400
        empty_json = empty_upload.json()
        assert empty_json["code"] == "EMPTY_FILE"
        assert "message" not in empty_json
        assert empty_json["message_en"].strip() and empty_json["message_fa"].strip()

        oversized_upload = client.post(
            "/api/v1/national-id/extract",
            headers={"X-API-Key": "test-api-key"},
            files={"national_card_image": ("big.jpg", b"x" * 2048, "image/jpeg")},
        )
        assert oversized_upload.status_code == 413
        big_json = oversized_upload.json()
        assert big_json["code"] == "FILE_TOO_LARGE"
        assert "message" not in big_json
        assert big_json["message_en"].strip() and big_json["message_fa"].strip()
