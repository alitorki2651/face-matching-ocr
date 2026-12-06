"""Integration tests for FastAPI REST endpoints, auth, rate-limits, sessions, and async jobs."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient
from tests.conftest import encode_jpeg, write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.security import ChallengeTokenManager, SecretCrypto
from id_verification.core.session_store import EphemeralStore
from id_verification.main import create_app
from id_verification.schemas.common import (
    CardType,
    ChallengeAction,
    ExtractionStatus,
    FaceVerificationStatus,
    OverallVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse, FieldConfidences, OriginalFieldValues
from id_verification.schemas.verification import CompleteVerificationResponse
from id_verification.schemas.video import ChallengeResponse, SpoofSignals, VerifyVideoResponse


class _StubService:
    def __init__(self, store: EphemeralStore, challenge_mgr: ChallengeTokenManager) -> None:
        self._store = store
        self._chal = challenge_mgr

    def extract_national_id(self, card_bytes: bytes, request_id: str, create_session: bool = False) -> ExtractResponse:
        session_id = "stub-sess-123" if create_session else None
        if session_id:
            self._store.save_verification_session(session_id, {"portrait_embedding": [0.1] * 512})
        return ExtractResponse(
            request_id=request_id,
            session_id=session_id,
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

    def verify_face(self, face_bytes: bytes, request_id: str, card_bytes: bytes | None = None, session_id: str | None = None) -> VerifyFaceResponse:
        if session_id:
            self._store.get_verification_session(session_id)
        return VerifyFaceResponse(
            request_id=request_id,
            verified=True,
            match_score=0.72,
            threshold=0.40,
            review_threshold=0.32,
            status=FaceVerificationStatus.VERIFIED,
        )

    def issue_liveness_challenge(self, num_actions: int = 2) -> ChallengeResponse:
        issued = self._chal.issue(num_actions=num_actions)
        return ChallengeResponse(
            challenge_token=issued.challenge_token,
            challenges=issued.challenges,
            challenges_fa=issued.challenges_fa,
            expires_at=issued.expires_at,
            instructions=issued.instructions,
            instructions_fa=issued.instructions_fa,
        )

    def verify_video(self, video_bytes: bytes, request_id: str, card_bytes: bytes | None = None, session_id: str | None = None, challenge_token: str | None = None) -> VerifyVideoResponse:
        if session_id:
            self._store.get_verification_session(session_id)
        if challenge_token:
            nonce, _ = self._chal.verify(challenge_token)
            self._store.mark_challenge_used(nonce, 120)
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

    def verify_complete(self, card_bytes: bytes, face_bytes: bytes, video_bytes: bytes, request_id: str, challenge_token: str | None = None) -> CompleteVerificationResponse:
        ocr = self.extract_national_id(card_bytes, request_id)
        face = self.verify_face(face_bytes, request_id, card_bytes=card_bytes)
        vid = self.verify_video(video_bytes, request_id, card_bytes=card_bytes, challenge_token=challenge_token)
        return CompleteVerificationResponse(
            request_id=request_id,
            overall_status=OverallVerificationStatus.VERIFIED,
            verified=True,
            ocr=ocr,
            face_verification=face,
            video_verification=vid,
        )

    def save_job_pending(self, job_id: str) -> None:
        self._store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "PENDING",
                "created_at": "2026-11-28T00:00:00Z",
                "updated_at": "2026-11-28T00:00:00Z",
                "result": None,
                "errors": [],
            },
        )

    def save_job_completed(self, job_id: str, result_model, created_at: str | None = None) -> None:
        self._store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "COMPLETED",
                "created_at": created_at or "2026-11-28T00:00:00Z",
                "updated_at": "2026-11-28T00:00:01Z",
                "result": result_model.model_dump(mode="json"),
                "errors": [],
            },
        )

    def save_job_failed(self, job_id: str, error, created_at: str | None = None) -> None:
        self._store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "created_at": created_at or "2026-11-28T00:00:00Z",
                "updated_at": "2026-11-28T00:00:01Z",
                "result": None,
                "errors": [error.model_dump(mode="json")],
            },
        )


def _make_stub_client(test_settings: Settings) -> TestClient:
    crypto = SecretCrypto(test_settings.encryption_key)
    store = EphemeralStore(crypto=crypto)
    chal = ChallengeTokenManager(test_settings.challenge_signing_key)
    stub = _StubService(store, chal)
    app = create_app(settings=test_settings, service_override=stub, store_override=store)
    return TestClient(app)


def test_auth_and_security_headers(test_settings: Settings) -> None:
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))
    with _make_stub_client(test_settings) as client:
        # Health endpoints remain accessible
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        # Protected endpoints fail closed without API key / JWT
        unauth = client.post(
            "/api/v1/national-id/extract",
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
        )
        assert unauth.status_code == 401
        assert unauth.headers["X-Content-Type-Options"] == "nosniff"
        assert unauth.headers["Cache-Control"] == "no-store"


def test_extract_session_face_challenge_and_async_video_flow(test_settings: Settings) -> None:
    img_bytes = encode_jpeg(np.full((128, 128, 3), 200, dtype=np.uint8))
    frames = [np.full((200, 200, 3), i * 10 % 255, dtype=np.uint8) for i in range(24)]
    vid_bytes = write_mp4_bytes(frames, fps=12.0)
    headers = {"X-API-Key": "test-api-key"}

    with _make_stub_client(test_settings) as client:
        # 1. Extract with session creation
        r_ext = client.post(
            "/api/v1/national-id/extract",
            headers=headers,
            files={"national_card_image": ("card.jpg", img_bytes, "image/jpeg")},
            data={"create_session": "true"},
        )
        assert r_ext.status_code == 200
        ext_data = r_ext.json()
        assert ext_data["national_id_valid"] is True
        sess_id = ext_data["session_id"]
        assert sess_id

        # 2. Verify face using session_id (no re-upload of card)
        r_face = client.post(
            "/api/v1/national-id/verify-face",
            headers=headers,
            files={"face_image": ("selfie.jpg", img_bytes, "image/jpeg")},
            data={"session_id": sess_id},
        )
        assert r_face.status_code == 200
        assert r_face.json()["status"] == "VERIFIED"

        # 3. Issue liveness challenge and verify video synchronously
        r_chal = client.post("/api/v1/national-id/liveness/challenge?num_actions=2", headers=headers)
        assert r_chal.status_code == 200
        chal_json = r_chal.json()
        chal_token = chal_json["challenge_token"]
        assert all(c in [a.value for a in ChallengeAction] for c in chal_json["challenges"])
        assert len(chal_json["challenges_fa"]) == len(chal_json["challenges"])
        assert len(chal_json["instructions_fa"]) == len(chal_json["instructions"])
        assert all(isinstance(item, str) and item.strip() for item in chal_json["challenges_fa"])
        assert all(isinstance(item, str) and item.strip() for item in chal_json["instructions_fa"])

        r_vid = client.post(
            "/api/v1/national-id/verify-video",
            headers=headers,
            files={"face_video": ("vid.mp4", vid_bytes, "video/mp4")},
            data={"session_id": sess_id, "challenge_token": chal_token},
        )
        assert r_vid.status_code == 200
        assert r_vid.json()["status"] == "VERIFIED"

        # 4. Async video job submission + polling
        r_async = client.post(
            "/api/v1/national-id/verify-video?async_mode=true",
            headers=headers,
            files={"face_video": ("vid.mp4", vid_bytes, "video/mp4")},
            data={"session_id": sess_id},
        )
        assert r_async.status_code == 202
        job_id = r_async.json()["job_id"]

        for _ in range(20):
            r_poll = client.get(f"/api/v1/national-id/jobs/{job_id}", headers=headers)
            assert r_poll.status_code == 200
            if r_poll.json()["status"] == "COMPLETED":
                assert r_poll.json()["result"]["status"] == "VERIFIED"
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Async job did not complete in time")


def test_rate_limit_blocks_excess_requests(test_settings: Settings) -> None:
    tight = test_settings.model_copy(update={"rate_limit_requests": 2, "rate_limit_window_seconds": 60})
    headers = {"X-API-Key": "test-api-key"}
    with _make_stub_client(tight) as client:
        assert client.post("/api/v1/national-id/liveness/challenge", headers=headers).status_code == 200
        assert client.post("/api/v1/national-id/liveness/challenge", headers=headers).status_code == 200
        limited = client.post("/api/v1/national-id/liveness/challenge", headers=headers)
        assert limited.status_code == 429
        assert limited.json()["code"] == "RATE_LIMIT_EXCEEDED"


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
