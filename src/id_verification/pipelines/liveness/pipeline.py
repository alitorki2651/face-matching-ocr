"""End-to-end video face verification and multi-layer liveness detection pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from id_verification.config import Settings
from id_verification.core.exceptions import ChallengeError
from id_verification.core.messages import build_error_detail, get_challenge_failure_fa
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.storage import ValidatedVideoMetadata
from id_verification.pipelines.face.detector import (
    DetectedFace,
    YuNetFaceDetector,
    align_face_112,
)
from id_verification.pipelines.face.embedder import AuraFaceEmbedder, cosine_similarity
from id_verification.pipelines.face.verifier import CardPortraitEmbedding
from id_verification.pipelines.liveness.active import MediaPipeActiveLivenessVerifier
from id_verification.pipelines.liveness.passive import PassiveAntiSpoofEnsemble
from id_verification.pipelines.liveness.temporal import analyze_temporal_forensics
from id_verification.pipelines.liveness.tracker import (
    evaluate_embedding_consistency,
    track_primary_face_across_frames,
)
from id_verification.schemas.common import ErrorDetail, VideoVerificationStatus
from id_verification.schemas.video import SpoofSignals, VerifyVideoResponse, VideoQualityMetrics


def sample_video_frames(video_path: Path, target_frames: int) -> list[np.ndarray]:
    """Decode uniformly distributed frames from a validated video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        count = min(target_frames, total)
        indices = set(np.linspace(0, total - 1, num=count, dtype=int).tolist())
        frames: list[np.ndarray] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in indices:
                frames.append(frame)
            idx += 1
        return frames
    finally:
        cap.release()


class VideoVerificationPipeline:
    """Verify video face identity against card portrait with passive, temporal, and active liveness."""

    def __init__(
        self,
        settings: Settings,
        face_detector: YuNetFaceDetector,
        face_embedder: AuraFaceEmbedder,
        passive_antispoof: PassiveAntiSpoofEnsemble | None,
        active_verifier: MediaPipeActiveLivenessVerifier | None,
        challenge_manager: ChallengeTokenManager,
    ) -> None:
        if settings.liveness_enabled and passive_antispoof is None:
            raise ValueError("passive_antispoof is required when liveness_enabled is True.")
        self._settings = settings
        self._detector = face_detector
        self._embedder = face_embedder
        self._passive = passive_antispoof
        self._active = active_verifier
        self._challenge_mgr = challenge_manager

    def _failure_response(
        self,
        *,
        request_id: str,
        threshold: float,
        status: VideoVerificationStatus,
        errors: list[ErrorDetail],
        match_score: float = 0.0,
        liveness_score: float = 0.0,
        challenge_verified: bool | None = None,
        spoof_signals: SpoofSignals | None = None,
        video_quality: VideoQualityMetrics | None = None,
    ) -> VerifyVideoResponse:
        return VerifyVideoResponse(
            request_id=request_id,
            verified=False,
            match_score=round(match_score, 4),
            threshold=threshold,
            liveness_enabled=self._settings.liveness_enabled,
            liveness_score=round(liveness_score, 4),
            liveness_passed=False,
            challenge_verified=challenge_verified,
            spoof_signals=spoof_signals or SpoofSignals(),
            video_quality=video_quality or VideoQualityMetrics(),
            status=status,
            errors=errors,
        )

    def _evaluate_liveness(
        self,
        *,
        frames: list[np.ndarray],
        tracked_faces: list[DetectedFace | None],
        eval_pairs: list[tuple[np.ndarray, DetectedFace]],
        emb_consistent: bool,
        mean_intra_sim: float,
        tracking_ok: bool,
        track_consistency_ratio: float,
        challenge_actions: list | None,
    ) -> tuple[bool, float, bool | None, SpoofSignals, list[ErrorDetail]]:
        if self._passive is None:
            raise RuntimeError("Passive anti-spoof ensemble must be initialized when liveness is enabled.")

        # Temporal forensics (catches static photo videos, 2D planar panning, screen moire)
        temporal = analyze_temporal_forensics(
            frames_bgr=frames,
            frame_faces=tracked_faces,
            min_temporal_motion=self._settings.liveness_min_temporal_motion,
        )
        passive_scores = [self._passive.predict_frame_liveness(frame, face) for frame, face in eval_pairs]
        passive_score = float(np.mean(passive_scores)) if passive_scores else 0.0
        passive_spoof_detected = passive_score < self._settings.liveness_passive_threshold

        # Active challenge verification if requested
        challenge_verified: bool | None = None
        challenge_failures: list[str] = []
        if challenge_actions is not None:
            if self._active is None:
                challenge_verified = False
                challenge_failures = ["ACTIVE_LIVENESS_MODEL_UNAVAILABLE"]
            else:
                challenge_verified, challenge_failures = self._active.verify_challenges(
                    frames, challenge_actions
                )

        spoof_signals = SpoofSignals(
            static_frame_detected=temporal.static_frame_detected,
            passive_spoof_detected=passive_spoof_detected,
            screen_replay_suspected=temporal.screen_replay_suspected,
            planar_2d_motion_suspected=temporal.planar_2d_motion_suspected,
            tracking_consistent=tracking_ok,
            multiple_faces_detected=False,
            temporal_motion_score=temporal.temporal_motion_score,
            passive_liveness_score=round(passive_score, 4),
            tracking_consistency_ratio=track_consistency_ratio,
        )

        # Combine liveness checks strictly (must pass temporal, passive, tracking, AND active if present)
        liveness_failed_reasons: list[ErrorDetail] = []
        for triggered, template_key in (
            (temporal.static_frame_detected, "STATIC_IMAGE_DETECTED"),
            (temporal.planar_2d_motion_suspected, "PLANAR_SPOOF_SUSPECTED"),
            (temporal.screen_replay_suspected, "SCREEN_REPLAY_SUSPECTED"),
            (passive_spoof_detected, "PASSIVE_LIVENESS_FAILED"),
        ):
            if triggered:
                liveness_failed_reasons.append(build_error_detail(template_key, field="face_video"))
        if not emb_consistent:
            liveness_failed_reasons.append(
                build_error_detail(
                    "FACE_TRACKING_INCONSISTENT",
                    field="face_video",
                    consistency=mean_intra_sim,
                )
            )
        if challenge_verified is False:
            failures_fa = [get_challenge_failure_fa(code) for code in challenge_failures]
            liveness_failed_reasons.append(
                build_error_detail(
                    "ACTIVE_CHALLENGE_FAILED",
                    field="face_video",
                    failures_en=", ".join(challenge_failures),
                    failures_fa="، ".join(failures_fa),
                )
            )

        liveness_passed = len(liveness_failed_reasons) == 0
        # Penalize reported liveness_score when temporal/active checks fail while keeping passive_liveness_score separate
        liveness_score = passive_score if liveness_passed else min(passive_score, 0.35)
        return liveness_passed, liveness_score, challenge_verified, spoof_signals, liveness_failed_reasons

    def verify_video(
        self,
        video_path: Path,
        metadata: ValidatedVideoMetadata,
        portrait: CardPortraitEmbedding | None,
        request_id: str,
        challenge_token: str | None = None,
    ) -> VerifyVideoResponse:
        threshold = self._settings.face_verify_threshold
        review_threshold = self._settings.face_review_threshold
        liveness_enabled = self._settings.liveness_enabled

        # Validate active challenge token upfront if liveness is enabled and required/supplied
        challenge_actions = None
        if liveness_enabled:
            if self._settings.liveness_require_active_challenge and not challenge_token:
                return self._failure_response(
                    request_id=request_id,
                    threshold=threshold,
                    status=VideoVerificationStatus.LIVENESS_FAILED,
                    errors=[build_error_detail("CHALLENGE_TOKEN_REQUIRED", field="challenge_token")],
                )
            if challenge_token:
                try:
                    challenge_actions = self._challenge_mgr.consume(challenge_token)
                except ChallengeError as exc:
                    return self._failure_response(
                        request_id=request_id,
                        threshold=threshold,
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

        if portrait is None:
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                status=VideoVerificationStatus.FACE_NOT_DETECTED,
                errors=[
                    build_error_detail("CARD_PORTRAIT_NOT_DETECTED", field="national_card_image")
                ],
            )

        frames = sample_video_frames(video_path, self._settings.video_sample_frames)
        if len(frames) < 4:
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                status=VideoVerificationStatus.VIDEO_QUALITY_INSUFFICIENT,
                errors=[build_error_detail("VIDEO_TOO_FEW_FRAMES", field="face_video")],
            )

        # Detect faces across sampled frames
        per_frame_dets = [self._detector.detect(f, score_threshold=0.60) for f in frames]
        tracked_faces, track_summary = track_primary_face_across_frames(per_frame_dets)

        valid_pairs: list[tuple[np.ndarray, DetectedFace]] = [
            (f, face) for f, face in zip(frames, tracked_faces, strict=True) if face is not None
        ]
        blur_scores: list[float] = []
        brightness_scores: list[float] = []
        face_widths: list[int] = []
        for frame, face in valid_pairs:
            fh, fw = frame.shape[:2]
            crop = frame[
                max(0, face.y) : min(fh, face.y + face.height),
                max(0, face.x) : min(fw, face.x + face.width),
            ]
            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                blur_scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                brightness_scores.append(float(np.mean(gray)))
                face_widths.append(face.width)

        mean_blur = float(np.mean(blur_scores)) if blur_scores else 0.0
        mean_bright = float(np.mean(brightness_scores)) if brightness_scores else 0.0
        mean_face_w = float(np.mean(face_widths)) if face_widths else 0.0

        video_quality = VideoQualityMetrics(
            duration_seconds=round(metadata.duration_seconds, 2),
            fps=round(metadata.fps, 2),
            width=metadata.width,
            height=metadata.height,
            sampled_frames=len(frames),
            valid_face_frames=len(valid_pairs),
            mean_blur_laplacian_var=round(mean_blur, 2),
        )

        # Reject multi-face videos immediately
        if track_summary.multiple_faces_detected:
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                spoof_signals=SpoofSignals(
                    multiple_faces_detected=True,
                    tracking_consistent=False,
                    tracking_consistency_ratio=track_summary.consistency_ratio,
                ),
                video_quality=video_quality,
                status=VideoVerificationStatus.MULTIPLE_FACES_DETECTED,
                errors=[build_error_detail("VIDEO_MULTIPLE_FACES_DETECTED", field="face_video")],
            )

        min_valid_frames = max(3, int(0.35 * len(frames)))
        if len(valid_pairs) < min_valid_frames:
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                video_quality=video_quality,
                status=VideoVerificationStatus.FACE_NOT_DETECTED,
                errors=[build_error_detail("VIDEO_FACE_NOT_DETECTED", field="face_video")],
            )

        # Video quality gate
        min_video_blur = max(18.0, self._settings.face_min_laplacian_var * 0.6)
        if (
            mean_face_w < self._settings.face_min_size_px
            or mean_blur < min_video_blur
            or mean_bright < 30.0
            or mean_bright > 240.0
        ):
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                video_quality=video_quality,
                status=VideoVerificationStatus.VIDEO_QUALITY_INSUFFICIENT,
                errors=[build_error_detail("VIDEO_QUALITY_INSUFFICIENT", field="face_video")],
            )

        # Sample up to 8 sharpest frames for face embeddings
        scored_pairs = sorted(
            zip(valid_pairs, blur_scores, strict=False),
            key=lambda item: item[1],
            reverse=True,
        )[:8]
        eval_pairs = [item[0] for item in scored_pairs]

        frame_embeddings = [
            self._embedder.embed_aligned(align_face_112(frame, face.landmarks_5pt))
            for frame, face in eval_pairs
        ]

        emb_consistent, mean_intra_sim = evaluate_embedding_consistency(frame_embeddings)
        centroid = np.mean(np.vstack(frame_embeddings), axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm

        match_score = cosine_similarity(portrait.embedding, centroid)
        tracking_ok = (
            track_summary.consistency_ratio >= self._settings.video_min_track_consistency
            and emb_consistent
        )

        if liveness_enabled:
            (
                liveness_passed,
                liveness_score,
                challenge_verified,
                spoof_signals,
                liveness_failed_reasons,
            ) = self._evaluate_liveness(
                frames=frames,
                tracked_faces=tracked_faces,
                eval_pairs=eval_pairs,
                emb_consistent=emb_consistent,
                mean_intra_sim=mean_intra_sim,
                tracking_ok=tracking_ok,
                track_consistency_ratio=track_summary.consistency_ratio,
                challenge_actions=challenge_actions,
            )
            if not liveness_passed:
                return self._failure_response(
                    request_id=request_id,
                    threshold=threshold,
                    match_score=match_score,
                    liveness_score=liveness_score,
                    challenge_verified=challenge_verified,
                    spoof_signals=spoof_signals,
                    video_quality=video_quality,
                    status=VideoVerificationStatus.LIVENESS_FAILED,
                    errors=liveness_failed_reasons,
                )
        else:
            liveness_passed = False
            liveness_score = 0.0
            challenge_verified = None
            spoof_signals = SpoofSignals(
                tracking_consistent=tracking_ok,
                tracking_consistency_ratio=track_summary.consistency_ratio,
            )

        if not tracking_ok:
            tracking_err = (
                build_error_detail(
                    "FACE_TRACKING_INCONSISTENT",
                    field="face_video",
                    consistency=mean_intra_sim,
                )
                if not liveness_enabled and not emb_consistent
                else build_error_detail("TRACKING_INCONCLUSIVE", field="face_video")
            )
            return self._failure_response(
                request_id=request_id,
                threshold=threshold,
                match_score=match_score,
                liveness_score=liveness_score,
                challenge_verified=challenge_verified,
                spoof_signals=spoof_signals,
                video_quality=video_quality,
                status=VideoVerificationStatus.INCONCLUSIVE,
                errors=[tracking_err],
            )

        if match_score >= threshold:
            status = VideoVerificationStatus.VERIFIED
            verified = True
            errors: list[ErrorDetail] = []
        elif match_score >= review_threshold:
            status = VideoVerificationStatus.INCONCLUSIVE
            verified = False
            errors = [build_error_detail("VIDEO_FACE_MATCH_INCONCLUSIVE", field="face_video")]
        else:
            status = VideoVerificationStatus.NOT_MATCHED
            verified = False
            errors = [build_error_detail("VIDEO_FACE_MISMATCH", field="face_video")]

        return VerifyVideoResponse(
            request_id=request_id,
            verified=verified,
            match_score=round(match_score, 4),
            threshold=threshold,
            liveness_enabled=liveness_enabled,
            liveness_score=round(liveness_score, 4),
            liveness_passed=liveness_passed,
            challenge_verified=challenge_verified,
            spoof_signals=spoof_signals,
            video_quality=video_quality,
            status=status,
            errors=errors,
        )
