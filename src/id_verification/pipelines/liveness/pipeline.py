"""End-to-end video face verification and multi-layer liveness detection pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from id_verification.config import Settings
from id_verification.core.exceptions import ChallengeError
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.session_store import EphemeralStore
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
        passive_antispoof: PassiveAntiSpoofEnsemble,
        active_verifier: MediaPipeActiveLivenessVerifier | None,
        challenge_manager: ChallengeTokenManager,
        ephemeral_store: EphemeralStore,
    ) -> None:
        self._settings = settings
        self._detector = face_detector
        self._embedder = face_embedder
        self._passive = passive_antispoof
        self._active = active_verifier
        self._challenge_mgr = challenge_manager
        self._store = ephemeral_store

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

        # Validate active challenge token upfront if required or supplied
        challenge_actions = None
        if self._settings.liveness_require_active_challenge and not challenge_token:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                status=VideoVerificationStatus.LIVENESS_FAILED,
                errors=[
                    ErrorDetail(
                        code="CHALLENGE_TOKEN_REQUIRED",
                        field="challenge_token",
                        message="Active liveness challenge token is required by server policy.",
                    )
                ],
            )
        if challenge_token:
            try:
                nonce, challenge_actions = self._challenge_mgr.verify(challenge_token)
                self._store.mark_challenge_used(nonce, self._settings.challenge_ttl_seconds)
            except ChallengeError as exc:
                return VerifyVideoResponse(
                    request_id=request_id,
                    verified=False,
                    threshold=threshold,
                    status=VideoVerificationStatus.LIVENESS_FAILED,
                    errors=[ErrorDetail(code=exc.code, field="challenge_token", message=exc.message)],
                )

        if portrait is None:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                status=VideoVerificationStatus.FACE_NOT_DETECTED,
                errors=[
                    ErrorDetail(
                        code="CARD_PORTRAIT_NOT_DETECTED",
                        field="national_card_image",
                        message="Could not detect a usable portrait on the National ID card.",
                    )
                ],
            )

        frames = sample_video_frames(video_path, self._settings.video_sample_frames)
        if len(frames) < 4:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                status=VideoVerificationStatus.VIDEO_QUALITY_INSUFFICIENT,
                errors=[
                    ErrorDetail(
                        code="VIDEO_TOO_FEW_FRAMES",
                        field="face_video",
                        message="Could not decode enough frames from the uploaded video.",
                    )
                ],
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
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                spoof_signals=SpoofSignals(
                    multiple_faces_detected=True,
                    tracking_consistent=False,
                    tracking_consistency_ratio=track_summary.consistency_ratio,
                ),
                video_quality=video_quality,
                status=VideoVerificationStatus.MULTIPLE_FACES_DETECTED,
                errors=[
                    ErrorDetail(
                        code="MULTIPLE_FACES_DETECTED",
                        field="face_video",
                        message="Multiple faces detected in video; ensure only one person is visible.",
                    )
                ],
            )

        min_valid_frames = max(3, int(0.35 * len(frames)))
        if len(valid_pairs) < min_valid_frames:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                video_quality=video_quality,
                status=VideoVerificationStatus.FACE_NOT_DETECTED,
                errors=[
                    ErrorDetail(
                        code="FACE_NOT_DETECTED",
                        field="face_video",
                        message="Face could not be reliably detected across enough video frames.",
                    )
                ],
            )

        # Video quality gate
        min_video_blur = max(18.0, self._settings.face_min_laplacian_var * 0.6)
        if (
            mean_face_w < self._settings.face_min_size_px
            or mean_blur < min_video_blur
            or mean_bright < 30.0
            or mean_bright > 240.0
        ):
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                threshold=threshold,
                video_quality=video_quality,
                status=VideoVerificationStatus.VIDEO_QUALITY_INSUFFICIENT,
                errors=[
                    ErrorDetail(
                        code="VIDEO_QUALITY_INSUFFICIENT",
                        field="face_video",
                        message="Video quality is too blurry, dark, overexposed, or distant for verification.",
                    )
                ],
            )

        # Temporal forensics (catches static photo videos, 2D planar panning, screen moire)
        temporal = analyze_temporal_forensics(
            frames_bgr=frames,
            frame_faces=tracked_faces,
            min_temporal_motion=self._settings.liveness_min_temporal_motion,
        )

        # Sample up to 8 sharpest frames for face embeddings & passive anti-spoof
        scored_pairs = sorted(
            zip(valid_pairs, blur_scores, strict=False),
            key=lambda item: item[1],
            reverse=True,
        )[:8]
        eval_pairs = [item[0] for item in scored_pairs]

        frame_embeddings: list[np.ndarray] = []
        passive_scores: list[float] = []
        for frame, face in eval_pairs:
            aligned = align_face_112(frame, face.landmarks_5pt)
            frame_embeddings.append(self._embedder.embed_aligned(aligned))
            passive_scores.append(self._passive.predict_frame_liveness(frame, face))

        emb_consistent, mean_intra_sim = evaluate_embedding_consistency(frame_embeddings)
        centroid = np.mean(np.vstack(frame_embeddings), axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm

        match_score = cosine_similarity(portrait.embedding, centroid)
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

        tracking_ok = (
            track_summary.consistency_ratio >= self._settings.video_min_track_consistency
            and emb_consistent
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
            tracking_consistency_ratio=track_summary.consistency_ratio,
        )

        # Combine liveness checks strictly (must pass temporal, passive, tracking, AND active if present)
        liveness_failed_reasons: list[ErrorDetail] = []
        if temporal.static_frame_detected:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="STATIC_IMAGE_DETECTED",
                    field="face_video",
                    message="Video appears static with insufficient natural facial movement.",
                )
            )
        if temporal.planar_2d_motion_suspected:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="PLANAR_SPOOF_SUSPECTED",
                    field="face_video",
                    message="Detected flat 2D movement without natural 3D facial perspective changes.",
                )
            )
        if temporal.screen_replay_suspected:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="SCREEN_REPLAY_SUSPECTED",
                    field="face_video",
                    message="Screen moire or replay artifacts detected in video.",
                )
            )
        if passive_spoof_detected:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="PASSIVE_LIVENESS_FAILED",
                    field="face_video",
                    message="Passive anti-spoofing check did not confirm a live face.",
                )
            )
        if not emb_consistent:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="FACE_TRACKING_INCONSISTENT",
                    field="face_video",
                    message=f"Face identity changed or became unstable during video (consistency={mean_intra_sim:.2f}).",
                )
            )
        if challenge_verified is False:
            liveness_failed_reasons.append(
                ErrorDetail(
                    code="ACTIVE_CHALLENGE_FAILED",
                    field="face_video",
                    message=f"Requested liveness actions were not completed ({', '.join(challenge_failures)}).",
                )
            )

        liveness_passed = len(liveness_failed_reasons) == 0
        # Penalize reported liveness_score when temporal/active checks fail while keeping passive_liveness_score separate
        liveness_score = passive_score if liveness_passed else min(passive_score, 0.35)

        if not liveness_passed:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                match_score=round(match_score, 4),
                threshold=threshold,
                liveness_score=round(liveness_score, 4),
                liveness_passed=False,
                challenge_verified=challenge_verified,
                spoof_signals=spoof_signals,
                video_quality=video_quality,
                status=VideoVerificationStatus.LIVENESS_FAILED,
                errors=liveness_failed_reasons,
            )

        if not tracking_ok:
            return VerifyVideoResponse(
                request_id=request_id,
                verified=False,
                match_score=round(match_score, 4),
                threshold=threshold,
                liveness_score=round(liveness_score, 4),
                liveness_passed=False,
                challenge_verified=challenge_verified,
                spoof_signals=spoof_signals,
                video_quality=video_quality,
                status=VideoVerificationStatus.INCONCLUSIVE,
                errors=[
                    ErrorDetail(
                        code="TRACKING_INCONCLUSIVE",
                        field="face_video",
                        message="Could not maintain continuous face tracking across the video.",
                    )
                ],
            )

        if match_score >= threshold:
            status = VideoVerificationStatus.VERIFIED
            verified = True
            errors: list[ErrorDetail] = []
        elif match_score >= review_threshold:
            status = VideoVerificationStatus.INCONCLUSIVE
            verified = False
            errors = [
                ErrorDetail(
                    code="VIDEO_FACE_MATCH_INCONCLUSIVE",
                    field="face_video",
                    message="Video face match falls in the manual review band.",
                )
            ]
        else:
            status = VideoVerificationStatus.NOT_MATCHED
            verified = False
            errors = [
                ErrorDetail(
                    code="VIDEO_FACE_MISMATCH",
                    field="face_video",
                    message="Person in the video does not match the National ID card portrait.",
                )
            ]

        return VerifyVideoResponse(
            request_id=request_id,
            verified=verified,
            match_score=round(match_score, 4),
            threshold=threshold,
            liveness_score=round(liveness_score, 4),
            liveness_passed=True,
            challenge_verified=challenge_verified,
            spoof_signals=spoof_signals,
            video_quality=video_quality,
            status=status,
            errors=errors,
        )
