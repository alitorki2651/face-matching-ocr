#!/usr/bin/env python3
"""Benchmark & evaluation harness for Iranian National ID OCR, Face Verification, and Liveness."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from id_verification.config import Settings  # noqa: E402
from id_verification.core.security import ChallengeTokenManager, SecretCrypto  # noqa: E402
from id_verification.core.session_store import EphemeralStore  # noqa: E402
from id_verification.core.storage import TempStorageManager  # noqa: E402
from id_verification.services.verification_service import (  # noqa: E402
    ServiceContainer,
    VerificationService,
)


def main() -> None:
    cfg = Settings(
        model_dir=ROOT / "models",
        temp_dir=ROOT / ".runtime_tmp",
    )
    crypto = SecretCrypto(cfg.encryption_key, app_env=cfg.app_env)
    store = EphemeralStore(crypto=crypto)
    storage = TempStorageManager(cfg.temp_dir)
    chal = ChallengeTokenManager(cfg.challenge_signing_key)
    container = ServiceContainer.build(cfg, store, storage, chal)
    service = VerificationService(container)

    report: dict[str, object] = {"cards": [], "face_pairs": [], "videos": []}

    card_dir = ROOT / "example_national_cards"
    card_files = sorted(card_dir.glob("*"))
    for cf in card_files:
        t0 = time.perf_counter()
        res = service.extract_national_id(cf.read_bytes(), request_id=f"eval-{cf.name}", create_session=True)
        dt = time.perf_counter() - t0
        report["cards"].append(
            {
                "file": cf.name,
                "latency_sec": round(dt, 3),
                "result": res.model_dump(mode="json"),
            }
        )

    self_files = sorted((ROOT / "example_self_images").glob("*"))
    for cf in card_files:
        c_bytes = cf.read_bytes()
        for sf in self_files:
            t0 = time.perf_counter()
            f_res = service.verify_face(sf.read_bytes(), request_id=f"eval-{cf.name}-{sf.name}", card_bytes=c_bytes)
            dt = time.perf_counter() - t0
            report["face_pairs"].append(
                {
                    "card": cf.name,
                    "selfie": sf.name,
                    "latency_sec": round(dt, 3),
                    "verified": f_res.verified,
                    "match_score": f_res.match_score,
                    "status": f_res.status.value,
                    "selfie_quality": f_res.selfie_quality.model_dump(mode="json"),
                }
            )

    video_files = sorted((ROOT / "example_self_videos").glob("*"))
    if card_files and video_files:
        ref_card = card_files[0]
        for vf in video_files:
            t0 = time.perf_counter()
            v_res = service.verify_video(
                vf.read_bytes(),
                request_id=f"eval-{ref_card.name}-{vf.name}",
                card_bytes=ref_card.read_bytes(),
            )
            dt = time.perf_counter() - t0
            report["videos"].append(
                {
                    "card": ref_card.name,
                    "video": vf.name,
                    "latency_sec": round(dt, 3),
                    "result": v_res.model_dump(mode="json"),
                }
            )

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

