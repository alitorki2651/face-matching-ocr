# Technology Selection, Licensing & Model Evaluation

## 1. OCR Comparison

| Candidate | Persian Script & Digits | Guilloché & Skew Robustness | CPU / GPU Requirements | License | Decision |
|---|---|---|---|---|---|
| **EasyOCR (`fa`: CRAFT + CRNN)** | Native `fa` charset covering Persian letters (`پ چ ژ گ ک ی`) & `۰-۹` | Needs color-channel preprocessing on old cards; solid line localization | CPU PyTorch supported (~300 MB models); faster on GPU | **Apache-2.0** | **Selected Primary Engine** |
| **Tesseract 5 (`fas`)** | Native `fas.traineddata`; strong on clean binarized numerals | Poor on raw guilloché or skewed scenes; strong on isolated clean numeric crops | Very lightweight C++/CPU (~15 MB) | **Apache-2.0** | **Selected Numeric Cross-Checker** (when `tesseract` binary present) |
| **PaddleOCR / RapidOCR (`PP-OCRv3/v5`)** | Default `arabic` dicts prioritize Arabic-Indic `٤٥٦` and need RTL reordering / Persian fine-tuning | Strong `DBNet` detection | Fast ONNX (`RapidOCR`) or Paddle runtime | **Apache-2.0** | **Alternative / Future Fine-Tune Option** |
| **Hezar (`crnn-base-fa-v2`)** | Natively trained on Persian incl. digits | Requires separate line detector (`CRAFT`/`DBNet`) | Fast CPU CRNN (`trocr-base-fa-v2` slow on CPU) | **Apache-2.0** | **Alternative Recognizer** |
| **Surya OCR** | Multilingual Arabic script VLM | Strong on complex documents | Heavy GPU-oriented VLM | **Modified OpenRAIL-M** (commercial thresholds) | **Rejected** (license & GPU cost) |

## 2. Face Detection & Verification Comparison

| Candidate | Accuracy Reference | Commercial License | Offline Runtime | Decision |
|---|---|---|---|---|
| **InsightFace (`buffalo_l`: SCRFD-10G + ArcFace)** | ~99.8% LFW | MIT code, **Non-Commercial Research Only weights** | ONNX Runtime | **Not default** due to commercial weight restriction |
| **OpenCV YuNet (`face_detection_yunet_2023mar.onnx`)** | High detection + 5 landmarks | **MIT** | OpenCV DNN (~230 KB) | **Selected Detector & 5-pt Aligner** |
| **`fal/AuraFace-v1` (`glintr100.onnx`)** | **99.65% LFW, 96.10% AgeDB-30, 95.18% CFP-FP** | **Apache-2.0** (paired with YuNet instead of bundled SCRFD) | ONNX Runtime (~250 MB) | **Selected Face Embedder** |
| **OpenCV SFace (`128-d`)** | ~99.0–99.4% LFW | **Apache-2.0 / BSD** | OpenCV DNN (~37 MB) | Lightweight fallback option |
| **`facenet-pytorch` (`InceptionResnetV1`)** | 99.65% LFW (VGGFace2), ~93–95% AgeDB-30 | **MIT** | PyTorch | Lower cross-age accuracy than AuraFace |

## 3. Liveness & Anti-Spoofing Comparison

- **Passive Anti-Spoofing:** `Silent-Face-Anti-Spoofing` (`MiniFASNetV2` at `2.7x` + `MiniFASNetV1SE` at `4.0x`, **Apache-2.0**, ONNX Runtime). Ultra-lightweight (<5 MB) CPU inference catching printed texture and screen color distortion.
- **Temporal & Screen Forensics:** Frame-to-frame pixel/face diff + internal landmark variance (`static_frame_detected`), 2D rigid panning vs. 3D perspective variance (`planar_2d_motion_suspected`), and 2D FFT spectral moiré energy (`screen_replay_suspected`).
- **Active Challenge Liveness:** Google **MediaPipe `FaceLandmarker`** (478 3D landmarks, **Apache-2.0**) evaluating EAR blink recovery curves and `solvePnP` yaw/pitch trajectories against unpredictable single-use tokens.

## 4. Infrastructure Sizing & Calibration Notes

- **Minimum Dev (CPU):** 4 vCPU (AVX2), 6–8 GB RAM, 8 GB disk.
- **Production CPU Worker:** 8+ vCPU, 12–16 GB RAM, 20 GB SSD + `tmpfs` + Redis.
- **Production GPU Worker:** 8 vCPU, 16 GB RAM, NVIDIA T4/L4 (8–16 GB VRAM).
- **Threshold Calibration:** Thresholds (`OCR_MIN_FIELD_CONFIDENCE`, `FACE_VERIFY_THRESHOLD`, `FACE_REVIEW_THRESHOLD`, `LIVENESS_PASSIVE_THRESHOLD`) are exposed via environment variables and should be calibrated on a representative labeled dataset of both Iranian National ID formats before production enforcement.

## 5. Empirical Evaluation on Provided Reference Samples

> **Dataset Scope Note:** The measurements below were observed on the 3 provided National ID card images, 5 selfie images, and 1 verification video on the local CPU host (Intel Core i7-7500U, 2 cores / 4 threads, no GPU). Per project quality requirements, production FAR/FRR/CER claims must be calibrated and validated against a larger representative labeled dataset of both Iranian National ID formats before production enforcement.

### Card OCR Results (`scripts/evaluate_dataset.py`)

| Sample | Detected Type | Orientation Fix | Extracted `national_id` (Valid) | Extracted `first_name` / `last_name` / `father_name` / `birth_date` | Status | CPU Latency |
|---|---|---|---|---|---|---|
| `nationalCard1.jpg` | `new_smart` | `90°` CCW | `0850207533` (`true`) | `علی` / `ترکی` / `جواد` / `1378/07/21` | `SUCCESS` | `30.41s` |
| `nationalCard2.jpeg` | `new_smart` | `90°` CCW | `0850207533` (`true`) | `علی` / `ترکی` / `جواد` / `1378/07/21` | `SUCCESS` | `29.99s` |
| `nationalCardOld1.jpg` | `old_paper` | `0°` | `0382700260` (`true`) | `محسن` / `فخری زاده مهابادی` / `حسن` / `1340/01/01` | `SUCCESS` | `40.39s` |

### Face Verification Results (`YuNet` + `AuraFace-v1` Flip-TTA, `verify=0.36`, `review=0.28`)

- **Genuine Pairs (`nationalCard2.jpeg` vs `self1`–`self4`):** `0.5025`, `0.3773`, `0.4450`, `0.3771` (`VERIFIED`); `self5.jpg` (occluded hand/backlight): `0.3422` (`INCONCLUSIVE`).
- **Genuine Pairs (`nationalCard1.jpg` vs `self1`–`self5`):** `0.4585` (`self1`, `VERIFIED`), `0.3818` (`self3`, `VERIFIED`), `0.3483`/`0.2869`/`0.3097` (`self2`/`self4`/`self5`, `INCONCLUSIVE`).
- **Impostor Pairs (`nationalCardOld1.jpg` vs `self1`–`self5`):** `0.1436`–`0.2540` (5/5 `NOT_MATCHED`, zero false acceptances).
- **Per-pair CPU Latency:** `~1.0–1.5s`.

### Video & Liveness Results (`self_verification_1.mp4` vs `nationalCard1.jpg`)

- **Live Video (`self_verification_1.mp4`, 6s, 24 sampled frames):** `match_score=0.4593`, `passive_liveness_score=0.9996`, `temporal_motion_score=0.03067`, `tracking_consistency_ratio=1.0`, `status=VERIFIED` (`5.49s` CPU latency).
- **Synthetic Static-Image Spoof (`self1.jpg` repeated):** Rejected with `LIVENESS_FAILED` (`static_frame_detected=true`).

