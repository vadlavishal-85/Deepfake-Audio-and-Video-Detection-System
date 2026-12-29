# REALREEL Backend

Backend foundation for **REALREEL – Video-Based Deepfake Detection and Suspicious Segment Identification**.

> **Scope:** REALREEL is strictly **video-only**. It does **not** perform audio analysis, audio-video fusion, or lip-sync detection.

## Directory Structure

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI application entry point
│   ├── config.py           # Centralized configuration & relative artifact paths
│   ├── schemas.py          # Pydantic API schemas (Phase 1 + future placeholders)
│   ├── model_loader.py     # EfficientNet-B0 checkpoint inspection/loading foundation
│   └── video_processor.py  # YuNet & frame sampling foundation (deferred to Phase 2)
├── config/
│   └── realreel_config.json
├── models/
│   ├── realreel_efficientnet_b0.pth
│   └── face_detection_yunet_2023mar.onnx
├── uploads/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

## Model Configuration Summary

Values are loaded dynamically from `config/realreel_config.json`:

| Setting | Value |
| --- | --- |
| Architecture | `EfficientNet-B0` (`video_frame_classifier`) |
| Input size | `224 × 224` |
| Classes | `FAKE = 0`, `REAL = 1` |
| Video aggregation | `average_real_probability` |
| Video classification threshold | `0.70` |
| Frame suspiciousness threshold | `0.70` (fake probability) |
| Frames sampled per video | `10` |
| Sampling interval | `1.1` seconds |
| Face detector | `YuNet` (`face_detection_yunet_2023mar.onnx`) |
| Localization | `heuristic_frame_score_grouping` |
| Warning | Estimated suspicious intervals; not ground-truth-validated. |

## Setup

### 1. Create and activate a virtual environment

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Python compatibility note:** The workspace machine currently runs **Python 3.14.7**. `torchvision` is not yet installed there, and some PyTorch/torchvision wheel releases lag behind the newest Python minor version. If `pip install torchvision` fails or resolves incompatibly on Python 3.14, create the backend venv with **Python 3.11 or 3.12**.

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the development server

```powershell
uvicorn app.main:app --reload
```

Interactive OpenAPI docs will be available at `http://127.0.0.1:8000/docs`.

## Phase 1 Endpoints

Only basic foundation endpoints are implemented in Phase 1:

- `GET /` – Returns the project name, welcome message, modality (`video-only`), phase, and version.
- `GET /health` – Returns backend health (`ok` or `degraded`), artifact availability (checkpoint, config JSON, YuNet ONNX, uploads directory), loaded configuration summary, and environment warnings.

Upload, prediction, and suspicious-interval endpoints are **not** implemented yet and are intentionally deferred to later phases. Inference is disabled (`inference_enabled: false`).

## Environment Variable Overrides (Optional)

All default paths are relative to `backend/`. You can override them if needed:

- `REALREEL_CONFIG_PATH` (default: `config/realreel_config.json`)
- `REALREEL_MODEL_PATH` (default: `models/realreel_efficientnet_b0.pth`)
- `REALREEL_FACE_DETECTOR_PATH` (default: `models/face_detection_yunet_2023mar.onnx`)
- `REALREEL_UPLOADS_DIR` (default: `uploads`)
- `REALREEL_DEVICE` (default: `auto`)
