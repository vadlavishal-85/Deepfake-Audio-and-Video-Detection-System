# REALREEL Backend

Backend for **REALREEL – Video-Based Deepfake Detection and Suspicious Segment Identification**.

> **Scope:** REALREEL is strictly **video-only**. It does **not** perform audio analysis, audio-video fusion, or lip-sync detection.

## Directory Structure

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI entry point (/, /health, upload endpoint)
│   ├── config.py           # Centralized configuration & relative artifact paths
│   ├── schemas.py          # Pydantic API and pipeline schemas
│   ├── model_loader.py     # EfficientNet-B0 loading & frame-level inference
│   ├── video_processor.py  # Metadata inspection, frame sampling, YuNet cropping
│   ├── aggregator.py       # Video-level score aggregation & pipeline runner
│   ├── localizer.py        # Heuristic suspicious interval identification
│   └── upload_service.py   # Streaming video upload & OpenCV validation service
├── config/
│   └── realreel_config.json
├── models/
│   ├── realreel_efficientnet_b0.pth
│   └── face_detection_yunet_2023mar.onnx
├── tests/
│   ├── test_video_processor.py
│   ├── test_face_detection.py
│   ├── test_frame_inference.py
│   ├── test_aggregator.py
│   ├── test_localizer.py
│   └── test_upload_api.py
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

> **Python compatibility note:** The workspace virtual environment `backend/.venv` uses **Python 3.13.9** with CPU-only `torch==2.16.0+cpu` and `torchvision==0.29.2+cpu`.

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

To run the FastAPI `TestClient` upload tests, ensure `httpx` is also installed inside `backend/.venv`:

```powershell
pip install httpx
```

### 3. Run the development server

```powershell
uvicorn app.main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Active API Endpoints (through Phase 7)

> **Important:** Upload validation does **not** perform deepfake detection (`inference_enabled: false`). Video prediction endpoints are not implemented yet.

### `GET /`

Returns the project name, welcome message, modality (`video-only`), phase, and version.

### `GET /health`

Returns backend health (`ok` or `degraded`), package versions, artifact availability, EfficientNet-B0 load state, YuNet initialization state, loaded configuration summary, and warnings.

### `POST /api/v1/videos/upload`

Accepts a video upload, streams it to `uploads/` in bounded chunks (1 MB), enforces file size limits during streaming, validates OpenCV decodability, and stores it under a unique server-generated filename.

- **Content-Type:** `multipart/form-data`
- **Form field:** `file`
- **Supported format:** `.mp4` (`video/mp4`)
- **Default maximum size:** `100 MB` (`104,857,600` bytes; override with `REALREEL_MAX_UPLOAD_SIZE_BYTES`)

**Example request (`curl`):**

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/upload \
  -F "file=@sample.mp4;type=video/mp4"
```

**Successful response (`201 Created`):**

```json
{
  "status": "uploaded",
  "video_id": "a1b2c3d4e5f6471892a3b4c5d6e7f809",
  "stored_filename": "a1b2c3d4e5f6471892a3b4c5d6e7f809.mp4",
  "original_filename": "sample.mp4",
  "content_type": "video/mp4",
  "file_size_bytes": 3209,
  "metadata": {
    "filename": "a1b2c3d4e5f6471892a3b4c5d6e7f809.mp4",
    "duration_seconds": 1.2,
    "fps": 10.0,
    "total_frames": 12,
    "width": 160,
    "height": 120,
    "resolution": "160x120",
    "codec": "mp4v",
    "can_open": true,
    "can_decode": true,
    "error": null
  },
  "detection_executed": false,
  "message": "Video uploaded and validated successfully. Deepfake detection has not yet been executed."
}
```

**Error responses:**

- `400 Bad Request` — empty, unreadable, or invalid MP4 file:
  ```json
  {
    "detail": "Uploaded file is not a valid, readable MP4 video.",
    "error_type": "InvalidVideoFile"
  }
  ```
- `413 Content Too Large` — upload exceeded maximum allowed size:
  ```json
  {
    "detail": "Uploaded file exceeds the maximum allowed size of 104857600 bytes.",
    "error_type": "FileTooLarge"
  }
  ```
- `415 Unsupported Media Type` — unsupported extension or MIME content type:
  ```json
  {
    "detail": "Unsupported file extension. Allowed extensions: .mp4.",
    "error_type": "UnsupportedFileExtension"
  }
  ```
- `500 Internal Server Error` — unexpected internal error:
  ```json
  {
    "detail": "Internal server error.",
    "error_type": "RuntimeError"
  }
  ```

## Environment Variable Overrides (Optional)

- `REALREEL_CONFIG_PATH` (default: `config/realreel_config.json`)
- `REALREEL_MODEL_PATH` (default: `models/realreel_efficientnet_b0.pth`)
- `REALREEL_FACE_DETECTOR_PATH` (default: `models/face_detection_yunet_2023mar.onnx`)
- `REALREEL_UPLOADS_DIR` (default: `uploads`)
- `REALREEL_MAX_UPLOAD_SIZE_BYTES` (default: `104857600`)
- `REALREEL_DEVICE` (default: `auto`)
