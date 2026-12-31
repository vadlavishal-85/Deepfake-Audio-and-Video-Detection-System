# REALREEL Backend

Backend for **REALREEL – Video-Based Deepfake Detection and Suspicious Segment Identification**.

> **Scope:** REALREEL is strictly **video-only**. It does **not** perform audio analysis, audio-video fusion, or lip-sync detection.

## Directory Structure

```text
backend/
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI entry point (/, /health, upload & detect APIs)
│   ├── config.py             # Centralized configuration & relative artifact paths
│   ├── schemas.py            # Pydantic API and pipeline schemas
│   ├── model_loader.py       # EfficientNet-B0 loading & frame-level inference
│   ├── video_processor.py    # Metadata inspection, frame sampling, YuNet cropping
│   ├── aggregator.py         # Video-level score aggregation & pipeline runner
│   ├── localizer.py          # Heuristic suspicious interval identification
│   ├── upload_service.py     # Streaming video upload & OpenCV validation service
│   └── detection_service.py  # Detection orchestration, ID validation & thread lock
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
│   ├── test_upload_api.py
│   └── test_detection_api.py
├── uploads/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

## Detection Pipeline Overview

When `POST /api/v1/videos/{video_id}/detect` is invoked, it reuses the already-loaded EfficientNet-B0 model and YuNet ONNX detector (no reloading per request; serialized via a thread lock for shared CPU safety) and runs:

1. Validate `video_id` format and resolve the stored `.mp4` inside `uploads/`.
2. Inspect metadata and uniformly sample frames (`frames_per_video = 10`).
3. Detect the largest valid face per frame with YuNet and crop to `224 × 224` RGB (`full_frame_fallback` if no valid face is detected).
4. Run EfficientNet-B0 frame-level inference (`FAKE = 0`, `REAL = 1`, ImageNet normalization).
5. Aggregate **successful** frame probabilities using the frozen rule (`average_real_probability >= 0.70 → REAL`, `< 0.70 → FAKE`).
6. Group suspicious sampled frames (`fake_probability >= 0.70`, gap `<= 1.5 × 1.1s`) into **estimated suspicious intervals**.

> **Important distinction:**
> - **Video-level classification** (`predicted_label`, `stats`) is aggregated from successful EfficientNet-B0 frame predictions using the frozen `0.70` threshold.
> - **Estimated suspicious intervals** (`estimated_suspicious_intervals`) are **heuristic estimates** derived from sparsely sampled frames. They are **not** exact manipulated segments or ground-truth-validated boundaries.

## Model Configuration Summary

Values loaded dynamically from `config/realreel_config.json`:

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

## Setup & Execution

### 1. Create and activate the virtual environment

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Python compatibility note:** `backend/.venv` uses **Python 3.13.9** with CPU-only `torch==2.16.0+cpu` and `torchvision==0.29.2+cpu`.

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Start the backend server

```powershell
uvicorn app.main:app --reload
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 4. Run the complete test suite

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Active API Endpoints

### `GET /`

Returns the project name, welcome message, modality (`video-only`), phase, version (`0.9.0`), and `inference_enabled`.

### `GET /health`

Returns backend health (`ok` or `degraded`), package versions, artifact availability, separate status fields for `model_loaded`, `face_detector_initialized`, `detection_endpoint_registered`, and `inference_enabled`, loaded configuration summary, and warnings.

### `POST /api/v1/videos/upload`

Streams and validates an `.mp4` (`video/mp4`) upload (default max `100 MB`) in bounded `1 MB` chunks, verifies OpenCV decodability, and stores it under a unique server-generated `video_id`. Does **not** execute deepfake detection.

- **Content-Type:** `multipart/form-data` (field: `file`)
- **Success:** `201 Created` (`VideoUploadResponse` with `video_id`, `stored_filename`, `metadata`, `detection_executed: false`)
- **Errors:** `400` (empty/unreadable video), `413` (oversized), `415` (unsupported extension/MIME), `500` (internal error)

### `POST /api/v1/videos/{video_id}/detect`

Runs the full video-only detection pipeline on a previously uploaded video. Uploaded videos are preserved on disk after detection.

- **Path parameter:** `video_id` (32-character lowercase hex UUID returned by `/upload`)

**Example request (`curl`):**

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/a1b2c3d4e5f6471892a3b4c5d6e7f809/detect
```

**Successful response (`200 OK`, abbreviated):**

```json
{
  "video_id": "a1b2c3d4e5f6471892a3b4c5d6e7f809",
  "filename": "a1b2c3d4e5f6471892a3b4c5d6e7f809.mp4",
  "aggregation_status": "success",
  "aggregation_method": "average_real_probability",
  "threshold": 0.7,
  "predicted_label": "FAKE",
  "confidence": 0.82,
  "stats": {
    "average_real_probability": 0.18,
    "average_fake_probability": 0.82,
    "min_real_probability": 0.08,
    "max_real_probability": 0.35
  },
  "summary": {
    "total_sampled_frames": 10,
    "successful_frames": 10,
    "failed_frames": 0,
    "successful_face_crop_frames": 9,
    "successful_fallback_frames": 1
  },
  "failed_errors": [],
  "frames": [],
  "estimated_suspicious_intervals": [
    {
      "start_time_seconds": 0.0,
      "end_time_seconds": 3.85,
      "duration_seconds": 3.85,
      "suspicious_frame_count": 4,
      "frame_indices": [0, 12, 24, 36],
      "mean_fake_probability": 0.85,
      "max_fake_probability": 0.92
    }
  ],
  "localization_method": "heuristic_frame_score_grouping",
  "localization_warning": "Estimated suspicious intervals; not ground-truth-validated.",
  "message": "Detection completed successfully. Video-level classification reflects the frozen average REAL probability threshold; any suspicious intervals are heuristic estimates from sampled frames."
}
```

**Status codes:**

- `200 OK` — Detection completed (`aggregation_status`: `"success"` or `"partial"` with failed frames reported).
- `400 Bad Request` — Malformed `video_id` (`InvalidVideoId`).
- `404 Not Found` — Uploaded video does not exist (`VideoNotFound`).
- `422 Unprocessable Content` — Unreadable video (`VideoProcessingFailed`) or all frames failed/insufficient usable frames (`aggregation_status: "failed"` / `"insufficient_data"`, `predicted_label: null`).
- `500 Internal Server Error` — Unexpected internal error (no local paths or tracebacks exposed).

## Environment Variable Overrides (Optional)

- `REALREEL_CONFIG_PATH` (default: `config/realreel_config.json`)
- `REALREEL_MODEL_PATH` (default: `models/realreel_efficientnet_b0.pth`)
- `REALREEL_FACE_DETECTOR_PATH` (default: `models/face_detection_yunet_2023mar.onnx`)
- `REALREEL_UPLOADS_DIR` (default: `uploads`)
- `REALREEL_MAX_UPLOAD_SIZE_BYTES` (default: `104857600`)
- `REALREEL_DEVICE` (default: `auto`)

## Operational Reliability Notes

- **Startup & readiness (`GET /health`):** On startup, the backend loads `realreel_config.json`, the EfficientNet-B0 checkpoint, and the YuNet ONNX detector separately. `/health` reports `model_loaded`, `face_detector_initialized`, `detection_endpoint_registered`, and `inference_enabled` independently. If either model component fails to load, `status` is `"degraded"` and `inference_enabled` is `false` (even though the route remains registered).
- **Upload-to-detection workflow:** Call `POST /api/v1/videos/upload` to stream and validate an `.mp4`, then pass the returned 32-character `video_id` to `POST /api/v1/videos/{video_id}/detect`.
- **CPU inference serialization:** Inference runs synchronously inside FastAPI's threadpool and is serialized via `app.state.inference_lock` (`threading.Lock`) to protect shared CPU EfficientNet-B0 memory and YuNet's stateful `setInputSize()`. Concurrent detection calls execute sequentially rather than in parallel.
- **Partial & full failures:** If some sampled frames fail inference, `/detect` returns `200 OK` with `aggregation_status: "partial"`, aggregates only successful frames, and lists failed frames in `failed_errors`. If all frames fail or no usable frames exist, `/detect` returns `422 Unprocessable Content` with `predicted_label: null`.
- **Uploaded video retention:** Successfully uploaded videos remain on disk under `backend/uploads/` after detection so repeated requests for the same `video_id` succeed without re-uploading. Failed or invalid uploads are cleaned up immediately.
- **Known limitations:** Inference is CPU-only on this environment, concurrent detection requests serialize behind one lock, and estimated suspicious intervals are heuristic approximations rather than ground-truth-validated boundaries.
