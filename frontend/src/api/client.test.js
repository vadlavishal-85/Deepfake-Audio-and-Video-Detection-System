import test from "node:test";
import assert from "node:assert/strict";

import {
  ApiError,
  checkHealth,
  detectVideo,
  parseDetectionResponse,
  parseUploadResponse,
  uploadVideo,
  validateVideoFile,
} from "./client.js";
import { API_ENDPOINTS, UPLOAD_CONSTRAINTS, buildApiUrl } from "./config.js";

function makeFakeResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return typeof body === "string" ? body : JSON.stringify(body);
    },
  };
}

class MockXhr {
  constructor({ status = 201, responseText = "", triggerError = false, progress = [] } = {}) {
    this.status = status;
    this.responseText = responseText;
    this.triggerError = triggerError;
    this.progressEvents = progress;
    this.upload = {};
    this.method = null;
    this.url = null;
    this.body = null;
  }

  open(method, url) {
    this.method = method;
    this.url = url;
  }

  send(body) {
    this.body = body;
    queueMicrotask(() => {
      if (this.triggerError) {
        this.onerror?.();
        return;
      }
      for (const evt of this.progressEvents) {
        this.upload.onprogress?.(evt);
      }
      this.onload?.();
    });
  }

  abort() {
    this.onabort?.();
  }
}

test("buildApiUrl formats relative and explicit base URLs cleanly", () => {
  assert.equal(buildApiUrl(API_ENDPOINTS.health, ""), "/health");
  assert.equal(
    buildApiUrl(API_ENDPOINTS.uploadVideo, "http://127.0.0.1:8000/"),
    "http://127.0.0.1:8000/api/v1/videos/upload"
  );
  assert.equal(
    buildApiUrl(API_ENDPOINTS.detectVideo("abc123"), "http://127.0.0.1:8000"),
    "http://127.0.0.1:8000/api/v1/videos/abc123/detect"
  );
});

test("validateVideoFile accepts valid MP4 and rejects invalid inputs", () => {
  assert.equal(
    validateVideoFile({ name: "clip.mp4", type: "video/mp4", size: 2048 }).valid,
    true
  );
  assert.equal(validateVideoFile(null).valid, false);
  assert.equal(
    validateVideoFile({ name: "clip.avi", type: "video/avi", size: 2048 }).valid,
    false
  );
  assert.equal(
    validateVideoFile({ name: "clip.mp4", type: "text/plain", size: 2048 }).valid,
    false
  );
  assert.equal(
    validateVideoFile({ name: "empty.mp4", type: "video/mp4", size: 0 }).valid,
    false
  );
  assert.equal(
    validateVideoFile({
      name: "huge.mp4",
      type: "video/mp4",
      size: UPLOAD_CONSTRAINTS.maxSizeBytes + 1,
    }).valid,
    false
  );
});

test("checkHealth handles 200 OK, degraded response, and network failure", async () => {
  const okPayload = { status: "ok", model_loaded: true, face_detector_initialized: true };
  const ok = await checkHealth({
    fetchImpl: async () => makeFakeResponse(200, okPayload),
  });
  assert.equal(ok.status, "ok");

  await assert.rejects(
    () => checkHealth({ fetchImpl: async () => { throw new TypeError("offline"); } }),
    (err) => err instanceof ApiError && err.errorType === "NetworkError"
  );

  await assert.rejects(
    () => checkHealth({ fetchImpl: async () => makeFakeResponse(500, { detail: "boom" }) }),
    (err) => err instanceof ApiError && err.status === 500
  );

  await assert.rejects(
    () =>
      checkHealth({
        timeoutMs: 20,
        fetchImpl: async (_url, { signal }) =>
          new Promise((_resolve, reject) => {
            signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
          }),
      }),
    (err) => err instanceof ApiError && err.errorType === "TimeoutError"
  );
});

test("uploadVideo sends FormData with 'file' field and reports progress", async () => {
  const mockFile = new File([new Uint8Array([1, 2, 3, 4])], "demo.mp4", { type: "video/mp4" });
  const progressSeen = [];
  let capturedXhr = null;

  const result = await uploadVideo(mockFile, {
    onProgress: (pct) => progressSeen.push(pct),
    xhrFactory: () => {
      capturedXhr = new MockXhr({
        status: 201,
        progress: [
          { lengthComputable: true, loaded: 2, total: 4 },
          { lengthComputable: true, loaded: 4, total: 4 },
        ],
        responseText: JSON.stringify({
          status: "uploaded",
          video_id: "0123456789abcdef0123456789abcdef",
          stored_filename: "0123456789abcdef0123456789abcdef.mp4",
          original_filename: "demo.mp4",
          file_size_bytes: 4,
          metadata: { filename: "demo.mp4", width: 160, height: 120, total_frames: 10 },
          detection_executed: false,
        }),
      });
      return capturedXhr;
    },
  });

  assert.equal(capturedXhr.method, "POST");
  assert.equal(capturedXhr.url, "/api/v1/videos/upload");
  assert.equal(capturedXhr.body.get("file").name, "demo.mp4");
  assert.equal(result.video_id, "0123456789abcdef0123456789abcdef");
  assert.deepEqual(progressSeen, [50, 100]);
});

test("uploadVideo handles HTTP error, network error, and missing video_id", async () => {
  const mockFile = new File([new Uint8Array([1, 2, 3])], "bad.mp4", { type: "video/mp4" });

  await assert.rejects(
    () =>
      uploadVideo(mockFile, {
        xhrFactory: () =>
          new MockXhr({
            status: 413,
            responseText: JSON.stringify({ detail: "File too large", error_type: "FileTooLarge" }),
          }),
      }),
    (err) => err instanceof ApiError && err.status === 413 && err.message === "File too large"
  );

  await assert.rejects(
    () => uploadVideo(mockFile, { xhrFactory: () => new MockXhr({ triggerError: true }) }),
    (err) => err instanceof ApiError && err.errorType === "NetworkError"
  );

  assert.throws(
    () => parseUploadResponse({ status: "uploaded", metadata: {} }),
    (err) => err instanceof ApiError && err.errorType === "MissingVideoId"
  );
});

test("detectVideo handles success, 422 insufficient-data payload, missing ID, and 404/500", async () => {
  const validPayload = {
    video_id: "0123456789abcdef0123456789abcdef",
    aggregation_status: "success",
    aggregation_method: "average_real_probability",
    threshold: 0.7,
    predicted_label: "FAKE",
    confidence: 0.84,
    stats: {
      average_real_probability: 0.16,
      average_fake_probability: 0.84,
      min_real_probability: 0.1,
      max_real_probability: 0.3,
    },
    summary: {
      total_sampled_frames: 10,
      successful_frames: 10,
      failed_frames: 0,
      successful_face_crop_frames: 9,
      successful_fallback_frames: 1,
    },
    failed_errors: [],
    frames: [],
    estimated_suspicious_intervals: [],
  };

  const ok = await detectVideo("0123456789abcdef0123456789abcdef", {
    fetchImpl: async () => makeFakeResponse(200, validPayload),
  });
  assert.equal(ok.classified, true);
  assert.equal(ok.result.predicted_label, "FAKE");

  const failedFramesPayload = {
    ...validPayload,
    aggregation_status: "failed",
    predicted_label: null,
    confidence: null,
    stats: null,
  };
  const insufficient = await detectVideo("0123456789abcdef0123456789abcdef", {
    fetchImpl: async () => makeFakeResponse(422, failedFramesPayload),
  });
  assert.equal(insufficient.classified, false);
  assert.equal(insufficient.result.predicted_label, null);

  await assert.rejects(
    () => detectVideo(""),
    (err) => err instanceof ApiError && err.errorType === "MissingVideoId"
  );

  await assert.rejects(
    () =>
      detectVideo("0123456789abcdef0123456789abcdef", {
        fetchImpl: async () =>
          makeFakeResponse(404, { detail: "Uploaded video not found.", error_type: "VideoNotFound" }),
      }),
    (err) => err instanceof ApiError && err.status === 404
  );

  assert.throws(
    () => parseDetectionResponse({ unexpected: true }),
    (err) => err instanceof ApiError && err.errorType === "InvalidDetectionResponse"
  );
});
