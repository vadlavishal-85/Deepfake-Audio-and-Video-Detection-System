/**
 * Reusable FastAPI client for REALREEL (Phase 11).
 *
 * Keeps all HTTP requests, upload progress tracking, validation, and response
 * parsing separate from React UI components.
 */

import { API_BASE_URL, API_ENDPOINTS, UPLOAD_CONSTRAINTS, buildApiUrl } from "./config.js";

export class ApiError extends Error {
  constructor(message, { status = null, errorType = "ApiError", payload = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorType = errorType;
    this.payload = payload;
  }
}

export function validateVideoFile(file, constraints = UPLOAD_CONSTRAINTS) {
  if (!file) {
    return { valid: false, error: "Please select an MP4 video file first." };
  }
  const name = String(file.name || "").trim();
  if (!name) {
    return { valid: false, error: "Selected file has no filename." };
  }

  const dotIdx = name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : "";
  if (!constraints.allowedExtensions.includes(ext)) {
    return {
      valid: false,
      error: `Unsupported file format. Please select an MP4 video (${constraints.allowedExtensions.join(", ")}).`,
    };
  }

  if (file.type) {
    const normalizedMime = String(file.type).split(";", 1)[0].trim().toLowerCase();
    if (normalizedMime && !constraints.allowedMimeTypes.includes(normalizedMime)) {
      return {
        valid: false,
        error: `Unsupported file type (${normalizedMime}). Only video/mp4 files are accepted.`,
      };
    }
  }

  if (typeof file.size !== "number" || file.size <= 0) {
    return { valid: false, error: "Selected video file is empty." };
  }

  if (file.size > constraints.maxSizeBytes) {
    return {
      valid: false,
      error: `File exceeds the maximum allowed size of ${constraints.maxSizeLabel}.`,
    };
  }

  return { valid: true, error: null };
}

function friendlyErrorMessage(status, serverPayload, fallbackMessage) {
  if (serverPayload && typeof serverPayload === "object" && typeof serverPayload.detail === "string") {
    return serverPayload.detail;
  }
  if (status === 400) return "The request or video file was invalid.";
  if (status === 404) return "The uploaded video could not be found on the server.";
  if (status === 413) return `The video exceeds the maximum allowed size of ${UPLOAD_CONSTRAINTS.maxSizeLabel}.`;
  if (status === 415) return "Unsupported file format. Only MP4 (video/mp4) files are accepted.";
  if (status === 422) return "The video could not be processed or had insufficient usable frames.";
  if (status >= 500) return "The backend encountered an internal error. Please try again.";
  return fallbackMessage;
}

function safeParseJson(text) {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export function parseHealthResponse(data) {
  if (!data || typeof data !== "object" || typeof data.status !== "string") {
    throw new ApiError("Received an unexpected health response from the backend.", {
      errorType: "InvalidHealthResponse",
    });
  }
  return data;
}

export function parseUploadResponse(data) {
  if (!data || typeof data !== "object") {
    throw new ApiError("Received an invalid upload response from the backend.", {
      errorType: "InvalidUploadResponse",
    });
  }
  if (typeof data.video_id !== "string" || !data.video_id.trim()) {
    throw new ApiError("Upload succeeded without returning a valid video ID.", {
      errorType: "MissingVideoId",
    });
  }
  if (!data.metadata || typeof data.metadata !== "object") {
    throw new ApiError("Upload response is missing video metadata.", {
      errorType: "InvalidUploadResponse",
    });
  }
  return data;
}

export function parseDetectionResponse(data) {
  if (!data || typeof data !== "object") {
    throw new ApiError("Received an invalid detection response from the backend.", {
      errorType: "InvalidDetectionResponse",
    });
  }
  if (
    typeof data.aggregation_status !== "string" ||
    !data.summary ||
    typeof data.summary !== "object" ||
    !Array.isArray(data.frames)
  ) {
    throw new ApiError("Detection response does not match the expected schema.", {
      errorType: "InvalidDetectionResponse",
    });
  }
  return data;
}

export const DEFAULT_HEALTH_TIMEOUT_MS = 8000;

export async function checkHealth({
  baseUrl = API_BASE_URL,
  fetchImpl = fetch,
  signal,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
} = {}) {
  const url = buildApiUrl(API_ENDPOINTS.health, baseUrl);
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      throw new ApiError("Health check was cancelled.", { errorType: "AbortError" });
    }
    signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  const timer =
    typeof timeoutMs === "number" && timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;

  let response;
  try {
    response = await fetchImpl(url, { method: "GET", signal: controller.signal });
  } catch (err) {
    if (timedOut) {
      throw new ApiError(
        `Backend health check timed out after ${Math.round(timeoutMs / 1000)}s.`,
        { errorType: "TimeoutError" }
      );
    }
    if (err?.name === "AbortError") throw err;
    throw new ApiError("Unable to reach the REALREEL backend. Make sure FastAPI is running.", {
      errorType: "NetworkError",
    });
  } finally {
    if (timer !== null) clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onExternalAbort);
  }

  const text = await response.text();
  const data = safeParseJson(text);

  if (!response.ok) {
    throw new ApiError(
      friendlyErrorMessage(response.status, data, "Health check failed."),
      {
        status: response.status,
        errorType: data?.error_type || "HealthCheckFailed",
        payload: data,
      }
    );
  }

  return parseHealthResponse(data);
}

export function uploadVideo(
  file,
  { baseUrl = API_BASE_URL, onProgress, xhrFactory = () => new XMLHttpRequest(), signal } = {}
) {
  const validation = validateVideoFile(file);
  if (!validation.valid) {
    return Promise.reject(
      new ApiError(validation.error, { status: 400, errorType: "ClientValidationError" })
    );
  }

  const url = buildApiUrl(API_ENDPOINTS.uploadVideo, baseUrl);

  return new Promise((resolve, reject) => {
    const xhr = xhrFactory();
    const formData = new FormData();
    formData.append(UPLOAD_CONSTRAINTS.formFieldName, file, file.name);

    const onAbort = () => {
      try {
        xhr.abort();
      } catch {
        // Ignore abort errors on already-closed XHR instances.
      }
    };

    if (signal) {
      if (signal.aborted) {
        reject(new ApiError("Upload was cancelled.", { errorType: "AbortError" }));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    const cleanup = () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    };

    const emitProgress = (pct) => {
      if (typeof onProgress === "function" && pct !== lastProgress) {
        lastProgress = pct;
        onProgress(pct);
      }
    };

    let lastProgress = -1;

    if (xhr.upload && typeof onProgress === "function") {
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && event.total > 0) {
          emitProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
        }
      };
    }

    xhr.onerror = () => {
      cleanup();
      reject(
        new ApiError("Upload failed because the backend could not be reached.", {
          errorType: "NetworkError",
        })
      );
    };

    xhr.onabort = () => {
      cleanup();
      reject(new ApiError("Upload was cancelled.", { errorType: "AbortError" }));
    };

    xhr.onload = () => {
      cleanup();
      const data = safeParseJson(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          emitProgress(100);
          resolve(parseUploadResponse(data));
        } catch (parseErr) {
          reject(parseErr);
        }
        return;
      }
      reject(
        new ApiError(
          friendlyErrorMessage(xhr.status, data, "Video upload failed."),
          {
            status: xhr.status,
            errorType: data?.error_type || "UploadFailed",
            payload: data,
          }
        )
      );
    };

    xhr.open("POST", url, true);
    xhr.send(formData);
  });
}

export async function detectVideo(
  videoId,
  { baseUrl = API_BASE_URL, fetchImpl = fetch, signal } = {}
) {
  const safeId = String(videoId || "").trim();
  if (!safeId) {
    throw new ApiError("Missing video ID. Please upload the video again.", {
      status: 400,
      errorType: "MissingVideoId",
    });
  }

  const url = buildApiUrl(API_ENDPOINTS.detectVideo(safeId), baseUrl);
  let response;
  try {
    response = await fetchImpl(url, { method: "POST", signal });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new ApiError("Detection failed because the backend could not be reached.", {
      errorType: "NetworkError",
    });
  }

  const text = await response.text();
  const data = safeParseJson(text);

  // Backend returns 422 with a full VideoPredictionResult when all frames fail
  // or no usable frames exist (predicted_label is null — never fabricated).
  if (
    response.status === 422 &&
    data &&
    typeof data === "object" &&
    typeof data.aggregation_status === "string" &&
    data.summary
  ) {
    const parsed = parseDetectionResponse(data);
    return { classified: false, result: parsed };
  }

  if (!response.ok) {
    throw new ApiError(
      friendlyErrorMessage(response.status, data, "Video detection failed."),
      {
        status: response.status,
        errorType: data?.error_type || "DetectionFailed",
        payload: data,
      }
    );
  }

  return { classified: true, result: parseDetectionResponse(data) };
}
