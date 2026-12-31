/**
 * Centralized frontend API configuration for REALREEL.
 *
 * Uses VITE_API_BASE_URL when configured. Defaults to "" (same-origin) so
 * local Vite dev/preview servers proxy /api and /health to the FastAPI backend
 * without requiring backend CORS changes.
 */

const rawEnvBase =
  typeof import.meta !== "undefined" && import.meta.env
    ? import.meta.env.VITE_API_BASE_URL || ""
    : "";

export const API_BASE_URL = String(rawEnvBase).trim().replace(/\/+$/, "");

export const API_ENDPOINTS = {
  health: "/health",
  uploadVideo: "/api/v1/videos/upload",
  detectVideo: (videoId) => `/api/v1/videos/${encodeURIComponent(videoId)}/detect`,
};

export const UPLOAD_CONSTRAINTS = {
  maxSizeBytes: 100 * 1024 * 1024, // 100 MB (matches backend config.py)
  maxSizeLabel: "100 MB",
  allowedExtensions: [".mp4"],
  allowedMimeTypes: ["video/mp4"],
  formFieldName: "file",
};

export function buildApiUrl(path, baseUrl = API_BASE_URL) {
  const normalizedBase = String(baseUrl || "").trim().replace(/\/+$/, "");
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${normalizedBase}${normalizedPath}`;
}
