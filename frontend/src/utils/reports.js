/**
 * Pure utilities for REALREEL Analysis History, JSON Reports, and System Status.
 *
 * Strictly preserves backend-provided values. Never fabricates history entries,
 * missing metadata, hardware usage, uptime, or model accuracy.
 */

export const REPORT_SCHEMA_VERSION = "realreel-analysis-report/v1";

export const REPORT_DISCLAIMER =
  "Automated video-only model analysis output. Suspicious intervals are heuristic " +
  "estimates grouped from sampled frames, not verified manipulation boundaries. " +
  "This report is not a certified forensic determination and does not guarantee " +
  "that a video is authentic or manipulated.";

export const INTERVAL_DISCLAIMER =
  "Suspicious intervals are model-generated heuristic estimates based on sampled " +
  "frames, not verified frame-by-frame manipulation boundaries.";

/**
 * Inserts or updates a session history entry. Retrying detection on the same
 * videoId updates the existing entry in place instead of creating duplicates.
 */
export function upsertHistoryEntry(entries, nextEntry) {
  const list = Array.isArray(entries) ? entries : [];
  if (!nextEntry) return list;

  const key = nextEntry.videoId || nextEntry.id;
  if (!key) return [nextEntry, ...list];

  const existingIdx = list.findIndex(
    (item) => (item.videoId && item.videoId === key) || (item.id && item.id === key)
  );

  if (existingIdx === -1) {
    return [nextEntry, ...list];
  }

  const updated = [...list];
  updated.splice(existingIdx, 1);
  return [nextEntry, ...updated];
}

export function getHistoryEntryStatus(entry) {
  if (!entry) return "unknown";
  if (entry.status === "failed" || (!entry.result && entry.errorMessage)) return "failed";
  const agg = entry.result?.aggregation_status;
  if (agg === "failed" || agg === "insufficient_data" || !entry.result?.predicted_label) {
    return "insufficient";
  }
  if (agg === "partial") return "partial";
  return "success";
}

export function filterHistoryItems(entries, { query = "", verdictFilter = "all" } = {}) {
  const list = Array.isArray(entries) ? entries : [];
  const normalizedQuery = String(query || "").trim().toLowerCase();

  return list.filter((entry) => {
    const filename = String(
      entry.originalFilename || entry.result?.filename || entry.uploadResult?.original_filename || ""
    ).toLowerCase();

    if (normalizedQuery && !filename.includes(normalizedQuery)) {
      return false;
    }

    if (verdictFilter === "all") return true;

    const label = entry.result?.predicted_label || null;
    const status = getHistoryEntryStatus(entry);

    if (verdictFilter === "REAL") return label === "REAL";
    if (verdictFilter === "FAKE") return label === "FAKE";
    if (verdictFilter === "partial") return status === "partial";
    if (verdictFilter === "failed") return status === "failed" || status === "insufficient";
    return true;
  });
}

export function sanitizeReportStem(value) {
  const raw = String(value || "").trim().replace(/\.[^.]+$/, "");
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
  return cleaned || "analysis";
}

export function buildReportFilename(entry, nowDate = new Date()) {
  const nameSource =
    entry?.originalFilename ||
    entry?.uploadResult?.original_filename ||
    entry?.result?.filename ||
    entry?.videoId ||
    entry?.result?.video_id ||
    "analysis";

  const stem = sanitizeReportStem(nameSource);
  const stampDate = entry?.completedAt ? new Date(entry.completedAt) : nowDate;
  const isoDay = Number.isNaN(stampDate.getTime())
    ? "undated"
    : stampDate.toISOString().slice(0, 10);

  return `realreel_report_${stem}_${isoDay}.json`;
}

/**
 * Builds an honest structured JSON report from an actual history entry (or
 * detection result). Missing backend fields are kept as null/empty rather than
 * fabricated.
 */
export function buildReportPayload(entry, { generatedAt = new Date() } = {}) {
  if (!entry) return null;

  const result = entry.result || null;
  const uploadMeta = entry.uploadResult?.metadata || null;
  const videoMeta = result?.video_metadata || uploadMeta || null;
  const summary = result?.summary || null;
  const stats = result?.stats || null;
  const intervals = Array.isArray(result?.estimated_suspicious_intervals)
    ? result.estimated_suspicious_intervals
    : [];
  const frames = Array.isArray(result?.frames) ? result.frames : [];
  const failedErrors = Array.isArray(result?.failed_errors) ? result.failed_errors : [];

  const analysisDate = entry.completedAt ? new Date(entry.completedAt) : null;
  const analysisTimestamp =
    analysisDate && !Number.isNaN(analysisDate.getTime()) ? analysisDate.toISOString() : null;

  const processingStatus =
    result?.aggregation_status || (entry.status === "failed" ? "failed" : "unknown");

  return {
    report_schema: REPORT_SCHEMA_VERSION,
    modality: "video-only",
    generated_at: generatedAt.toISOString(),
    disclaimer: REPORT_DISCLAIMER,
    analysis_timestamp: analysisTimestamp,
    video_id: entry.videoId || result?.video_id || null,
    original_filename:
      entry.originalFilename ||
      entry.uploadResult?.original_filename ||
      result?.filename ||
      null,
    processing_status: processingStatus,
    verdict: {
      predicted_label: result?.predicted_label ?? null,
      confidence: typeof result?.confidence === "number" ? result.confidence : null,
      confidence_note:
        "Model confidence represents the predicted class probability, not certainty.",
      threshold: typeof result?.threshold === "number" ? result.threshold : null,
      aggregation_method: result?.aggregation_method ?? null,
    },
    probabilities: stats
      ? {
          average_real_probability:
            typeof stats.average_real_probability === "number"
              ? stats.average_real_probability
              : null,
          average_fake_probability:
            typeof stats.average_fake_probability === "number"
              ? stats.average_fake_probability
              : null,
          min_real_probability:
            typeof stats.min_real_probability === "number" ? stats.min_real_probability : null,
          max_real_probability:
            typeof stats.max_real_probability === "number" ? stats.max_real_probability : null,
        }
      : null,
    video_metadata: videoMeta,
    frame_summary: summary,
    failed_errors: failedErrors,
    suspicious_intervals: {
      localization_method: result?.localization_method ?? null,
      localization_warning: result?.localization_warning ?? null,
      estimate_disclaimer: INTERVAL_DISCLAIMER,
      count: intervals.length,
      intervals,
    },
    frames,
    error: result?.error || entry.errorMessage || null,
    backend_message: result?.message ?? null,
  };
}

export function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/**
 * Derives honest System Status cards exclusively from the live GET /health
 * payload. Unavailable fields are clearly marked rather than invented.
 */
export function buildSystemStatusSummary({
  healthState = "checking",
  healthData = null,
  healthError = null,
  lastSuccessAt = null,
  lastCheckedAt = null,
} = {}) {
  const connectivity =
    healthState === "ok"
      ? "Online"
      : healthState === "degraded"
      ? "Online (Degraded)"
      : healthState === "offline"
      ? "Offline"
      : "Checking…";

  const apiStatus = healthData?.status
    ? healthData.status === "ok"
      ? "OK"
      : String(healthData.status).toUpperCase()
    : healthState === "offline"
    ? "Unavailable"
    : healthState === "checking"
    ? "Checking…"
    : "Unknown";

  const modelStatus =
    typeof healthData?.model_loaded === "boolean"
      ? healthData.model_loaded
        ? "Loaded"
        : "Not loaded"
      : "Unavailable";

  const detectorStatus =
    typeof healthData?.face_detector_initialized === "boolean"
      ? healthData.face_detector_initialized
        ? "Initialized"
        : "Not initialized"
      : "Unavailable";

  const device = healthData?.device ? String(healthData.device).toUpperCase() : "Unavailable";

  const detectionRoute =
    typeof healthData?.detection_endpoint_registered === "boolean"
      ? healthData.detection_endpoint_registered
        ? "Registered"
        : "Missing"
      : "Unavailable";

  const inferenceReady =
    typeof healthData?.inference_enabled === "boolean"
      ? healthData.inference_enabled
        ? "Yes (reported ready)"
        : "No"
      : "Unavailable";

  const configLoaded =
    typeof healthData?.config_loaded === "boolean"
      ? healthData.config_loaded
        ? "Loaded"
        : "Not loaded"
      : "Unavailable";

  const cards = [
    { label: "Backend Connectivity", value: connectivity },
    { label: "API Status", value: apiStatus },
    { label: "EfficientNet-B0", value: modelStatus },
    { label: "YuNet Face Detector", value: detectorStatus },
    { label: "Inference Device", value: device },
    { label: "Detection Route", value: detectionRoute },
    { label: "Inference Enabled", value: inferenceReady },
    { label: "Model Config", value: configLoaded },
    {
      label: "Last Successful Check",
      value: lastSuccessAt ? formatDateTime(lastSuccessAt) : "None yet",
    },
  ];

  const warnings = Array.isArray(healthData?.warnings) ? healthData.warnings.filter(Boolean) : [];
  if (healthData?.model_status?.error) {
    warnings.push(`Model: ${healthData.model_status.error}`);
  }
  if (healthData?.face_detector_status?.error) {
    warnings.push(`Detector: ${healthData.face_detector_status.error}`);
  }

  return {
    connectivity,
    cards,
    warnings,
    error: healthError || null,
    phase: healthData?.phase || null,
    modality: healthData?.modality || null,
    lastCheckedText: lastCheckedAt ? formatDateTime(lastCheckedAt) : "Not checked yet",
    modelMeta: healthData?.model_status || null,
  };
}
