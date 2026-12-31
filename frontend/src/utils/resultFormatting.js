/**
 * Pure formatting and presentation helpers for REALREEL detection results.
 *
 * Strictly reads actual backend VideoPredictionResult fields. Never computes
 * alternative verdicts, never modifies the backend classification threshold,
 * and never invents missing probabilities, frames, or intervals.
 */

export const DEFAULT_FRAME_SUSPICIOUS_THRESHOLD = 0.7;

export function isFiniteNumber(val) {
  return typeof val === "number" && Number.isFinite(val);
}

export function formatTimestamp(seconds, { showTenths = false } = {}) {
  if (!isFiniteNumber(seconds) || seconds < 0) return "--:--";

  if (showTenths) {
    const totalTenths = Math.round(seconds * 10);
    const tenths = totalTenths % 10;
    const totalSeconds = Math.floor(totalTenths / 10);
    const hours = Math.floor(totalSeconds / 3600);
    const mins = Math.floor((totalSeconds % 3600) / 60);
    const secs = totalSeconds % 60;
    const base =
      hours > 0
        ? `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`
        : `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    return `${base}.${tenths}`;
  }

  const totalSeconds = Math.floor(seconds);
  const hours = Math.floor(totalSeconds / 3600);
  const mins = Math.floor((totalSeconds % 3600) / 60);
  const secs = totalSeconds % 60;
  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function shouldUseTenths(durationSeconds) {
  return isFiniteNumber(durationSeconds) && durationSeconds > 0 && durationSeconds < 6;
}

/**
 * Generates evenly spaced, deduplicated timeline tick labels so short clips
 * never produce overlapping or repeated labels (e.g., 00:00, 00:00, 00:01).
 */
export function buildTimelineTicks(durationSeconds, maxTicks = 6) {
  if (!isFiniteNumber(durationSeconds) || durationSeconds <= 0) {
    return [];
  }

  const showTenths = shouldUseTenths(durationSeconds);
  const desiredCount =
    durationSeconds < 1 ? 3 : durationSeconds < 4 ? Math.min(maxTicks, 5) : Math.max(2, maxTicks);

  const ticks = [];
  const seenLabels = new Set();

  for (let i = 0; i < desiredCount; i += 1) {
    const ratio = desiredCount === 1 ? 0 : i / (desiredCount - 1);
    const seconds = durationSeconds * ratio;
    const label = formatTimestamp(seconds, { showTenths });

    if (i === desiredCount - 1) {
      if (ticks.length > 0 && ticks[ticks.length - 1].label === label) {
        ticks[ticks.length - 1] = { ratio: 1, seconds: durationSeconds, label };
      } else {
        ticks.push({ ratio: 1, seconds: durationSeconds, label });
      }
      break;
    }

    if (!seenLabels.has(label)) {
      seenLabels.add(label);
      ticks.push({ ratio, seconds, label });
    }
  }

  return ticks;
}

export function formatProbability(val, digits = 4) {
  return isFiniteNumber(val) ? val.toFixed(digits) : "—";
}

export function formatPercent(val, digits = 2) {
  return isFiniteNumber(val) ? `${(val * 100).toFixed(digits)}%` : "—";
}

export function getAggregationMethodLabel(method) {
  if (!method) return null;
  if (method === "average_real_probability") return "Average REAL probability";
  return String(method).replace(/_/g, " ");
}

/**
 * Derives UI copy and tone for DetectionResultCard strictly from the backend
 * response and workflow phase. Never invents a verdict or frames confidence as
 * certainty.
 */
export function getVerdictPresentation(
  detectionResult,
  { isAnalyzing = false, phase = "idle", errorMessage = null } = {}
) {
  if (isAnalyzing) {
    return {
      variant: "loading",
      badge: "Running…",
      badgeVariant: "neutral",
      eyebrow: "Analysis In Progress",
      label: phase === "uploading" ? "Uploading Video…" : "Analyzing Frames…",
      description:
        phase === "uploading"
          ? "Sending your MP4 video to the FastAPI backend for validation."
          : "Waiting for frame sampling, YuNet face detection, and EfficientNet-B0 inference.",
    };
  }

  if (phase === "error" && !detectionResult) {
    return {
      variant: "error",
      badge: "Analysis Failed",
      badgeVariant: "error",
      eyebrow: "Request Error",
      label: "Analysis Failed",
      description:
        errorMessage ||
        "The backend could not complete this analysis. Please retry or check System Status.",
    };
  }

  if (!detectionResult) {
    return {
      variant: "neutral",
      badge: "Awaiting Input",
      badgeVariant: "neutral",
      eyebrow: "REAL / FAKE Verdict",
      label: "Awaiting Analysis",
      description:
        "Select an MP4 video and click Analyze Video to compute backend predictions.",
    };
  }

  const status = detectionResult.aggregation_status;
  const label = detectionResult.predicted_label;
  const threshold = isFiniteNumber(detectionResult.threshold)
    ? detectionResult.threshold
    : DEFAULT_FRAME_SUSPICIOUS_THRESHOLD;
  const avgReal = isFiniteNumber(detectionResult.stats?.average_real_probability)
    ? detectionResult.stats.average_real_probability
    : null;
  const confidence = isFiniteNumber(detectionResult.confidence)
    ? detectionResult.confidence
    : null;
  const isPartial = status === "partial";
  const failedFrames = detectionResult.summary?.failed_frames ?? 0;

  if (status === "failed" || status === "insufficient_data" || !label) {
    return {
      variant: "warn",
      badge: "Unclassified",
      badgeVariant: "error",
      eyebrow: "Incomplete Result",
      label: "Insufficient Usable Data",
      description:
        detectionResult.error ||
        detectionResult.message ||
        `No REAL/FAKE classification was produced because ${failedFrames} sampled frame(s) could not be analyzed.`,
    };
  }

  if (label === "FAKE") {
    const scorePart =
      avgReal !== null
        ? `average REAL probability (${avgReal.toFixed(4)}) fell below the frozen ${threshold.toFixed(2)} threshold`
        : `the backend classified it below the frozen ${threshold.toFixed(2)} REAL threshold`;
    const confPart =
      confidence !== null
        ? ` Model confidence (${(confidence * 100).toFixed(2)}%) reflects the predicted class probability, not certainty.`
        : "";
    return {
      variant: "fake",
      badge: isPartial ? "Partial Result" : "Backend Result",
      badgeVariant: isPartial ? "warn" : "neutral",
      eyebrow: "Video-Level Verdict",
      label: "FAKE",
      description: `Flagged as likely manipulated or AI-generated: ${scorePart}.${confPart}`,
    };
  }

  if (label === "REAL") {
    const scorePart =
      avgReal !== null
        ? `average REAL probability (${avgReal.toFixed(4)}) met or exceeded the frozen ${threshold.toFixed(2)} threshold`
        : `the backend classified it at or above the frozen ${threshold.toFixed(2)} REAL threshold`;
    const confPart =
      confidence !== null
        ? ` Model confidence (${(confidence * 100).toFixed(2)}%) reflects the predicted class probability, not certainty.`
        : "";
    return {
      variant: "real",
      badge: isPartial ? "Partial Result" : "Backend Result",
      badgeVariant: isPartial ? "warn" : "neutral",
      eyebrow: "Video-Level Verdict",
      label: "REAL",
      description: `No strong video-level manipulation signal detected: ${scorePart}.${confPart}`,
    };
  }

  return {
    variant: "warn",
    badge: "Incomplete Response",
    badgeVariant: "warn",
    eyebrow: "Unexpected Status",
    label: "Unavailable",
    description:
      detectionResult.message ||
      "The backend returned an incomplete classification payload.",
  };
}

/**
 * Normalizes a backend FrameInferenceResult for metadata-only evidence display.
 * Never fabricates probabilities, face detections, or thumbnail images.
 */
export function normalizeEvidenceFrame(
  frame,
  suspiciousThreshold = DEFAULT_FRAME_SUSPICIOUS_THRESHOLD
) {
  if (!frame || typeof frame !== "object") return null;

  const failed = frame.inference_status !== "success";
  const fakeProbability = isFiniteNumber(frame.fake_probability) ? frame.fake_probability : null;
  const realProbability = isFiniteNumber(frame.real_probability) ? frame.real_probability : null;
  const confidence = isFiniteNumber(frame.confidence) ? frame.confidence : null;
  const predictedLabel =
    frame.predicted_label === "FAKE" || frame.predicted_label === "REAL"
      ? frame.predicted_label
      : null;

  const hasValidScore = !failed && fakeProbability !== null;
  const isSuspicious = hasValidScore ? fakeProbability >= suspiciousThreshold : false;
  const hasFaceDetected = typeof frame.face_detected === "boolean" ? frame.face_detected : null;

  let sourceLabel = "Source unavailable";
  if (frame.input_source === "face_crop") {
    sourceLabel = "Face crop";
  } else if (frame.input_source === "full_frame_fallback") {
    sourceLabel = "Full-frame fallback";
  }

  return {
    frameIndex: isFiniteNumber(frame.frame_index) ? frame.frame_index : null,
    timestampSeconds: isFiniteNumber(frame.timestamp_seconds) ? frame.timestamp_seconds : null,
    failed,
    fakeProbability,
    realProbability,
    confidence,
    predictedLabel,
    isSuspicious,
    hasFaceDetected,
    inputSource: frame.input_source || null,
    sourceLabel,
    error: typeof frame.error === "string" && frame.error.trim() ? frame.error.trim() : null,
  };
}

/**
 * Builds Video Details rows containing only fields that are actually available
 * from the backend metadata/summary or local file preview.
 */
export function buildVideoDetailRows({
  videoFile = null,
  duration = 0,
  dimensions = null,
  uploadResult = null,
  detectionResult = null,
} = {}) {
  const meta = detectionResult?.video_metadata || uploadResult?.metadata || null;
  const summary = detectionResult?.summary || null;
  const rows = [];

  const fileName =
    uploadResult?.original_filename ||
    detectionResult?.filename ||
    videoFile?.name ||
    null;
  if (fileName) {
    rows.push({ label: "File Name", value: fileName });
  }

  const resolvedDuration = isFiniteNumber(meta?.duration_seconds)
    ? meta.duration_seconds
    : isFiniteNumber(duration) && duration > 0
    ? duration
    : null;
  if (resolvedDuration !== null) {
    rows.push({
      label: "Duration",
      value: formatTimestamp(resolvedDuration, { showTenths: shouldUseTenths(resolvedDuration) }),
    });
  }

  let resolution = null;
  if (
    typeof meta?.resolution === "string" &&
    meta.resolution.trim() &&
    meta.resolution.trim() !== "0x0"
  ) {
    resolution = meta.resolution.trim().replace("x", " × ");
  } else if (
    isFiniteNumber(meta?.width) &&
    meta.width > 0 &&
    isFiniteNumber(meta?.height) &&
    meta.height > 0
  ) {
    resolution = `${meta.width} × ${meta.height}`;
  } else if (
    isFiniteNumber(dimensions?.width) &&
    dimensions.width > 0 &&
    isFiniteNumber(dimensions?.height) &&
    dimensions.height > 0
  ) {
    resolution = `${dimensions.width} × ${dimensions.height}`;
  }
  if (resolution) {
    rows.push({ label: "Resolution", value: resolution });
  }

  if (isFiniteNumber(meta?.fps) && meta.fps > 0) {
    rows.push({ label: "Frame Rate", value: `${meta.fps.toFixed(2)} FPS` });
  }

  if (typeof meta?.codec === "string" && meta.codec.trim()) {
    rows.push({ label: "Codec", value: meta.codec.trim().toUpperCase() });
  }

  if (isFiniteNumber(meta?.total_frames) && meta.total_frames > 0) {
    rows.push({ label: "Total Frames", value: meta.total_frames.toLocaleString() });
  }

  if (summary && isFiniteNumber(summary.total_sampled_frames)) {
    rows.push({ label: "Sampled Frames", value: String(summary.total_sampled_frames) });
  }

  if (summary && isFiniteNumber(summary.successful_frames)) {
    const failedCount = isFiniteNumber(summary.failed_frames) ? summary.failed_frames : 0;
    const processedText =
      failedCount > 0
        ? `${summary.successful_frames} (${failedCount} failed)`
        : String(summary.successful_frames);
    rows.push({ label: "Successfully Processed", value: processedText });
  }

  if (
    summary &&
    (isFiniteNumber(summary.successful_face_crop_frames) ||
      isFiniteNumber(summary.successful_fallback_frames))
  ) {
    const crops = isFiniteNumber(summary.successful_face_crop_frames)
      ? summary.successful_face_crop_frames
      : 0;
    const fallbacks = isFiniteNumber(summary.successful_fallback_frames)
      ? summary.successful_fallback_frames
      : 0;
    rows.push({
      label: "Face Crop / Fallback",
      value: `${crops} / ${fallbacks}`,
    });
  }

  return {
    rows,
    hasBackendMetadata: Boolean(meta),
    hasSummary: Boolean(summary),
  };
}
