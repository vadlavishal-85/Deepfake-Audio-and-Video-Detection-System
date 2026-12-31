/**
 * UI-only placeholder metadata for Phase 10 (Frontend Foundation).
 *
 * IMPORTANT: None of these values represent real backend model predictions.
 * Actual detection, probabilities, frame crops, and heuristic suspicious
 * intervals will be connected from the FastAPI backend in a later phase.
 */

export const PIPELINE_STAGES = [
  { id: "check", label: "Video Check", status: "pending" },
  { id: "sample", label: "Frame Sampling", status: "pending" },
  { id: "face", label: "Face Detection", status: "pending" },
  { id: "infer", label: "AI Inference", status: "pending" },
  { id: "result", label: "Result", status: "pending" },
];

export const PLACEHOLDER_CAPABILITIES = [
  { id: "face", label: "Face Analysis" },
  { id: "frame", label: "Frame-level Detection" },
  { id: "video", label: "Video Classification" },
  { id: "interval", label: "Suspicious Interval Localization" },
];

export const PLACEHOLDER_TIMELINE_TICKS = [
  "00:00",
  "00:05",
  "00:10",
  "00:15",
  "00:20",
  "00:25",
  "00:30",
];

/**
 * Neutral wireframe slots demonstrating where heuristic suspicious intervals
 * will render once connected to the backend API.
 */
export const PLACEHOLDER_TIMELINE_SLOTS = [
  { id: "slot-1", leftPct: 18, widthPct: 20, label: "Estimated interval slot 1" },
  { id: "slot-2", leftPct: 58, widthPct: 22, label: "Estimated interval slot 2" },
];

/**
 * Placeholder frame cards — intentionally contain NO AI-generated faces and
 * NO fabricated model probabilities.
 */
export const PLACEHOLDER_FRAMES = [
  { id: "f1", timestamp: "00:00", variant: "neutral" },
  { id: "f2", timestamp: "00:03", variant: "real-preview" },
  { id: "f3", timestamp: "00:06", variant: "suspicious-preview" },
  { id: "f4", timestamp: "00:09", variant: "suspicious-preview" },
  { id: "f5", timestamp: "00:12", variant: "real-preview" },
  { id: "f6", timestamp: "00:15", variant: "neutral" },
  { id: "f7", timestamp: "00:18", variant: "suspicious-preview" },
  { id: "f8", timestamp: "00:21", variant: "real-preview" },
  { id: "f9", timestamp: "00:24", variant: "neutral" },
];

export const NAV_ITEMS = [
  { id: "new-analysis", label: "New Analysis" },
  { id: "history", label: "Analysis History" },
  { id: "reports", label: "Reports" },
  { id: "system-status", label: "System Status" },
  { id: "about", label: "About" },
];

export function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "--:--";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}
