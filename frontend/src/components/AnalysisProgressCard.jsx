import { CheckCircleIcon, LayersIcon } from "./Icons.jsx";
import { PIPELINE_STAGES } from "../data/placeholders.js";

/**
 * Honest analysis progress indicator.
 *
 * The backend uses a synchronous request/response detection endpoint (no live
 * stage streaming). We report genuine XHR upload progress while uploading,
 * mark Video Check complete once the backend validates the upload, show an
 * indeterminate processing bar during detection, and mark stages complete only
 * after the actual backend response returns.
 */
export default function AnalysisProgressCard({
  phase,
  uploadProgress,
  failedStage,
  errorMessage,
  aggregationStatus,
}) {
  const getStageState = (index) => {
    if (phase === "done") return "done";
    if (phase === "insufficient") {
      return index === 0 || index === 1 ? "done" : index === 4 ? "error" : "done";
    }
    if (phase === "error") {
      if (failedStage === "upload" && index === 0) return "error";
      if (failedStage === "detect") {
        if (index === 0) return "done";
        if (index >= 1 && index <= 3) return "error";
      }
      return "pending";
    }
    if (phase === "uploading") {
      return index === 0 ? "active" : "pending";
    }
    if (phase === "detecting") {
      if (index === 0) return "done";
      if (index >= 1 && index <= 3) return "active";
      return "pending";
    }
    return "pending";
  };

  const statusLabel =
    phase === "uploading"
      ? `Uploading ${uploadProgress}%`
      : phase === "detecting"
      ? "Processing…"
      : phase === "done"
      ? aggregationStatus === "partial"
        ? "Completed (Partial)"
        : "Completed"
      : phase === "insufficient"
      ? "Insufficient Data"
      : phase === "error"
      ? "Failed"
      : "Ready";

  const hintText =
    phase === "uploading"
      ? "Streaming MP4 to the FastAPI backend for OpenCV validation."
      : phase === "detecting"
      ? "Backend is sampling frames, running YuNet face detection, and executing EfficientNet-B0 inference on CPU (no live per-stage percentage is streamed)."
      : phase === "error"
      ? errorMessage || "Analysis failed. You can retry safely."
      : phase === "insufficient"
      ? "All sampled frames failed or lacked usable data; no label was invented."
      : phase === "done"
      ? "All pipeline steps completed on the FastAPI backend."
      : "Select an MP4 video and click Analyze Video to run the backend pipeline.";

  return (
    <section className="card progress-card" aria-label="Analysis progress">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <LayersIcon size={18} />
          </span>
          <h2 className="card__title">Analysis Pipeline</h2>
        </div>
        <span
          className={`progress-card__status ${
            phase === "error" || phase === "insufficient"
              ? "progress-card__status--error"
              : phase === "done"
              ? "progress-card__status--done"
              : ""
          }`}
        >
          {statusLabel}
        </span>
      </div>

      <div className="stepper" role="list" aria-label="Analysis stages">
        <div className="stepper__track" aria-hidden="true" />
        {PIPELINE_STAGES.map((stage, index) => {
          const state = getStageState(index);
          return (
            <div
              key={stage.id}
              className={`stepper__item stepper__item--${state}`}
              role="listitem"
            >
              <div className="stepper__node" aria-hidden="true">
                {state === "done" ? <CheckCircleIcon size={14} /> : index + 1}
              </div>
              <span className="stepper__label">{stage.label}</span>
            </div>
          );
        })}
      </div>

      {phase === "uploading" && (
        <div className="upload-bar" aria-label={`Upload progress ${uploadProgress}%`}>
          <div className="upload-bar__fill" style={{ width: `${uploadProgress}%` }} />
        </div>
      )}

      {phase === "detecting" && (
        <div className="upload-bar upload-bar--indeterminate" aria-label="Backend detection in progress">
          <div className="upload-bar__fill" />
        </div>
      )}

      <p className={`card__hint ${phase === "error" ? "card__hint--error" : ""}`}>
        {hintText}
      </p>
    </section>
  );
}
