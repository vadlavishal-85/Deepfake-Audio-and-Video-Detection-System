import { useRef } from "react";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  FaceScanIcon,
  ImageIcon,
} from "./Icons.jsx";
import {
  DEFAULT_FRAME_SUSPICIOUS_THRESHOLD,
  formatPercent,
  formatTimestamp,
  normalizeEvidenceFrame,
  shouldUseTenths,
} from "../utils/resultFormatting.js";

export default function FrameEvidenceCard({
  detectionResult,
  phase = "idle",
  suspiciousThreshold = DEFAULT_FRAME_SUSPICIOUS_THRESHOLD,
  hasVideo,
  onSeekSeconds,
}) {
  const scrollerRef = useRef(null);
  const rawFrames = Array.isArray(detectionResult?.frames) ? detectionResult.frames : [];
  const frames = rawFrames
    .map((frame) => normalizeEvidenceFrame(frame, suspiciousThreshold))
    .filter(Boolean);
  const hasRealFrames = frames.length > 0;
  const isFailed = phase === "error" && !detectionResult;
  const hasAnalysis = Boolean(detectionResult);

  const durationSeconds = detectionResult?.video_metadata?.duration_seconds;
  const maxFrameTs = frames.reduce(
    (max, f) => (f.timestampSeconds !== null && f.timestampSeconds > max ? f.timestampSeconds : max),
    0
  );
  const useTenths = shouldUseTenths(durationSeconds || maxFrameTs);

  const summary = detectionResult?.summary || null;
  const badgeText = isFailed
    ? "Unavailable"
    : hasRealFrames
    ? `${frames.length} Sampled Frame${frames.length === 1 ? "" : "s"}`
    : hasAnalysis
    ? "No Frames Returned"
    : "Awaiting Analysis";

  const scrollByAmount = (delta) => {
    scrollerRef.current?.scrollBy({ left: delta, behavior: "smooth" });
  };

  return (
    <section className="card evidence-card" aria-label="Frame evidence">
      <div className="card__header card__header--wrap">
        <div className="card__title-group">
          <span className="card__icon">
            <ImageIcon size={18} />
          </span>
          <h2 className="card__title">Frame Evidence</h2>
          <span className="card__subtitle">(Metadata Records)</span>
        </div>

        <div className="evidence-header-badges">
          {summary && hasRealFrames && (
            <span className="evidence-summary-text">
              {summary.successful_face_crop_frames ?? 0} face crop ·{" "}
              {summary.successful_fallback_frames ?? 0} full-frame
              {summary.failed_frames > 0 ? ` · ${summary.failed_frames} failed` : ""}
            </span>
          )}
          <span className="placeholder-badge">{badgeText}</span>
        </div>
      </div>

      {hasRealFrames ? (
        <div className="carousel">
          <button
            type="button"
            className="carousel__btn"
            onClick={() => scrollByAmount(-300)}
            aria-label="Scroll frames left"
          >
            <ChevronLeftIcon size={18} />
          </button>

          <div ref={scrollerRef} className="carousel__track" role="list" aria-label="Sampled frame metadata">
            {frames.map((frame, idx) => {
              const isFakeLabel = frame.predictedLabel === "FAKE";
              const isRealLabel = frame.predictedLabel === "REAL";
              const toneClass = frame.failed
                ? "evidence-tile--failed"
                : frame.isSuspicious || isFakeLabel
                ? "evidence-tile--suspicious"
                : isRealLabel
                ? "evidence-tile--real"
                : "";

              const tsText =
                frame.timestampSeconds !== null
                  ? formatTimestamp(frame.timestampSeconds, { showTenths: useTenths })
                  : "--:--";
              const canSeek = hasVideo && frame.timestampSeconds !== null;
              const barPct =
                frame.fakeProbability !== null
                  ? Math.max(0, Math.min(100, frame.fakeProbability * 100))
                  : null;

              const tooltipParts = [
                frame.frameIndex !== null ? `Frame #${frame.frameIndex}` : `Sample ${idx + 1}`,
                tsText !== "--:--" ? `at ${tsText}` : null,
                frame.sourceLabel,
                frame.failed
                  ? `failed: ${frame.error || "inference error"}`
                  : frame.fakeProbability !== null
                  ? `fake ${formatPercent(frame.fakeProbability, 1)}`
                  : null,
              ].filter(Boolean);

              return (
                <button
                  key={`${frame.frameIndex ?? idx}-${frame.timestampSeconds ?? idx}`}
                  type="button"
                  role="listitem"
                  className={`evidence-tile ${toneClass}`}
                  disabled={!canSeek}
                  onClick={() => canSeek && onSeekSeconds(frame.timestampSeconds)}
                  title={tooltipParts.join(" · ")}
                >
                  <div className="evidence-tile__top">
                    <span className="evidence-tile__index">
                      {frame.frameIndex !== null ? `#${frame.frameIndex}` : `F${idx + 1}`}
                    </span>
                    <span className="evidence-tile__ts">{tsText}</span>
                  </div>

                  <div className="evidence-tile__preview-note">
                    <ImageIcon size={13} />
                    <span>Preview unavailable</span>
                  </div>

                  <div className="evidence-tile__source">
                    <FaceScanIcon size={12} />
                    <span>{frame.sourceLabel}</span>
                  </div>

                  {frame.failed ? (
                    <div className="evidence-tile__error" title={frame.error || "Inference failed"}>
                      <span className="frame-pill frame-pill--error">Failed</span>
                      <span className="evidence-tile__error-text">
                        {frame.error || "Frame could not be scored"}
                      </span>
                    </div>
                  ) : (
                    <>
                      <div className="evidence-tile__score-row">
                        <span className="evidence-tile__score-label">Fake</span>
                        <span className="evidence-tile__score-val">
                          {frame.fakeProbability !== null
                            ? formatPercent(frame.fakeProbability, 1)
                            : "—"}
                        </span>
                      </div>
                      {barPct !== null && (
                        <div className="evidence-mini-bar" aria-hidden="true">
                          <div
                            className={`evidence-mini-bar__fill ${
                              frame.isSuspicious ? "evidence-mini-bar__fill--fake" : "evidence-mini-bar__fill--real"
                            }`}
                            style={{ width: `${barPct.toFixed(1)}%` }}
                          />
                        </div>
                      )}
                      <div className="evidence-tile__score-row evidence-tile__score-row--muted">
                        <span className="evidence-tile__score-label">Real</span>
                        <span className="evidence-tile__score-val">
                          {frame.realProbability !== null
                            ? formatPercent(frame.realProbability, 1)
                            : "—"}
                        </span>
                      </div>

                      <div className="evidence-tile__status">
                        {frame.isSuspicious ? (
                          <span className="frame-pill frame-pill--suspicious">
                            <AlertTriangleIcon size={11} />
                            {frame.predictedLabel ? `${frame.predictedLabel} · Flagged` : "Suspicious"}
                          </span>
                        ) : isFakeLabel ? (
                          <span className="frame-pill frame-pill--fake-soft">
                            FAKE
                          </span>
                        ) : isRealLabel ? (
                          <span className="frame-pill frame-pill--real">
                            <CheckCircleIcon size={11} />
                            REAL
                          </span>
                        ) : (
                          <span className="frame-pill frame-pill--neutral">No label</span>
                        )}
                      </div>
                    </>
                  )}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            className="carousel__btn"
            onClick={() => scrollByAmount(300)}
            aria-label="Scroll frames right"
          >
            <ChevronRightIcon size={18} />
          </button>
        </div>
      ) : isFailed ? (
        <div className="empty-inline empty-inline--error">
          Frame evidence is unavailable because the analysis did not complete. Retry the
          analysis to retrieve backend frame scores.
        </div>
      ) : hasAnalysis ? (
        <div className="empty-inline">
          No frame-level evidence records were returned in the backend response.
        </div>
      ) : (
        <div className="empty-inline">
          No analyzed frames yet. Sampled frame timestamps, predictions, probabilities, and
          face-detection status will appear here after detection completes.
        </div>
      )}

      <p className="card__hint">
        Image thumbnails are not returned by the FastAPI JSON endpoint. Cards display
        verified backend frame metadata only — no synthetic or placeholder thumbnails are
        shown.
      </p>
    </section>
  );
}
