import { AlertTriangleIcon, CheckCircleIcon, ShieldIcon } from "./Icons.jsx";

function formatProb(val) {
  return typeof val === "number" && Number.isFinite(val) ? val.toFixed(4) : "—";
}

function formatPct(val) {
  return typeof val === "number" && Number.isFinite(val)
    ? `${(val * 100).toFixed(2)}%`
    : "—%";
}

export default function DetectionResultCard({ detectionResult, isAnalyzing, phase }) {
  const hasStats = Boolean(detectionResult?.stats);
  const label = detectionResult?.predicted_label || null;
  const isFake = label === "FAKE";
  const isReal = label === "REAL";
  const isInsufficient =
    detectionResult &&
    (detectionResult.aggregation_status === "failed" ||
      detectionResult.aggregation_status === "insufficient_data");

  const fakeProb = hasStats ? detectionResult.stats.average_fake_probability : null;
  const realProb = hasStats ? detectionResult.stats.average_real_probability : null;
  const confidence =
    typeof detectionResult?.confidence === "number" ? detectionResult.confidence : null;
  const threshold =
    typeof detectionResult?.threshold === "number" ? detectionResult.threshold : 0.7;

  const circumference = 2 * Math.PI * 50;
  const ringOffset =
    confidence !== null ? circumference * (1 - Math.max(0, Math.min(1, confidence))) : circumference;
  const ringColor = isFake ? "#DC2626" : isReal ? "#16A34A" : "#C4B5FD";

  return (
    <section className="card result-card" aria-label="Detection result">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <ShieldIcon size={18} />
          </span>
          <h2 className="card__title">Detection Result</h2>
        </div>
        {detectionResult ? (
          <span
            className={`placeholder-badge ${
              detectionResult.aggregation_status === "partial"
                ? "badge--warn"
                : isInsufficient
                ? "badge--error"
                : ""
            }`}
          >
            {detectionResult.aggregation_status === "partial"
              ? "Partial Result"
              : isInsufficient
              ? "Unclassified"
              : "Backend Result"}
          </span>
        ) : (
          <span className="placeholder-badge">
            {isAnalyzing ? "Running…" : "Awaiting Input"}
          </span>
        )}
      </div>

      <div className="result-body">
        <div className="result-summary">
          <div
            className={`verdict-banner ${
              isFake
                ? "verdict-banner--fake"
                : isReal
                ? "verdict-banner--real"
                : isInsufficient
                ? "verdict-banner--warn"
                : "verdict-banner--neutral"
            }`}
          >
            <span className="verdict-banner__eyebrow">
              {isFake || isReal ? "Video-Level Verdict" : "REAL / FAKE Verdict"}
            </span>
            <strong className="verdict-banner__label">
              {isFake ? (
                <span className="verdict-inline">
                  <AlertTriangleIcon size={19} /> FAKE
                </span>
              ) : isReal ? (
                <span className="verdict-inline">
                  <CheckCircleIcon size={19} /> REAL
                </span>
              ) : isAnalyzing ? (
                phase === "uploading" ? "Uploading Video…" : "Analyzing Frames…"
              ) : isInsufficient ? (
                "Insufficient Usable Data"
              ) : (
                "Awaiting Analysis"
              )}
            </strong>
            <span className="verdict-banner__desc">
              {isFake
                ? "Average REAL probability fell below the frozen 0.70 threshold."
                : isReal
                ? "Average REAL probability met or exceeded the frozen 0.70 threshold."
                : isInsufficient
                ? `No label was produced (${detectionResult.summary?.failed_frames ?? 0} frame(s) failed).`
                : isAnalyzing
                ? "Waiting for the FastAPI detection response."
                : "Upload and analyze an MP4 video to compute real probabilities."}
            </span>
          </div>

          <div className="probability-list">
            <div className="probability-row">
              <div className="probability-row__head">
                <span className="probability-row__label probability-row__label--fake">
                  Fake Probability
                </span>
                <span className="probability-row__value">{formatProb(fakeProb)}</span>
              </div>
              <div className="probability-bar" aria-label="Fake probability">
                <div
                  className="probability-bar__fill probability-bar__fill--fake"
                  style={{ width: fakeProb !== null ? `${(fakeProb * 100).toFixed(2)}%` : "0%" }}
                />
              </div>
            </div>

            <div className="probability-row">
              <div className="probability-row__head">
                <span className="probability-row__label probability-row__label--real">
                  Real Probability
                </span>
                <span className="probability-row__value">{formatProb(realProb)}</span>
              </div>
              <div className="probability-bar" aria-label="Real probability">
                <div
                  className="probability-bar__fill probability-bar__fill--real"
                  style={{ width: realProb !== null ? `${(realProb * 100).toFixed(2)}%` : "0%" }}
                />
              </div>
            </div>
          </div>
        </div>

        <div className="confidence-ring" aria-label="Classification confidence">
          <svg viewBox="0 0 120 120" className="confidence-ring__svg">
            <circle cx="60" cy="60" r="50" fill="none" stroke="#EDE9FE" strokeWidth="10" />
            {confidence !== null ? (
              <circle
                cx="60"
                cy="60"
                r="50"
                fill="none"
                stroke={ringColor}
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray={circumference}
                strokeDashoffset={ringOffset}
                transform="rotate(-90 60 60)"
              />
            ) : (
              <circle
                cx="60"
                cy="60"
                r="50"
                fill="none"
                stroke="#C4B5FD"
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray="10 10"
                transform="rotate(-90 60 60)"
              />
            )}
          </svg>
          <div className="confidence-ring__content">
            <span className="confidence-ring__value">{formatPct(confidence)}</span>
            <span className="confidence-ring__label">Confidence</span>
          </div>
        </div>
      </div>

      <p className="card__hint">
        Frozen threshold: <strong>{threshold.toFixed(2)}</strong> average REAL probability
        (configured in backend).
      </p>
    </section>
  );
}
