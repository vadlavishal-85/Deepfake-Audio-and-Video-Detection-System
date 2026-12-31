import { AlertTriangleIcon, CheckCircleIcon, ShieldIcon } from "./Icons.jsx";
import {
  DEFAULT_FRAME_SUSPICIOUS_THRESHOLD,
  formatPercent,
  formatProbability,
  getAggregationMethodLabel,
  getVerdictPresentation,
  isFiniteNumber,
} from "../utils/resultFormatting.js";

export default function DetectionResultCard({
  detectionResult,
  isAnalyzing,
  phase,
  errorMessage = null,
}) {
  const verdict = getVerdictPresentation(detectionResult, {
    isAnalyzing,
    phase,
    errorMessage,
  });

  const stats = detectionResult?.stats || null;
  const summary = detectionResult?.summary || null;
  const isFake = verdict.variant === "fake";
  const isReal = verdict.variant === "real";
  const isPartial = detectionResult?.aggregation_status === "partial";

  const fakeProb = isFiniteNumber(stats?.average_fake_probability)
    ? stats.average_fake_probability
    : null;
  const realProb = isFiniteNumber(stats?.average_real_probability)
    ? stats.average_real_probability
    : null;
  const minReal = isFiniteNumber(stats?.min_real_probability)
    ? stats.min_real_probability
    : null;
  const maxReal = isFiniteNumber(stats?.max_real_probability)
    ? stats.max_real_probability
    : null;
  const confidence = isFiniteNumber(detectionResult?.confidence)
    ? detectionResult.confidence
    : null;
  const threshold = isFiniteNumber(detectionResult?.threshold)
    ? detectionResult.threshold
    : DEFAULT_FRAME_SUSPICIOUS_THRESHOLD;
  const aggregationLabel = getAggregationMethodLabel(detectionResult?.aggregation_method);
  const failedErrors = Array.isArray(detectionResult?.failed_errors)
    ? detectionResult.failed_errors
    : [];

  const circumference = 2 * Math.PI * 50;
  const ringOffset =
    confidence !== null
      ? circumference * (1 - Math.max(0, Math.min(1, confidence)))
      : circumference;
  const ringColor = isFake ? "#DC2626" : isReal ? "#16A34A" : "#C4B5FD";

  const badgeClass =
    verdict.badgeVariant === "warn"
      ? "placeholder-badge badge--warn"
      : verdict.badgeVariant === "error"
      ? "placeholder-badge badge--error"
      : "placeholder-badge";

  const bannerClass =
    verdict.variant === "fake"
      ? "verdict-banner verdict-banner--fake"
      : verdict.variant === "real"
      ? "verdict-banner verdict-banner--real"
      : verdict.variant === "warn"
      ? "verdict-banner verdict-banner--warn"
      : verdict.variant === "error"
      ? "verdict-banner verdict-banner--error"
      : "verdict-banner verdict-banner--neutral";

  return (
    <section className="card result-card" aria-label="Detection result">
      <div className="card__header card__header--wrap">
        <div className="card__title-group">
          <span className="card__icon">
            <ShieldIcon size={18} />
          </span>
          <h2 className="card__title">Detection Result</h2>
        </div>
        <span className={badgeClass}>{verdict.badge}</span>
      </div>

      <div className="result-body">
        <div className="result-summary">
          <div className={bannerClass} role={verdict.variant === "error" ? "alert" : undefined}>
            <span className="verdict-banner__eyebrow">{verdict.eyebrow}</span>
            <strong className="verdict-banner__label">
              {isFake ? (
                <span className="verdict-inline">
                  <AlertTriangleIcon size={19} /> {verdict.label}
                </span>
              ) : isReal ? (
                <span className="verdict-inline">
                  <CheckCircleIcon size={19} /> {verdict.label}
                </span>
              ) : (
                verdict.label
              )}
            </strong>
            <span className="verdict-banner__desc">{verdict.description}</span>
          </div>

          <div className="probability-list">
            <div className="probability-row">
              <div className="probability-row__head">
                <span className="probability-row__label probability-row__label--fake">
                  Fake Probability
                </span>
                <span className="probability-row__value">
                  {fakeProb !== null
                    ? `${formatPercent(fakeProb)} (${formatProbability(fakeProb)})`
                    : "—"}
                </span>
              </div>
              <div
                className="probability-bar"
                role="progressbar"
                aria-label="Fake probability"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={fakeProb !== null ? Math.round(fakeProb * 100) : 0}
              >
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
                <span className="probability-row__value">
                  {realProb !== null
                    ? `${formatPercent(realProb)} (${formatProbability(realProb)})`
                    : "—"}
                </span>
              </div>
              <div
                className="probability-bar"
                role="progressbar"
                aria-label="Real probability"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={realProb !== null ? Math.round(realProb * 100) : 0}
              >
                <div
                  className="probability-bar__fill probability-bar__fill--real"
                  style={{ width: realProb !== null ? `${(realProb * 100).toFixed(2)}%` : "0%" }}
                />
              </div>
            </div>
          </div>
        </div>

        <div
          className="confidence-ring"
          aria-label="Predicted class probability (model confidence, not certainty)"
          title="Predicted class probability returned by the backend (not certainty)"
        >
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
            <span className="confidence-ring__value">
              {confidence !== null ? formatPercent(confidence) : "—%"}
            </span>
            <span className="confidence-ring__label">Confidence</span>
            <span className="confidence-ring__sublabel">Class prob.</span>
          </div>
        </div>
      </div>

      {detectionResult && (stats || aggregationLabel) && (
        <div className="result-stats-strip">
          {aggregationLabel && (
            <div className="result-stat">
              <span className="result-stat__label">Aggregation</span>
              <span className="result-stat__value">{aggregationLabel}</span>
            </div>
          )}
          <div className="result-stat">
            <span className="result-stat__label">Threshold (REAL)</span>
            <span className="result-stat__value">{threshold.toFixed(2)}</span>
          </div>
          {minReal !== null && maxReal !== null && (
            <div className="result-stat">
              <span className="result-stat__label">Frame REAL Range</span>
              <span className="result-stat__value">
                {formatProbability(minReal, 2)} – {formatProbability(maxReal, 2)}
              </span>
            </div>
          )}
          {summary && isFiniteNumber(summary.successful_frames) && (
            <div className="result-stat">
              <span className="result-stat__label">Frames Scored</span>
              <span className="result-stat__value">
                {summary.successful_frames} / {summary.total_sampled_frames}
              </span>
            </div>
          )}
        </div>
      )}

      {isPartial && summary && (
        <div className="inline-alert inline-alert--warn">
          <AlertTriangleIcon size={15} />
          <span>
            Partial result: {summary.failed_frames} sampled frame(s) failed and were excluded from
            averaging
            {failedErrors.length > 0
              ? ` (frame${failedErrors.length === 1 ? "" : "s"} ${failedErrors
                  .slice(0, 5)
                  .map((item) => `#${item.frame_index}`)
                  .join(", ")}${failedErrors.length > 5 ? "…" : ""})`
              : ""}
            .
          </span>
        </div>
      )}

      <p className="card__hint">
        Frozen backend threshold: <strong>{threshold.toFixed(2)}</strong> average REAL probability.
        Confidence represents predicted class probability, not certainty.
      </p>
    </section>
  );
}
