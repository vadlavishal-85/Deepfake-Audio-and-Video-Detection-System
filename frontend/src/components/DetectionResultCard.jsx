import { ShieldIcon } from "./Icons.jsx";

export default function DetectionResultCard() {
  return (
    <section className="card result-card" aria-label="Detection result">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <ShieldIcon size={18} />
          </span>
          <h2 className="card__title">Detection Result</h2>
        </div>
        <span className="placeholder-badge">Placeholder</span>
      </div>

      <div className="result-body">
        <div className="result-summary">
          <div className="verdict-banner verdict-banner--neutral">
            <span className="verdict-banner__eyebrow">REAL / FAKE Verdict</span>
            <strong className="verdict-banner__label">Awaiting Analysis</strong>
            <span className="verdict-banner__desc">
              No backend inference has been executed in Phase 10.
            </span>
          </div>

          <div className="probability-list">
            <div className="probability-row">
              <div className="probability-row__head">
                <span className="probability-row__label probability-row__label--fake">
                  Fake Probability
                </span>
                <span className="probability-row__value">—</span>
              </div>
              <div className="probability-bar" aria-label="Fake probability placeholder">
                <div className="probability-bar__fill probability-bar__fill--fake" style={{ width: "0%" }} />
              </div>
            </div>

            <div className="probability-row">
              <div className="probability-row__head">
                <span className="probability-row__label probability-row__label--real">
                  Real Probability
                </span>
                <span className="probability-row__value">—</span>
              </div>
              <div className="probability-bar" aria-label="Real probability placeholder">
                <div className="probability-bar__fill probability-bar__fill--real" style={{ width: "0%" }} />
              </div>
            </div>
          </div>
        </div>

        <div className="confidence-ring" aria-label="Confidence percentage placeholder">
          <svg viewBox="0 0 120 120" className="confidence-ring__svg">
            <circle
              cx="60"
              cy="60"
              r="50"
              fill="none"
              stroke="#EDE9FE"
              strokeWidth="10"
            />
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
          </svg>
          <div className="confidence-ring__content">
            <span className="confidence-ring__value">—%</span>
            <span className="confidence-ring__label">Confidence</span>
          </div>
        </div>
      </div>

      <p className="card__hint">
        Frozen threshold: <strong>0.70</strong> average REAL probability (configured in backend).
      </p>
    </section>
  );
}
