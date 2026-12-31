import { AlertTriangleIcon, CheckCircleIcon, InfoIcon, PulseIcon } from "./Icons.jsx";
import { buildSystemStatusSummary } from "../utils/reports.js";

export default function SystemStatusView({
  healthData,
  healthState,
  healthError,
  lastSuccessAt,
  lastCheckedAt,
  onRefreshHealth,
  onBackToAnalysis,
}) {
  const status = buildSystemStatusSummary({
    healthState,
    healthData,
    healthError,
    lastSuccessAt,
    lastCheckedAt,
  });

  const isOnline = healthState === "ok";
  const isDegraded = healthState === "degraded";
  const isOffline = healthState === "offline";
  const isChecking = healthState === "checking";

  const bannerClass = isOnline
    ? "status-banner status-banner--online"
    : isDegraded
    ? "status-banner status-banner--warn"
    : isOffline
    ? "status-banner status-banner--offline"
    : "status-banner";

  return (
    <section className="card secondary-panel" aria-label="System status">
      <div className="panel-header">
        <div className="panel-header__left">
          <div className="panel-icon" aria-hidden="true">
            <PulseIcon size={22} />
          </div>
          <div>
            <h2 className="panel-title">System Status</h2>
            <p className="panel-subtitle">
              Live readiness reported by the FastAPI backend via <code>GET /health</code>.
            </p>
          </div>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={onRefreshHealth}
          disabled={isChecking}
        >
          {isChecking ? "Checking…" : "Refresh Status"}
        </button>
      </div>

      <div className={bannerClass} role="status">
        {isOnline ? (
          <CheckCircleIcon size={18} />
        ) : isOffline || isDegraded ? (
          <AlertTriangleIcon size={18} />
        ) : (
          <InfoIcon size={18} />
        )}
        <div className="status-banner__text">
          <strong>
            {isOnline
              ? "Backend Online & Ready"
              : isDegraded
              ? "Backend Reachable (Degraded)"
              : isOffline
              ? "Backend Offline / Unreachable"
              : "Checking Backend Connectivity…"}
          </strong>
          <span>
            {status.error
              ? status.error
              : status.phase
              ? `Reported backend phase: ${status.phase} · Modality: ${status.modality || "video-only"} · Last checked: ${status.lastCheckedText}`
              : `Last checked: ${status.lastCheckedText}`}
          </span>
        </div>
      </div>

      <div className="status-cards-grid">
        {status.cards.map((card) => (
          <div key={card.label} className="secondary-stat">
            <span className="secondary-stat__label">{card.label}</span>
            <strong className="secondary-stat__value">{card.value}</strong>
          </div>
        ))}
      </div>

      {status.warnings.length > 0 && (
        <div className="status-warnings">
          <h3 className="report-section__title">Backend Warnings</h3>
          <ul>
            {status.warnings.map((warning, idx) => (
              <li key={idx}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="inline-alert inline-alert--info">
        <InfoIcon size={15} />
        <span>
          Backend connectivity confirms the API responded to <code>GET /health</code> — it
          does not guarantee successful inference on every uploaded video. Hardware metrics
          (CPU/GPU/RAM usage, uptime) and live accuracy are not exposed by the backend and
          are intentionally omitted.
        </span>
      </div>

      <div className="panel-footer">
        <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
          Return to New Analysis
        </button>
      </div>
    </section>
  );
}
