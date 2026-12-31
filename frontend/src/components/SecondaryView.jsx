import { InfoIcon } from "./Icons.jsx";
import HistoryView from "./HistoryView.jsx";
import ReportsView from "./ReportsView.jsx";
import SystemStatusView from "./SystemStatusView.jsx";

export default function SecondaryView({
  viewId,
  healthData,
  healthState,
  healthError,
  lastSuccessAt,
  lastCheckedAt,
  onRefreshHealth,
  historyItems,
  currentReportEntry,
  onOpenHistoryItem,
  onBackToAnalysis,
}) {
  if (viewId === "system-status") {
    return (
      <SystemStatusView
        healthData={healthData}
        healthState={healthState}
        healthError={healthError}
        lastSuccessAt={lastSuccessAt}
        lastCheckedAt={lastCheckedAt}
        onRefreshHealth={onRefreshHealth}
        onBackToAnalysis={onBackToAnalysis}
      />
    );
  }

  if (viewId === "history") {
    return (
      <HistoryView
        historyItems={historyItems}
        onOpenHistoryItem={onOpenHistoryItem}
        onBackToAnalysis={onBackToAnalysis}
      />
    );
  }

  if (viewId === "reports") {
    return (
      <ReportsView
        historyItems={historyItems}
        selectedEntry={currentReportEntry}
        onBackToAnalysis={onBackToAnalysis}
      />
    );
  }

  return (
    <section className="card secondary-card">
      <div className="secondary-card__icon" aria-hidden="true">
        <InfoIcon size={26} />
      </div>
      <h2 className="secondary-card__title">About REALREEL</h2>
      <p className="secondary-card__copy">
        REALREEL is a video-only deepfake detection and suspicious segment estimation
        system. It does not perform audio analysis, audio-video fusion, or lip-sync
        detection.
      </p>

      <div className="secondary-grid">
        <div className="secondary-stat">
          <span className="secondary-stat__label">Frame Sampling</span>
          <strong className="secondary-stat__value">10 frames (uniform)</strong>
        </div>
        <div className="secondary-stat">
          <span className="secondary-stat__label">Localization</span>
          <strong className="secondary-stat__value">Heuristic interval grouping</strong>
        </div>
        <div className="secondary-stat">
          <span className="secondary-stat__label">Frontend Phase</span>
          <strong className="secondary-stat__value">Phase 13 — History, Reports &amp; Status</strong>
        </div>
      </div>

      <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
        Return to New Analysis
      </button>
    </section>
  );
}
