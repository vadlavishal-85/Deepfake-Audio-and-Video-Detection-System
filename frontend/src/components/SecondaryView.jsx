import { ClockIcon, InfoIcon, PulseIcon, ReportIcon } from "./Icons.jsx";
import { formatDuration } from "../data/placeholders.js";

export default function SecondaryView({
  viewId,
  healthData,
  healthState,
  healthError,
  onRefreshHealth,
  historyItems,
  latestResult,
  onOpenHistoryItem,
  onBackToAnalysis,
}) {
  if (viewId === "system-status") {
    return (
      <section className="card secondary-card">
        <div className="secondary-card__icon" aria-hidden="true">
          <PulseIcon size={26} />
        </div>
        <h2 className="secondary-card__title">System Status</h2>
        <p className="secondary-card__copy">
          {healthError
            ? healthError
            : healthData
            ? `Live FastAPI backend status from GET /health (${healthData.phase}).`
            : "Checking live backend readiness…"}
        </p>

        <div className="secondary-grid">
          <div className="secondary-stat">
            <span className="secondary-stat__label">API Status</span>
            <strong className="secondary-stat__value">
              {healthState === "ok"
                ? "Online (OK)"
                : healthState === "degraded"
                ? "Degraded"
                : healthState === "offline"
                ? "Offline"
                : "Checking…"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">EfficientNet-B0</span>
            <strong className="secondary-stat__value">
              {healthData ? (healthData.model_loaded ? "Loaded" : "Not loaded") : "—"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">YuNet Detector</span>
            <strong className="secondary-stat__value">
              {healthData
                ? healthData.face_detector_initialized
                  ? "Initialized"
                  : "Not initialized"
                : "—"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">Device</span>
            <strong className="secondary-stat__value">
              {healthData?.device ? healthData.device.toUpperCase() : "—"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">Detection Route</span>
            <strong className="secondary-stat__value">
              {healthData ? (healthData.detection_endpoint_registered ? "Registered" : "Missing") : "—"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">Inference Ready</span>
            <strong className="secondary-stat__value">
              {healthData ? (healthData.inference_enabled ? "Yes" : "No") : "—"}
            </strong>
          </div>
        </div>

        <div className="secondary-actions">
          <button type="button" className="btn-secondary" onClick={onRefreshHealth}>
            Refresh Status
          </button>
          <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
            Return to New Analysis
          </button>
        </div>
      </section>
    );
  }

  if (viewId === "history") {
    return (
      <section className="card secondary-card">
        <div className="secondary-card__icon" aria-hidden="true">
          <ClockIcon size={26} />
        </div>
        <h2 className="secondary-card__title">Analysis History</h2>
        <p className="secondary-card__copy">
          {historyItems.length > 0
            ? "Completed analyses from the current browser session."
            : "No completed analyses in this session yet. Upload and analyze a video to record its result here."}
        </p>

        {historyItems.length > 0 && (
          <div className="history-list">
            {historyItems.map((entry) => (
              <button
                key={`${entry.videoId}-${entry.completedAt}`}
                type="button"
                className="history-item"
                onClick={() => onOpenHistoryItem(entry)}
              >
                <div className="history-item__main">
                  <strong>{entry.originalFilename}</strong>
                  <span>
                    {formatDuration(entry.result.video_metadata?.duration_seconds)} ·{" "}
                    {entry.result.estimated_suspicious_intervals.length} interval(s)
                  </span>
                </div>
                <span
                  className={`frame-pill ${
                    entry.result.predicted_label === "FAKE"
                      ? "frame-pill--suspicious"
                      : entry.result.predicted_label === "REAL"
                      ? "frame-pill--real"
                      : "frame-pill--neutral"
                  }`}
                >
                  {entry.result.predicted_label || "Unclassified"}
                </span>
              </button>
            ))}
          </div>
        )}

        <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
          Return to New Analysis
        </button>
      </section>
    );
  }

  if (viewId === "reports") {
    const handleDownloadJson = () => {
      if (!latestResult) return;
      const blob = new Blob([JSON.stringify(latestResult, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `realreel_report_${latestResult.video_id || "latest"}.json`;
      a.click();
      URL.revokeObjectURL(url);
    };

    return (
      <section className="card secondary-card">
        <div className="secondary-card__icon" aria-hidden="true">
          <ReportIcon size={26} />
        </div>
        <h2 className="secondary-card__title">Forensic Reports</h2>
        <p className="secondary-card__copy">
          {latestResult
            ? "Export the latest verified backend JSON result for documentation or review."
            : "Run a video analysis first to export its structured JSON detection report."}
        </p>

        <div className="secondary-grid">
          <div className="secondary-stat">
            <span className="secondary-stat__label">Latest Verdict</span>
            <strong className="secondary-stat__value">
              {latestResult?.predicted_label || "None"}
            </strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">Threshold</span>
            <strong className="secondary-stat__value">0.70 avg REAL</strong>
          </div>
          <div className="secondary-stat">
            <span className="secondary-stat__label">Intervals</span>
            <strong className="secondary-stat__value">
              {latestResult ? latestResult.estimated_suspicious_intervals.length : "—"}
            </strong>
          </div>
        </div>

        <div className="secondary-actions">
          {latestResult && (
            <button type="button" className="btn-secondary" onClick={handleDownloadJson}>
              Download JSON Report
            </button>
          )}
          <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
            Return to New Analysis
          </button>
        </div>
      </section>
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
          <strong className="secondary-stat__value">Phase 11 — API Integration</strong>
        </div>
      </div>

      <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
        Return to New Analysis
      </button>
    </section>
  );
}
