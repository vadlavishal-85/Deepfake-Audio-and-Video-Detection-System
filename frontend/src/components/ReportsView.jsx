import { useEffect, useMemo, useState } from "react";
import { AlertTriangleIcon, CheckCircleIcon, InfoIcon, ReportIcon } from "./Icons.jsx";
import {
  buildReportFilename,
  buildReportPayload,
  formatDateTime,
  getHistoryEntryStatus,
} from "../utils/reports.js";
import {
  formatPercent,
  formatProbability,
  formatTimestamp,
  isFiniteNumber,
  shouldUseTenths,
} from "../utils/resultFormatting.js";

export default function ReportsView({
  historyItems,
  selectedEntry: initialEntry,
  onBackToAnalysis,
}) {
  const selectableEntries = useMemo(() => {
    if (historyItems.length > 0) return historyItems;
    return initialEntry ? [initialEntry] : [];
  }, [historyItems, initialEntry]);

  const [selectedId, setSelectedId] = useState(
    () => selectableEntries[0]?.id || selectableEntries[0]?.videoId || ""
  );

  useEffect(() => {
    if (!selectableEntries.length) {
      setSelectedId("");
      return;
    }
    const stillExists = selectableEntries.some(
      (item) => (item.id || item.videoId) === selectedId
    );
    if (!stillExists) {
      setSelectedId(selectableEntries[0].id || selectableEntries[0].videoId || "");
    }
  }, [selectableEntries, selectedId]);

  const activeEntry = useMemo(() => {
    if (!selectableEntries.length) return null;
    return (
      selectableEntries.find((item) => (item.id || item.videoId) === selectedId) ||
      selectableEntries[0]
    );
  }, [selectableEntries, selectedId]);

  const report = useMemo(() => buildReportPayload(activeEntry), [activeEntry]);
  const filename = useMemo(() => buildReportFilename(activeEntry), [activeEntry]);

  const handleDownloadJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const entryStatus = getHistoryEntryStatus(activeEntry);
  const verdictLabel = report?.verdict?.predicted_label || null;
  const durationSec = report?.video_metadata?.duration_seconds;
  const useTenths = shouldUseTenths(durationSec);

  return (
    <section className="card secondary-panel" aria-label="Analysis reports">
      <div className="panel-header">
        <div className="panel-header__left">
          <div className="panel-icon" aria-hidden="true">
            <ReportIcon size={22} />
          </div>
          <div>
            <h2 className="panel-title">Analysis Reports</h2>
            <p className="panel-subtitle">
              Structured JSON summaries generated strictly from actual backend results.
            </p>
          </div>
        </div>
        {report && (
          <button type="button" className="btn-secondary" onClick={handleDownloadJson}>
            Download JSON Report
          </button>
        )}
      </div>

      <div className="inline-alert inline-alert--info">
        <InfoIcon size={15} />
        <span>
          Reports reflect automated video-only model predictions and heuristic interval
          estimates. They are <strong>not</strong> certified forensic reports and do not
          guarantee authenticity or manipulation.
        </span>
      </div>

      {!report ? (
        <div className="empty-inline">
          No analysis results available to export yet. Upload and analyze an MP4 video from
          New Analysis to generate a structured JSON report.
        </div>
      ) : (
        <>
          {selectableEntries.length > 1 && (
            <div className="report-selector-row">
              <label htmlFor="report-entry-select" className="report-selector__label">
                Select analysis run:
              </label>
              <select
                id="report-entry-select"
                className="report-selector__select"
                value={activeEntry?.id || activeEntry?.videoId || ""}
                onChange={(e) => setSelectedId(e.target.value)}
              >
                {selectableEntries.map((item) => {
                  const key = item.id || item.videoId;
                  const lbl = item.result?.predicted_label || getHistoryEntryStatus(item).toUpperCase();
                  return (
                    <option key={key} value={key}>
                      {item.originalFilename} — {lbl} ({formatDateTime(item.completedAt)})
                    </option>
                  );
                })}
              </select>
            </div>
          )}

          <div className="report-grid">
            <div className="report-section">
              <h3 className="report-section__title">Summary & Verdict</h3>
              <dl className="details-list">
                <div className="details-row">
                  <dt className="details-row__label">File Name</dt>
                  <dd className="details-row__value">{report.original_filename || "Unavailable"}</dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Processing Status</dt>
                  <dd className="details-row__value">{report.processing_status}</dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Verdict</dt>
                  <dd className="details-row__value">
                    {verdictLabel === "FAKE" ? (
                      <span className="frame-pill frame-pill--suspicious">
                        <AlertTriangleIcon size={12} /> FAKE
                      </span>
                    ) : verdictLabel === "REAL" ? (
                      <span className="frame-pill frame-pill--real">
                        <CheckCircleIcon size={12} /> REAL
                      </span>
                    ) : (
                      <span className="frame-pill frame-pill--neutral">
                        {entryStatus === "failed" ? "Failed" : "Unclassified"}
                      </span>
                    )}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Confidence (class prob.)</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.verdict.confidence)
                      ? formatPercent(report.verdict.confidence)
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Avg. REAL Probability</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.probabilities?.average_real_probability)
                      ? formatProbability(report.probabilities.average_real_probability)
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Avg. FAKE Probability</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.probabilities?.average_fake_probability)
                      ? formatProbability(report.probabilities.average_fake_probability)
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Threshold (REAL)</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.verdict.threshold)
                      ? report.verdict.threshold.toFixed(2)
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Analysis Timestamp</dt>
                  <dd className="details-row__value">{formatDateTime(report.analysis_timestamp)}</dd>
                </div>
              </dl>
              {report.error && (
                <div className="inline-alert inline-alert--error">
                  <AlertTriangleIcon size={15} />
                  <span>{report.error}</span>
                </div>
              )}
            </div>

            <div className="report-section">
              <h3 className="report-section__title">Video Metadata & Sampling</h3>
              <dl className="details-list">
                <div className="details-row">
                  <dt className="details-row__label">Duration</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(durationSec)
                      ? formatTimestamp(durationSec, { showTenths: useTenths })
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Resolution</dt>
                  <dd className="details-row__value">
                    {report.video_metadata?.resolution && report.video_metadata.resolution !== "0x0"
                      ? report.video_metadata.resolution.replace("x", " × ")
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Frame Rate</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.video_metadata?.fps) && report.video_metadata.fps > 0
                      ? `${report.video_metadata.fps.toFixed(2)} FPS`
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Codec</dt>
                  <dd className="details-row__value">
                    {report.video_metadata?.codec
                      ? report.video_metadata.codec.toUpperCase()
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Total Frames</dt>
                  <dd className="details-row__value">
                    {isFiniteNumber(report.video_metadata?.total_frames) &&
                    report.video_metadata.total_frames > 0
                      ? report.video_metadata.total_frames.toLocaleString()
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Sampled / Scored</dt>
                  <dd className="details-row__value">
                    {report.frame_summary
                      ? `${report.frame_summary.total_sampled_frames} / ${report.frame_summary.successful_frames}`
                      : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Failed Frames</dt>
                  <dd className="details-row__value">
                    {report.frame_summary ? report.frame_summary.failed_frames : "Unavailable"}
                  </dd>
                </div>
                <div className="details-row">
                  <dt className="details-row__label">Download Filename</dt>
                  <dd className="details-row__value" title={filename}>
                    {filename}
                  </dd>
                </div>
              </dl>
            </div>
          </div>

          <div className="report-section">
            <h3 className="report-section__title">
              Estimated Suspicious Intervals ({report.suspicious_intervals.count})
            </h3>
            <p className="card__hint">{report.suspicious_intervals.estimate_disclaimer}</p>
            {report.suspicious_intervals.intervals.length === 0 ? (
              <p className="report-muted">No suspicious intervals were estimated for this analysis.</p>
            ) : (
              <div className="timeline-interval-grid">
                {report.suspicious_intervals.intervals.map((iv, idx) => (
                  <div key={`${iv.start_time_seconds}-${idx}`} className="interval-chip">
                    <div className="interval-chip__head">
                      <span className="interval-chip__range">
                        <span className="timeline-legend__swatch timeline-legend__swatch--active" />
                        {formatTimestamp(iv.start_time_seconds, { showTenths: true })} –{" "}
                        {formatTimestamp(iv.end_time_seconds, { showTenths: true })}
                      </span>
                      <span className="interval-chip__duration">
                        {isFiniteNumber(iv.duration_seconds)
                          ? `${iv.duration_seconds.toFixed(1)}s`
                          : "—"}
                      </span>
                    </div>
                    <div className="interval-chip__meta">
                      {isFiniteNumber(iv.suspicious_frame_count) && (
                        <span>{iv.suspicious_frame_count} frame(s)</span>
                      )}
                      {isFiniteNumber(iv.mean_fake_probability) && (
                        <span>Avg fake {formatPercent(iv.mean_fake_probability, 1)}</span>
                      )}
                      {isFiniteNumber(iv.max_fake_probability) && (
                        <span>Max {formatPercent(iv.max_fake_probability, 1)}</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <details className="report-raw-json">
            <summary>Inspect raw JSON report payload ({report.frames.length} frame record(s))</summary>
            <pre>{JSON.stringify(report, null, 2)}</pre>
          </details>
        </>
      )}

      <div className="panel-footer">
        {report && (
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
