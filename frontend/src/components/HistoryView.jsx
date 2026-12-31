import { useMemo, useState } from "react";
import { AlertTriangleIcon, CheckCircleIcon, ClockIcon, InfoIcon } from "./Icons.jsx";
import {
  filterHistoryItems,
  formatDateTime,
  getHistoryEntryStatus,
} from "../utils/reports.js";
import {
  formatPercent,
  formatTimestamp,
  isFiniteNumber,
  shouldUseTenths,
} from "../utils/resultFormatting.js";

const FILTER_OPTIONS = [
  { id: "all", label: "All" },
  { id: "REAL", label: "REAL" },
  { id: "FAKE", label: "FAKE" },
  { id: "partial", label: "Partial" },
  { id: "failed", label: "Failed / Unclassified" },
];

export default function HistoryView({
  historyItems,
  onOpenHistoryItem,
  onBackToAnalysis,
}) {
  const [query, setQuery] = useState("");
  const [verdictFilter, setVerdictFilter] = useState("all");

  const filteredItems = useMemo(
    () => filterHistoryItems(historyItems, { query, verdictFilter }),
    [historyItems, query, verdictFilter]
  );

  const counts = useMemo(() => {
    let real = 0;
    let fake = 0;
    let partial = 0;
    let failed = 0;
    for (const item of historyItems) {
      const label = item.result?.predicted_label;
      const status = getHistoryEntryStatus(item);
      if (label === "REAL") real += 1;
      if (label === "FAKE") fake += 1;
      if (status === "partial") partial += 1;
      if (status === "failed" || status === "insufficient") failed += 1;
    }
    return { total: historyItems.length, real, fake, partial, failed };
  }, [historyItems]);

  return (
    <section className="card secondary-panel" aria-label="Analysis history">
      <div className="panel-header">
        <div className="panel-header__left">
          <div className="panel-icon" aria-hidden="true">
            <ClockIcon size={22} />
          </div>
          <div>
            <h2 className="panel-title">Analysis History</h2>
            <p className="panel-subtitle">
              Completed, partial, and failed runs recorded during this browser session.
            </p>
          </div>
        </div>
        <span className="placeholder-badge">Session Only</span>
      </div>

      <div className="inline-alert inline-alert--info">
        <InfoIcon size={15} />
        <span>
          History is stored in memory for the current browser session only. It does not
          persist across page refreshes or application restarts.
        </span>
      </div>

      {historyItems.length > 0 && (
        <>
          <div className="history-summary-grid">
            <div className="secondary-stat">
              <span className="secondary-stat__label">Total Runs</span>
              <strong className="secondary-stat__value">{counts.total}</strong>
            </div>
            <div className="secondary-stat">
              <span className="secondary-stat__label">REAL</span>
              <strong className="secondary-stat__value stat-value--real">{counts.real}</strong>
            </div>
            <div className="secondary-stat">
              <span className="secondary-stat__label">FAKE</span>
              <strong className="secondary-stat__value stat-value--fake">{counts.fake}</strong>
            </div>
            <div className="secondary-stat">
              <span className="secondary-stat__label">Partial / Failed</span>
              <strong className="secondary-stat__value">
                {counts.partial} / {counts.failed}
              </strong>
            </div>
          </div>

          <div className="history-controls">
            <input
              type="search"
              className="history-search"
              placeholder="Search by filename…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search analysis history by filename"
            />
            <div className="filter-pills" role="group" aria-label="Filter history by verdict">
              {FILTER_OPTIONS.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={`filter-pill ${verdictFilter === option.id ? "filter-pill--active" : ""}`}
                  onClick={() => setVerdictFilter(option.id)}
                  aria-pressed={verdictFilter === option.id}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      {historyItems.length === 0 ? (
        <div className="empty-inline">
          No analyses recorded in this session yet. Upload and analyze an MP4 video from
          New Analysis to view its result here.
        </div>
      ) : filteredItems.length === 0 ? (
        <div className="empty-inline">
          No session entries match your current search or filter.
          <div className="empty-inline__actions">
            <button
              type="button"
              className="btn-ghost"
              onClick={() => {
                setQuery("");
                setVerdictFilter("all");
              }}
            >
              Clear filters
            </button>
          </div>
        </div>
      ) : (
        <div className="history-list" role="list" aria-label="Session analysis runs">
          {filteredItems.map((entry) => {
            const status = getHistoryEntryStatus(entry);
            const label = entry.result?.predicted_label || null;
            const isFake = label === "FAKE";
            const isReal = label === "REAL";
            const confidence = isFiniteNumber(entry.result?.confidence)
              ? formatPercent(entry.result.confidence)
              : null;
            const duration =
              entry.result?.video_metadata?.duration_seconds ??
              entry.uploadResult?.metadata?.duration_seconds;
            const durationText = isFiniteNumber(duration)
              ? formatTimestamp(duration, { showTenths: shouldUseTenths(duration) })
              : null;
            const intervalCount = Array.isArray(entry.result?.estimated_suspicious_intervals)
              ? entry.result.estimated_suspicious_intervals.length
              : null;

            return (
              <button
                key={entry.id || `${entry.videoId}-${entry.completedAt}`}
                type="button"
                role="listitem"
                className={`history-card ${
                  isFake
                    ? "history-card--fake"
                    : isReal
                    ? "history-card--real"
                    : status === "failed"
                    ? "history-card--error"
                    : "history-card--warn"
                }`}
                onClick={() => onOpenHistoryItem(entry)}
              >
                <div className="history-card__main">
                  <div className="history-card__title-row">
                    <strong className="history-card__filename">
                      {entry.originalFilename || "Unnamed video"}
                    </strong>
                    {status === "partial" && (
                      <span className="frame-pill frame-pill--error">Partial</span>
                    )}
                  </div>
                  <div className="history-card__meta">
                    <span>{formatDateTime(entry.completedAt)}</span>
                    {durationText && <span>Duration: {durationText}</span>}
                    {confidence && <span>Confidence: {confidence}</span>}
                    {intervalCount !== null && (
                      <span>
                        {intervalCount} estimated interval{intervalCount === 1 ? "" : "s"}
                      </span>
                    )}
                  </div>
                  {status === "failed" && entry.errorMessage && (
                    <p className="history-card__error">{entry.errorMessage}</p>
                  )}
                  {status === "insufficient" && (
                    <p className="history-card__error">
                      Insufficient usable frames — no REAL/FAKE verdict produced.
                    </p>
                  )}
                </div>

                <div className="history-card__right">
                  {isFake ? (
                    <span className="frame-pill frame-pill--suspicious">
                      <AlertTriangleIcon size={12} /> FAKE
                    </span>
                  ) : isReal ? (
                    <span className="frame-pill frame-pill--real">
                      <CheckCircleIcon size={12} /> REAL
                    </span>
                  ) : status === "failed" ? (
                    <span className="frame-pill frame-pill--error">Failed</span>
                  ) : (
                    <span className="frame-pill frame-pill--neutral">Unclassified</span>
                  )}
                  <span className="history-card__open">Open details →</span>
                </div>
              </button>
            );
          })}
        </div>
      )}

      <div className="panel-footer">
        <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
          Return to New Analysis
        </button>
      </div>
    </section>
  );
}
