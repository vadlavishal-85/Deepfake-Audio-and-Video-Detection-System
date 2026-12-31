import { FilmIcon, PauseIcon, PlayIcon } from "./Icons.jsx";
import {
  DEFAULT_FRAME_SUSPICIOUS_THRESHOLD,
  buildTimelineTicks,
  formatPercent,
  formatTimestamp,
  isFiniteNumber,
  shouldUseTenths,
} from "../utils/resultFormatting.js";

export default function SuspiciousTimelineCard({
  hasVideo,
  isPlaying,
  currentTime,
  duration,
  detectionResult,
  phase = "idle",
  suspiciousThreshold = DEFAULT_FRAME_SUSPICIOUS_THRESHOLD,
  onTogglePlay,
  onSeekPct,
  onSeekSeconds,
}) {
  const effectiveDuration =
    isFiniteNumber(detectionResult?.video_metadata?.duration_seconds) &&
    detectionResult.video_metadata.duration_seconds > 0
      ? detectionResult.video_metadata.duration_seconds
      : isFiniteNumber(duration) && duration > 0
      ? duration
      : 0;

  const useTenths = shouldUseTenths(effectiveDuration);
  const intervals = Array.isArray(detectionResult?.estimated_suspicious_intervals)
    ? detectionResult.estimated_suspicious_intervals.filter(
        (iv) =>
          iv &&
          isFiniteNumber(iv.start_time_seconds) &&
          isFiniteNumber(iv.end_time_seconds)
      )
    : [];

  const isInsufficient =
    detectionResult &&
    (detectionResult.aggregation_status === "failed" ||
      detectionResult.aggregation_status === "insufficient_data");
  const isFailed = phase === "error" && !detectionResult;
  const hasAnalysis = Boolean(detectionResult);

  const playheadPct =
    hasVideo && effectiveDuration > 0
      ? Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100))
      : 0;

  const ticks = buildTimelineTicks(effectiveDuration, 6);

  const handleTrackClick = (event) => {
    if (!hasVideo || effectiveDuration <= 0) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    onSeekPct(pct);
  };

  let pillText = "Awaiting Analysis";
  let pillClass = "interval-count-pill interval-count-pill--neutral";
  if (isFailed) {
    pillText = "Unavailable";
    pillClass = "interval-count-pill";
  } else if (isInsufficient) {
    pillText = "Not Estimated";
    pillClass = "interval-count-pill interval-count-pill--warn";
  } else if (hasAnalysis) {
    pillText = `${intervals.length} Suspicious Interval${intervals.length === 1 ? "" : "s"} Estimated`;
    pillClass =
      intervals.length === 0
        ? "interval-count-pill interval-count-pill--clear"
        : "interval-count-pill";
  }

  return (
    <section className="card timeline-card" aria-label="Suspicious timeline">
      <div className="card__header card__header--wrap">
        <div className="card__title-group">
          <span className="card__icon">
            <FilmIcon size={18} />
          </span>
          <h2 className="card__title">Suspicious Timeline</h2>
          <span className="card__subtitle">(Model-Estimated Intervals)</span>
        </div>

        <span className={pillClass}>{pillText}</span>
      </div>

      {isFailed ? (
        <div className="empty-inline empty-inline--error">
          Timeline unavailable because the analysis request failed. Retry analysis to
          generate estimated suspicious intervals from the backend.
        </div>
      ) : isInsufficient ? (
        <div className="empty-inline">
          No suspicious intervals were estimated because no sampled frames produced usable
          inference scores.
        </div>
      ) : (
        <div className="timeline-layout timeline-layout--stacked">
          <div className="timeline-bar-row">
            <button
              type="button"
              className="timeline-play-btn"
              onClick={onTogglePlay}
              disabled={!hasVideo}
              aria-label={isPlaying ? "Pause video" : "Play video"}
              title={hasVideo ? (isPlaying ? "Pause" : "Play") : "Load a local video to play"}
            >
              {isPlaying ? <PauseIcon size={16} /> : <PlayIcon size={16} />}
            </button>

            <div className="timeline-track-wrap">
              <div
                className={`timeline-track ${hasVideo && effectiveDuration > 0 ? "timeline-track--interactive" : ""}`}
                onClick={handleTrackClick}
                role="presentation"
              >
                <div className="timeline-track__base" />
                {hasAnalysis &&
                  effectiveDuration > 0 &&
                  intervals.map((iv, idx) => {
                    const start = Math.max(0, Math.min(effectiveDuration, iv.start_time_seconds));
                    const end = Math.max(start, Math.min(effectiveDuration, iv.end_time_seconds));
                    const leftPct = (start / effectiveDuration) * 100;
                    const rawWidth = ((end - start) / effectiveDuration) * 100;
                    const widthPct = Math.max(2.5, Math.min(100 - leftPct, rawWidth));
                    const rangeLabel = `${formatTimestamp(start, { showTenths: useTenths })} – ${formatTimestamp(end, { showTenths: useTenths })}`;
                    const scoreDetail = isFiniteNumber(iv.mean_fake_probability)
                      ? `, avg fake ${formatPercent(iv.mean_fake_probability, 1)}`
                      : "";
                    const frameDetail = isFiniteNumber(iv.suspicious_frame_count)
                      ? ` (${iv.suspicious_frame_count} frame${iv.suspicious_frame_count === 1 ? "" : "s"}${scoreDetail})`
                      : "";
                    return (
                      <button
                        key={`${start}-${end}-${idx}`}
                        type="button"
                        className="timeline-interval"
                        style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                        disabled={!hasVideo}
                        onClick={(e) => {
                          e.stopPropagation();
                          onSeekSeconds(start);
                        }}
                        title={`Estimated interval ${idx + 1}: ${rangeLabel}${frameDetail}`}
                        aria-label={`Jump to estimated suspicious interval ${idx + 1}: ${rangeLabel}`}
                      />
                    );
                  })}
                {hasVideo && effectiveDuration > 0 && (
                  <div
                    className="timeline-playhead"
                    style={{ left: `${playheadPct}%` }}
                    aria-hidden="true"
                  />
                )}
              </div>

              {ticks.length > 0 ? (
                <div className="timeline-ticks" aria-hidden="true">
                  {ticks.map((tick, idx) => {
                    const isEdge = idx === 0 || idx === ticks.length - 1;
                    return (
                      <span
                        key={`${tick.label}-${idx}`}
                        className={`timeline-tick ${isEdge ? "timeline-tick--edge" : "timeline-tick--mid"}`}
                      >
                        <span className="timeline-tick__mark" />
                        {tick.label}
                      </span>
                    );
                  })}
                </div>
              ) : (
                <p className="timeline-no-duration">
                  {hasAnalysis
                    ? "Video duration unavailable in metadata — intervals are listed below when present."
                    : "Timeline ticks appear after a video is loaded or analyzed."}
                </p>
              )}
            </div>
          </div>

          {!hasAnalysis ? (
            <div className="timeline-status-note">
              <span className="timeline-legend__swatch timeline-legend__swatch--future" />
              <span>Run analysis to display model-estimated suspicious intervals.</span>
            </div>
          ) : intervals.length === 0 ? (
            <div className="timeline-status-note timeline-status-note--clear">
              <span className="timeline-legend__swatch timeline-legend__swatch--clear" />
              <span>
                No suspicious intervals were estimated (no sampled frames reached the{" "}
                {suspiciousThreshold.toFixed(2)} fake probability threshold).
              </span>
            </div>
          ) : (
            <div className="timeline-interval-grid" role="list" aria-label="Estimated suspicious intervals">
              {intervals.map((iv, idx) => {
                const showIntervalTenths =
                  useTenths ||
                  Math.abs(iv.start_time_seconds % 1) > 0.05 ||
                  Math.abs(iv.end_time_seconds % 1) > 0.05;
                const startText = formatTimestamp(iv.start_time_seconds, {
                  showTenths: showIntervalTenths,
                });
                const endText = formatTimestamp(iv.end_time_seconds, {
                  showTenths: showIntervalTenths,
                });
                const durationVal = isFiniteNumber(iv.duration_seconds)
                  ? iv.duration_seconds
                  : Math.max(0, iv.end_time_seconds - iv.start_time_seconds);
                const hasMean = isFiniteNumber(iv.mean_fake_probability);
                const hasMax = isFiniteNumber(iv.max_fake_probability);
                const hasFrames = isFiniteNumber(iv.suspicious_frame_count);

                return (
                  <button
                    key={`${iv.start_time_seconds}-${iv.end_time_seconds}-${idx}`}
                    type="button"
                    className="interval-chip"
                    role="listitem"
                    disabled={!hasVideo}
                    onClick={() => onSeekSeconds(iv.start_time_seconds)}
                    title={hasVideo ? `Seek video to ${startText}` : "Load the local video to jump to this timestamp"}
                  >
                    <div className="interval-chip__head">
                      <span className="interval-chip__range">
                        <span className="timeline-legend__swatch timeline-legend__swatch--active" />
                        {startText} – {endText}
                      </span>
                      <span className="interval-chip__duration">{durationVal.toFixed(1)}s</span>
                    </div>
                    <div className="interval-chip__meta">
                      {hasFrames && (
                        <span>
                          {iv.suspicious_frame_count} frame{iv.suspicious_frame_count === 1 ? "" : "s"}
                        </span>
                      )}
                      {hasMean && <span>Avg fake {formatPercent(iv.mean_fake_probability, 1)}</span>}
                      {hasMax && <span>Max {formatPercent(iv.max_fake_probability, 1)}</span>}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      <p className="card__hint">
        Suspicious intervals are model-generated heuristic estimates grouped from sampled
        frames, not verified frame-by-frame manipulation boundaries.
        {detectionResult?.localization_warning ? ` (${detectionResult.localization_warning})` : ""}
      </p>
    </section>
  );
}
