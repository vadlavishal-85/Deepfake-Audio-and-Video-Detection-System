import { FilmIcon, PauseIcon, PlayIcon } from "./Icons.jsx";
import { PLACEHOLDER_TIMELINE_TICKS, formatDuration } from "../data/placeholders.js";

export default function SuspiciousTimelineCard({
  hasVideo,
  isPlaying,
  currentTime,
  duration,
  detectionResult,
  onTogglePlay,
  onSeekPct,
  onSeekSeconds,
}) {
  const effectiveDuration =
    detectionResult?.video_metadata?.duration_seconds > 0
      ? detectionResult.video_metadata.duration_seconds
      : duration;

  const intervals = Array.isArray(detectionResult?.estimated_suspicious_intervals)
    ? detectionResult.estimated_suspicious_intervals
    : [];

  const playheadPct =
    hasVideo && effectiveDuration > 0
      ? Math.min(100, (currentTime / effectiveDuration) * 100)
      : 0;

  const ticks =
    effectiveDuration > 0
      ? [0, 0.2, 0.4, 0.6, 0.8, 1].map((ratio) => formatDuration(effectiveDuration * ratio))
      : PLACEHOLDER_TIMELINE_TICKS;

  const handleTrackClick = (event) => {
    if (!hasVideo || effectiveDuration <= 0) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    onSeekPct(pct);
  };

  return (
    <section className="card timeline-card" aria-label="Suspicious timeline">
      <div className="card__header card__header--wrap">
        <div className="card__title-group">
          <span className="card__icon">
            <FilmIcon size={18} />
          </span>
          <h2 className="card__title">Suspicious Timeline</h2>
          <span className="card__subtitle">(Estimated Manipulated Intervals)</span>
        </div>

        <span
          className={`interval-count-pill ${
            !detectionResult
              ? "interval-count-pill--neutral"
              : intervals.length === 0
              ? "interval-count-pill--clear"
              : ""
          }`}
        >
          {detectionResult
            ? `${intervals.length} Suspicious Interval${intervals.length === 1 ? "" : "s"} Estimated`
            : "Awaiting Analysis"}
        </span>
      </div>

      <div className="timeline-layout">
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
            className={`timeline-track ${hasVideo ? "timeline-track--interactive" : ""}`}
            onClick={handleTrackClick}
            role="presentation"
          >
            <div className="timeline-track__base" />
            {detectionResult && effectiveDuration > 0 && intervals.map((iv, idx) => {
              const leftPct = Math.max(0, Math.min(100, (iv.start_time_seconds / effectiveDuration) * 100));
              const rawWidth = ((iv.end_time_seconds - iv.start_time_seconds) / effectiveDuration) * 100;
              const widthPct = Math.max(2, Math.min(100 - leftPct, rawWidth));
              return (
                <button
                  key={`${iv.start_time_seconds}-${idx}`}
                  type="button"
                  className="timeline-interval"
                  style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSeekSeconds(iv.start_time_seconds);
                  }}
                  title={`${formatDuration(iv.start_time_seconds)} – ${formatDuration(iv.end_time_seconds)} (${iv.suspicious_frame_count} frames, mean fake ${(iv.mean_fake_probability * 100).toFixed(1)}%)`}
                  aria-label={`Jump to suspicious interval ${idx + 1}`}
                />
              );
            })}
            <div
              className="timeline-playhead"
              style={{ left: `${playheadPct}%` }}
              aria-hidden="true"
            />
          </div>

          <div className="timeline-ticks">
            {ticks.map((tick, idx) => (
              <span key={`${tick}-${idx}`} className="timeline-tick">
                <span className="timeline-tick__mark" aria-hidden="true" />
                {tick}
              </span>
            ))}
          </div>
        </div>

        <div className="timeline-legend">
          {!detectionResult ? (
            <div className="timeline-legend__row">
              <span className="timeline-legend__swatch timeline-legend__swatch--future" />
              <span>Run analysis to display estimated intervals</span>
            </div>
          ) : intervals.length === 0 ? (
            <div className="timeline-legend__row">
              <span className="timeline-legend__swatch timeline-legend__swatch--clear" />
              <span>No sampled frames exceeded the 0.70 fake threshold</span>
            </div>
          ) : (
            intervals.slice(0, 3).map((iv, idx) => (
              <button
                key={`${iv.start_time_seconds}-${idx}`}
                type="button"
                className="timeline-interval-item"
                onClick={() => onSeekSeconds(iv.start_time_seconds)}
              >
                <span className="timeline-legend__swatch timeline-legend__swatch--active" />
                <span>
                  {formatDuration(iv.start_time_seconds)} – {formatDuration(iv.end_time_seconds)} (
                  {iv.duration_seconds.toFixed(1)}s)
                </span>
              </button>
            ))
          )}
        </div>
      </div>

      <p className="card__hint">
        {detectionResult?.localization_warning ||
          "Estimated suspicious intervals are heuristic approximations derived from sampled frames and are not ground-truth-validated manipulation boundaries."}
      </p>
    </section>
  );
}
