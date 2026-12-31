import { FilmIcon, PauseIcon, PlayIcon } from "./Icons.jsx";
import {
  PLACEHOLDER_TIMELINE_SLOTS,
  PLACEHOLDER_TIMELINE_TICKS,
  formatDuration,
} from "../data/placeholders.js";

export default function SuspiciousTimelineCard({
  hasVideo,
  isPlaying,
  currentTime,
  duration,
  onTogglePlay,
  onSeekPct,
}) {
  const playheadPct =
    hasVideo && duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;

  const ticks =
    hasVideo && duration > 0
      ? [0, 0.2, 0.4, 0.6, 0.8, 1].map((ratio) => formatDuration(duration * ratio))
      : PLACEHOLDER_TIMELINE_TICKS;

  const handleTrackClick = (event) => {
    if (!hasVideo || duration <= 0) return;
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

        <span className="interval-count-pill">
          0 Suspicious Intervals · Preview Layout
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
            {PLACEHOLDER_TIMELINE_SLOTS.map((slot) => (
              <div
                key={slot.id}
                className="timeline-slot"
                style={{ left: `${slot.leftPct}%`, width: `${slot.widthPct}%` }}
                title={`${slot.label} (placeholder layout — not a real detection)`}
              />
            ))}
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
          <div className="timeline-legend__row">
            <span className="timeline-legend__swatch timeline-legend__swatch--slot" />
            <span>Estimated interval slot (placeholder)</span>
          </div>
          <div className="timeline-legend__row">
            <span className="timeline-legend__swatch timeline-legend__swatch--future" />
            <span>Actual intervals require backend detection</span>
          </div>
        </div>
      </div>

      <p className="card__hint">
        Suspicious intervals are heuristic estimates derived from sampled frames and
        are not ground-truth-validated manipulation boundaries.
      </p>
    </section>
  );
}
