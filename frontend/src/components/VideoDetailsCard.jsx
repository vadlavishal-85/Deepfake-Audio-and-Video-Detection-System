import { ReportIcon } from "./Icons.jsx";
import { formatDuration } from "../data/placeholders.js";

export default function VideoDetailsCard({ videoFile, duration, dimensions }) {
  const resolution =
    dimensions?.width > 0 && dimensions?.height > 0
      ? `${dimensions.width} × ${dimensions.height}`
      : "—";

  const rows = [
    { label: "File Name", value: videoFile ? videoFile.name : "—" },
    { label: "Duration", value: duration > 0 ? formatDuration(duration) : "—" },
    { label: "Resolution", value: resolution },
    { label: "Frame Rate", value: "— FPS" },
    { label: "Total Frames", value: "—" },
    { label: "Sampled Frames", value: "10 (configured)" },
  ];

  return (
    <section className="card details-card" aria-label="Video details">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <ReportIcon size={18} />
          </span>
          <h2 className="card__title">Video Details</h2>
        </div>
      </div>

      <dl className="details-list">
        {rows.map((row) => (
          <div key={row.label} className="details-row">
            <dt className="details-row__label">{row.label}</dt>
            <dd className="details-row__value" title={row.value}>
              {row.value}
            </dd>
          </div>
        ))}
      </dl>

      <p className="card__hint">
        Frame rate and total frame count are populated from OpenCV metadata after
        backend integration.
      </p>
    </section>
  );
}
