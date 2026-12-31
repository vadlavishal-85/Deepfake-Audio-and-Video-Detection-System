import { ReportIcon } from "./Icons.jsx";
import { buildVideoDetailRows } from "../utils/resultFormatting.js";

export default function VideoDetailsCard({
  videoFile,
  duration,
  dimensions,
  uploadResult,
  detectionResult,
}) {
  const { rows, hasBackendMetadata, hasSummary } = buildVideoDetailRows({
    videoFile,
    duration,
    dimensions,
    uploadResult,
    detectionResult,
  });

  return (
    <section className="card details-card" aria-label="Video details">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <ReportIcon size={18} />
          </span>
          <h2 className="card__title">Video Details</h2>
        </div>
        {hasBackendMetadata && (
          <span className="placeholder-badge">Verified</span>
        )}
      </div>

      {rows.length > 0 ? (
        <dl className="details-list">
          {rows.map((row) => (
            <div key={row.label} className="details-row">
              <dt className="details-row__label">{row.label}</dt>
              <dd className="details-row__value" title={String(row.value)}>
                {row.value}
              </dd>
            </div>
          ))}
        </dl>
      ) : (
        <div className="empty-inline">
          No video metadata available yet. Select an MP4 file and run analysis to view
          verified details.
        </div>
      )}

      <p className="card__hint">
        {hasBackendMetadata
          ? hasSummary
            ? "Metadata verified by OpenCV and frame counts reported by the FastAPI backend."
            : "Metadata verified by OpenCV on the FastAPI backend."
          : "Only available fields are displayed. Full OpenCV metadata populates after upload."}
      </p>
    </section>
  );
}
