import { ReportIcon } from "./Icons.jsx";
import { formatDuration } from "../data/placeholders.js";

export default function VideoDetailsCard({
  videoFile,
  duration,
  dimensions,
  uploadResult,
  detectionResult,
}) {
  const meta = detectionResult?.video_metadata || uploadResult?.metadata || null;
  const summary = detectionResult?.summary || null;

  const fileName = uploadResult?.original_filename || videoFile?.name || "—";
  const resolvedDuration = meta?.duration_seconds ?? (duration > 0 ? duration : null);
  const resolution =
    meta?.resolution && meta.resolution !== "0x0"
      ? meta.resolution.replace("x", " × ")
      : dimensions?.width > 0 && dimensions?.height > 0
      ? `${dimensions.width} × ${dimensions.height}`
      : "—";
  const fps = typeof meta?.fps === "number" ? `${meta.fps.toFixed(2)} FPS` : "—";
  const totalFrames =
    typeof meta?.total_frames === "number" && meta.total_frames > 0
      ? meta.total_frames.toLocaleString()
      : "—";
  const sampledFrames = summary
    ? `${summary.successful_frames} / ${summary.total_sampled_frames}`
    : "10 (configured)";

  const rows = [
    { label: "File Name", value: fileName },
    { label: "Duration", value: resolvedDuration !== null ? formatDuration(resolvedDuration) : "—" },
    { label: "Resolution", value: resolution },
    { label: "Frame Rate", value: fps },
    { label: "Total Frames", value: totalFrames },
    { label: "Sampled Frames", value: sampledFrames },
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
            <dd className="details-row__value" title={String(row.value)}>
              {row.value}
            </dd>
          </div>
        ))}
      </dl>

      <p className="card__hint">
        {meta
          ? "Metadata verified by OpenCV on the FastAPI backend."
          : "Frame rate and total frame count populate from OpenCV metadata after upload."}
      </p>
    </section>
  );
}
