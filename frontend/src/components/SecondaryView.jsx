import { ClockIcon, InfoIcon, PulseIcon, ReportIcon } from "./Icons.jsx";

const VIEW_CONTENT = {
  history: {
    title: "Analysis History",
    subtitle: "No stored analyses yet. Past forensic runs will appear here once backend integration is connected.",
    icon: ClockIcon,
    highlights: [
      { label: "Completed Runs", value: "0" },
      { label: "Storage Mode", value: "Offline preview" },
      { label: "Retention", value: "Server-side (later phase)" },
    ],
  },
  reports: {
    title: "Forensic Reports",
    subtitle: "Structured reports summarizing video verdicts, frame evidence, and estimated suspicious intervals will be available here.",
    icon: ReportIcon,
    highlights: [
      { label: "Report Status", value: "Not connected" },
      { label: "Modality", value: "Video-only" },
      { label: "Interval Note", value: "Heuristic estimates" },
    ],
  },
  "system-status": {
    title: "System Status",
    subtitle: "Live FastAPI health checks (/health) are not connected in Phase 10. Below is the documented backend configuration summary.",
    icon: PulseIcon,
    highlights: [
      { label: "Classifier", value: "EfficientNet-B0 (224 × 224)" },
      { label: "Face Detector", value: "YuNet ONNX" },
      { label: "Video Threshold", value: "0.70 avg REAL probability" },
    ],
  },
  about: {
    title: "About REALREEL",
    subtitle: "REALREEL is a video-only deepfake detection and suspicious segment estimation system. It does not perform audio analysis, audio-video fusion, or lip-sync detection.",
    icon: InfoIcon,
    highlights: [
      { label: "Frame Sampling", value: "10 frames (uniform)" },
      { label: "Localization", value: "Heuristic interval grouping" },
      { label: "Frontend Phase", value: "Phase 10 — UI Foundation" },
    ],
  },
};

export default function SecondaryView({ viewId, onBackToAnalysis }) {
  const content = VIEW_CONTENT[viewId] || VIEW_CONTENT.about;
  const Icon = content.icon;

  return (
    <section className="card secondary-card">
      <div className="secondary-card__icon" aria-hidden="true">
        <Icon size={26} />
      </div>
      <h2 className="secondary-card__title">{content.title}</h2>
      <p className="secondary-card__copy">{content.subtitle}</p>

      <div className="secondary-grid">
        {content.highlights.map((item) => (
          <div key={item.label} className="secondary-stat">
            <span className="secondary-stat__label">{item.label}</span>
            <strong className="secondary-stat__value">{item.value}</strong>
          </div>
        ))}
      </div>

      <button type="button" className="btn-primary" onClick={onBackToAnalysis}>
        Return to New Analysis
      </button>
    </section>
  );
}
