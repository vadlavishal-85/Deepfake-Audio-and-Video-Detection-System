import { LayersIcon } from "./Icons.jsx";
import { PIPELINE_STAGES } from "../data/placeholders.js";

export default function AnalysisProgressCard() {
  return (
    <section className="card progress-card" aria-label="Analysis progress">
      <div className="card__header">
        <div className="card__title-group">
          <span className="card__icon">
            <LayersIcon size={18} />
          </span>
          <h2 className="card__title">Analysis Pipeline</h2>
        </div>
        <span className="progress-card__status">Ready</span>
      </div>

      <div className="stepper" role="list" aria-label="Analysis stages">
        <div className="stepper__track" aria-hidden="true" />
        {PIPELINE_STAGES.map((stage, index) => (
          <div key={stage.id} className="stepper__item" role="listitem">
            <div className="stepper__node" aria-hidden="true">
              {index + 1}
            </div>
            <span className="stepper__label">{stage.label}</span>
          </div>
        ))}
      </div>

      <p className="card__hint">
        Pipeline stages will update live once the FastAPI backend is connected.
      </p>
    </section>
  );
}
