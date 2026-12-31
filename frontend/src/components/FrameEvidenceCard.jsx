import { useRef } from "react";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ImageIcon,
} from "./Icons.jsx";
import { PLACEHOLDER_FRAMES } from "../data/placeholders.js";

export default function FrameEvidenceCard() {
  const scrollerRef = useRef(null);

  const scrollByAmount = (delta) => {
    scrollerRef.current?.scrollBy({ left: delta, behavior: "smooth" });
  };

  return (
    <section className="card evidence-card" aria-label="Frame evidence">
      <div className="card__header card__header--wrap">
        <div className="card__title-group">
          <span className="card__icon">
            <ImageIcon size={18} />
          </span>
          <h2 className="card__title">Frame Evidence</h2>
          <span className="card__subtitle">(Key Analysis Frames)</span>
        </div>
        <span className="placeholder-badge">Wireframe Placeholders</span>
      </div>

      <div className="carousel">
        <button
          type="button"
          className="carousel__btn"
          onClick={() => scrollByAmount(-260)}
          aria-label="Scroll frames left"
        >
          <ChevronLeftIcon size={18} />
        </button>

        <div ref={scrollerRef} className="carousel__track">
          {PLACEHOLDER_FRAMES.map((frame, index) => {
            const isSuspicious = frame.variant === "suspicious-preview";
            const isReal = frame.variant === "real-preview";
            return (
              <div
                key={frame.id}
                className={`frame-tile ${
                  isSuspicious
                    ? "frame-tile--suspicious"
                    : isReal
                    ? "frame-tile--real"
                    : ""
                }`}
              >
                <div className="frame-tile__thumb" aria-hidden="true">
                  <svg viewBox="0 0 96 72" className="frame-tile__wireframe">
                    <rect x="0" y="0" width="96" height="72" rx="8" fill="#F5F3FF" />
                    <rect x="10" y="10" width="76" height="52" rx="5" fill="none" stroke="#DDD6FE" strokeDasharray="4 4" />
                    <circle cx="48" cy="30" r="10" fill="none" stroke="#C4B5FD" strokeWidth="1.8" />
                    <path d="M30 56c3-10 33-10 36 0" fill="none" stroke="#C4B5FD" strokeWidth="1.8" strokeLinecap="round" />
                  </svg>
                  <span className="frame-tile__index">#{index + 1}</span>
                </div>

                <span className="frame-tile__ts">{frame.timestamp}</span>

                {isSuspicious ? (
                  <span className="frame-pill frame-pill--suspicious">
                    <AlertTriangleIcon size={12} />
                    Suspicious*
                  </span>
                ) : isReal ? (
                  <span className="frame-pill frame-pill--real">
                    <CheckCircleIcon size={12} />
                    Real-like*
                  </span>
                ) : (
                  <span className="frame-pill frame-pill--neutral">Pending</span>
                )}
              </div>
            );
          })}
        </div>

        <button
          type="button"
          className="carousel__btn"
          onClick={() => scrollByAmount(260)}
          aria-label="Scroll frames right"
        >
          <ChevronRightIcon size={18} />
        </button>
      </div>

      <p className="card__hint">
        *Visual legend placeholders only — no real frames or model predictions are
        displayed until backend API integration.
      </p>
    </section>
  );
}
