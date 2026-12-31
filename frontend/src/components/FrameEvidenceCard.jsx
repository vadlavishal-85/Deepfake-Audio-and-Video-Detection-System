import { useRef } from "react";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ImageIcon,
} from "./Icons.jsx";
import { formatDuration } from "../data/placeholders.js";

const FRAME_SUSPICIOUS_THRESHOLD = 0.7;

export default function FrameEvidenceCard({ detectionResult, hasVideo, onSeekSeconds }) {
  const scrollerRef = useRef(null);
  const frames = Array.isArray(detectionResult?.frames) ? detectionResult.frames : [];
  const hasRealFrames = frames.length > 0;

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
        <span className="placeholder-badge">
          {hasRealFrames ? `${frames.length} Sampled Frames` : "Awaiting Analysis"}
        </span>
      </div>

      {hasRealFrames ? (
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
            {frames.map((frame) => {
              const failed = frame.inference_status !== "success";
              const fakeProb = typeof frame.fake_probability === "number" ? frame.fake_probability : null;
              const isSuspicious = !failed && fakeProb !== null && fakeProb >= FRAME_SUSPICIOUS_THRESHOLD;
              const isReal = !failed && fakeProb !== null && fakeProb < FRAME_SUSPICIOUS_THRESHOLD;

              return (
                <button
                  key={`${frame.frame_index}-${frame.timestamp_seconds}`}
                  type="button"
                  className={`frame-tile frame-tile--interactive ${
                    isSuspicious
                      ? "frame-tile--suspicious"
                      : isReal
                      ? "frame-tile--real"
                      : ""
                  }`}
                  disabled={!hasVideo}
                  onClick={() => onSeekSeconds(frame.timestamp_seconds)}
                  title={
                    failed
                      ? `Frame ${frame.frame_index} failed: ${frame.error || "inference error"}`
                      : `Frame #${frame.frame_index} · ${frame.input_source === "face_crop" ? "Face crop" : "Full-frame fallback"} · Fake ${(fakeProb * 100).toFixed(1)}%`
                  }
                >
                  <div className="frame-tile__thumb" aria-hidden="true">
                    <svg viewBox="0 0 96 72" className="frame-tile__wireframe">
                      <rect x="0" y="0" width="96" height="72" rx="8" fill="#F5F3FF" />
                      <rect x="10" y="10" width="76" height="52" rx="5" fill="none" stroke="#DDD6FE" strokeDasharray="4 4" />
                      <circle cx="48" cy="30" r="10" fill="none" stroke={isSuspicious ? "#F87171" : isReal ? "#4ADE80" : "#C4B5FD"} strokeWidth="1.8" />
                      <path d="M30 56c3-10 33-10 36 0" fill="none" stroke={isSuspicious ? "#F87171" : isReal ? "#4ADE80" : "#C4B5FD"} strokeWidth="1.8" strokeLinecap="round" />
                    </svg>
                    <span className="frame-tile__index">#{frame.frame_index}</span>
                    <span className="frame-tile__source">
                      {frame.face_detected ? "Face" : "Full"}
                    </span>
                  </div>

                  <span className="frame-tile__ts">{formatDuration(frame.timestamp_seconds)}</span>

                  {failed ? (
                    <span className="frame-pill frame-pill--neutral">Failed</span>
                  ) : isSuspicious ? (
                    <span className="frame-pill frame-pill--suspicious">
                      <AlertTriangleIcon size={12} />
                      {(fakeProb * 100).toFixed(0)}% Fake
                    </span>
                  ) : (
                    <span className="frame-pill frame-pill--real">
                      <CheckCircleIcon size={12} />
                      {(frame.real_probability * 100).toFixed(0)}% Real
                    </span>
                  )}
                </button>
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
      ) : (
        <div className="empty-inline">
          No analyzed frames yet. Sampled frame scores, timestamps, and face-crop vs
          full-frame fallback tags will appear here after detection completes.
        </div>
      )}

      <p className="card__hint">
        The detection API returns structured frame metadata and probabilities (no
        extracted face images are returned over JSON).
      </p>
    </section>
  );
}
