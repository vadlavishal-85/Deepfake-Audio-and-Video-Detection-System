import { useRef } from "react";
import { AlertTriangleIcon, FilmIcon, UploadIcon } from "./Icons.jsx";
import { formatDuration } from "../data/placeholders.js";

export default function VideoPlayerCard({
  videoRef,
  videoUrl,
  videoFile,
  duration,
  currentTime,
  validationError,
  isAnalyzing,
  canAnalyze,
  hasError,
  onSelectLocalVideo,
  onAnalyze,
  onClearVideo,
  onLoadedMetadata,
  onTimeUpdate,
  onSeek,
}) {
  const inputRef = useRef(null);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onSelectLocalVideo(file);
    }
    event.target.value = "";
  };

  const progressPct = duration > 0 ? Math.min(100, (currentTime / duration) * 100) : 0;

  return (
    <section className="card video-card" aria-label="Video player">
      <div className={`video-stage ${videoUrl ? "" : "video-stage--empty"}`}>
        <span className="video-badge">
          <FilmIcon size={13} />
          <span>Input Video</span>
        </span>

        {videoUrl ? (
          <video
            ref={videoRef}
            className="video-stage__media"
            src={videoUrl}
            controls
            playsInline
            preload="metadata"
            onLoadedMetadata={onLoadedMetadata}
            onTimeUpdate={onTimeUpdate}
          />
        ) : (
          <div className="video-empty">
            <div className="video-empty__icon" aria-hidden="true">
              <UploadIcon size={26} />
            </div>
            <h2 className="video-empty__title">Select an MP4 video to analyze</h2>
            <p className="video-empty__copy">
              The video previews locally first and is only uploaded to the backend
              when you click <strong>Analyze Video</strong>.
            </p>
            <button
              type="button"
              className="btn-primary"
              disabled={isAnalyzing}
              onClick={() => inputRef.current?.click()}
            >
              Choose MP4 Video
            </button>
          </div>
        )}

        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,.mp4"
          className="sr-only"
          disabled={isAnalyzing}
          onChange={handleFileChange}
        />
      </div>

      {validationError && (
        <div className="inline-alert inline-alert--error" role="alert">
          <AlertTriangleIcon size={15} />
          <span>{validationError}</span>
        </div>
      )}

      <div className="video-toolbar">
        <div className="video-toolbar__meta">
          <span className="video-toolbar__filename" title={videoFile?.name || "No video selected"}>
            {videoFile ? videoFile.name : "No local video loaded"}
          </span>
          <span className="video-toolbar__time">
            {formatDuration(currentTime)} / {formatDuration(duration)}
          </span>
        </div>

        <input
          type="range"
          className="timeline-slider"
          min={0}
          max={duration > 0 ? duration : 100}
          step={0.1}
          value={duration > 0 ? currentTime : 0}
          disabled={!videoUrl || duration <= 0}
          onChange={(e) => onSeek(Number(e.target.value))}
          aria-label="Video playback timeline"
          style={{ "--slider-progress": `${progressPct}%` }}
        />

        <div className="video-toolbar__actions">
          <button
            type="button"
            className="btn-primary"
            disabled={!canAnalyze || isAnalyzing}
            onClick={onAnalyze}
          >
            {isAnalyzing ? "Analyzing…" : hasError ? "Retry Analysis" : "Analyze Video"}
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={isAnalyzing}
            onClick={() => inputRef.current?.click()}
          >
            {videoUrl ? "Replace Video" : "Load Video"}
          </button>
          {videoUrl && (
            <button
              type="button"
              className="btn-ghost"
              disabled={isAnalyzing}
              onClick={onClearVideo}
            >
              Clear
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
