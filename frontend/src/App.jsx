import { useCallback, useEffect, useRef, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import TopHeader from "./components/TopHeader.jsx";
import VideoPlayerCard from "./components/VideoPlayerCard.jsx";
import AnalysisProgressCard from "./components/AnalysisProgressCard.jsx";
import DetectionResultCard from "./components/DetectionResultCard.jsx";
import SuspiciousTimelineCard from "./components/SuspiciousTimelineCard.jsx";
import FrameEvidenceCard from "./components/FrameEvidenceCard.jsx";
import VideoDetailsCard from "./components/VideoDetailsCard.jsx";
import SecondaryView from "./components/SecondaryView.jsx";
import { InfoIcon } from "./components/Icons.jsx";
import {
  checkHealth,
  detectVideo,
  uploadVideo,
  validateVideoFile,
} from "./api/client.js";
import { upsertHistoryEntry } from "./utils/reports.js";

const HEADER_META = {
  "new-analysis": {
    title: "Forensic Video Analysis",
    subtitle: "AI-powered deepfake detection and evidence analysis",
  },
  history: {
    title: "Analysis History",
    subtitle: "Session-only record of completed, partial, and failed runs",
  },
  reports: {
    title: "Reports",
    subtitle: "Structured JSON summaries of backend analysis results",
  },
  "system-status": {
    title: "System Status",
    subtitle: "Live FastAPI pipeline and model readiness overview",
  },
  about: {
    title: "About REALREEL",
    subtitle: "Video-only deepfake detection system overview",
  },
};

export default function App() {
  const [activeView, setActiveView] = useState("new-analysis");
  const [menuOpen, setMenuOpen] = useState(false);

  // Live backend health state
  const [healthState, setHealthState] = useState("checking"); // checking | ok | degraded | offline
  const [healthData, setHealthData] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [lastHealthCheckedAt, setLastHealthCheckedAt] = useState(null);
  const [lastHealthSuccessAt, setLastHealthSuccessAt] = useState(null);

  // Local video preview state
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [validationError, setValidationError] = useState(null);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const videoRef = useRef(null);

  // Real upload + detection workflow state
  const [phase, setPhase] = useState("idle"); // idle | uploading | detecting | done | insufficient | error
  const [uploadProgress, setUploadProgress] = useState(0);
  const [failedStage, setFailedStage] = useState(null); // upload | detect | null
  const [analysisError, setAnalysisError] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [detectionResult, setDetectionResult] = useState(null);
  const [currentEntry, setCurrentEntry] = useState(null);
  const [historyItems, setHistoryItems] = useState([]);
  const [reopenedEntry, setReopenedEntry] = useState(null);
  const [activeBackup, setActiveBackup] = useState(null);

  const isAnalyzing = phase === "uploading" || phase === "detecting";

  const refreshHealth = useCallback(async () => {
    setHealthState("checking");
    setHealthError(null);
    const checkedAt = Date.now();
    setLastHealthCheckedAt(checkedAt);
    try {
      const data = await checkHealth();
      setHealthData(data);
      setHealthState(data.status === "ok" ? "ok" : "degraded");
      setLastHealthSuccessAt(checkedAt);
    } catch (err) {
      setHealthData(null);
      setHealthState("offline");
      setHealthError(err.message || "Backend is unreachable.");
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const resetAnalysisState = () => {
    setPhase("idle");
    setUploadProgress(0);
    setFailedStage(null);
    setAnalysisError(null);
    setUploadResult(null);
    setDetectionResult(null);
    setCurrentEntry(null);
    setReopenedEntry(null);
    setActiveBackup(null);
  };

  const handleSelectLocalVideo = (file) => {
    if (isAnalyzing) return;
    const validation = validateVideoFile(file);
    if (!validation.valid) {
      setValidationError(validation.error);
      return;
    }

    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const nextUrl = URL.createObjectURL(file);
    setVideoFile(file);
    setVideoUrl(nextUrl);
    setValidationError(null);
    setDuration(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setDimensions({ width: 0, height: 0 });
    resetAnalysisState();
  };

  const handleClearVideo = () => {
    if (isAnalyzing) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoFile(null);
    setVideoUrl(null);
    setValidationError(null);
    setDuration(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setDimensions({ width: 0, height: 0 });
    resetAnalysisState();
  };

  const handleAnalyzeVideo = async () => {
    if (!videoFile || isAnalyzing) return;

    const validation = validateVideoFile(videoFile);
    if (!validation.valid) {
      setValidationError(validation.error);
      return;
    }

    setValidationError(null);
    setAnalysisError(null);
    setFailedStage(null);
    setDetectionResult(null);
    setReopenedEntry(null);
    setActiveBackup(null);

    let uploaded = uploadResult;
    try {
      // Skip re-upload if a previous detection attempt failed after upload succeeded.
      if (!uploaded?.video_id) {
        setPhase("uploading");
        setUploadProgress(0);
        uploaded = await uploadVideo(videoFile, {
          onProgress: (pct) => setUploadProgress(pct),
        });
        setUploadResult(uploaded);
      }
    } catch (err) {
      const message = err.message || "Video upload failed.";
      setFailedStage("upload");
      setAnalysisError(message);
      setPhase("error");
      const failedEntry = {
        id: `upload-err-${videoFile.name}-${Date.now()}`,
        videoId: null,
        originalFilename: videoFile.name,
        completedAt: Date.now(),
        status: "failed",
        errorMessage: message,
        uploadResult: null,
        result: null,
      };
      setCurrentEntry(failedEntry);
      setHistoryItems((prev) => upsertHistoryEntry(prev, failedEntry));
      return;
    }

    try {
      setPhase("detecting");
      const { classified, result } = await detectVideo(uploaded.video_id);
      const nextPhase = classified ? "done" : "insufficient";
      const nextStatus = classified
        ? result.aggregation_status === "partial"
          ? "partial"
          : "success"
        : "insufficient";

      setDetectionResult(result);
      setPhase(nextPhase);

      const completedEntry = {
        id: uploaded.video_id,
        videoId: uploaded.video_id,
        originalFilename: uploaded.original_filename || videoFile.name,
        completedAt: Date.now(),
        status: nextStatus,
        errorMessage: classified ? null : result.error || result.message || null,
        uploadResult: uploaded,
        result,
      };
      setCurrentEntry(completedEntry);
      setHistoryItems((prev) => upsertHistoryEntry(prev, completedEntry));
    } catch (err) {
      const message = err.message || "Video detection failed.";
      setFailedStage("detect");
      setAnalysisError(message);
      setPhase("error");

      const failedEntry = {
        id: uploaded.video_id,
        videoId: uploaded.video_id,
        originalFilename: uploaded.original_filename || videoFile.name,
        completedAt: Date.now(),
        status: "failed",
        errorMessage: message,
        uploadResult: uploaded,
        result: null,
      };
      setCurrentEntry(failedEntry);
      setHistoryItems((prev) => upsertHistoryEntry(prev, failedEntry));
    }
  };

  const handleLoadedMetadata = () => {
    const el = videoRef.current;
    if (!el) return;
    setDuration(Number.isFinite(el.duration) ? el.duration : 0);
    setDimensions({ width: el.videoWidth || 0, height: el.videoHeight || 0 });
  };

  const handleTimeUpdate = () => {
    const el = videoRef.current;
    if (!el) return;
    setCurrentTime(el.currentTime || 0);
    setIsPlaying(!el.paused && !el.ended);
  };

  const handleSeek = (seconds) => {
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = seconds;
    setCurrentTime(seconds);
  };

  const handleSeekPct = (pct) => {
    if (duration <= 0) return;
    handleSeek(duration * pct);
  };

  const handleTogglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().then(() => setIsPlaying(true)).catch(() => setIsPlaying(false));
    } else {
      el.pause();
      setIsPlaying(false);
    }
  };

  const handleOpenHistoryItem = (entry) => {
    if (!reopenedEntry && (detectionResult || phase === "error" || phase === "insufficient")) {
      setActiveBackup({
        phase,
        failedStage,
        analysisError,
        uploadResult,
        detectionResult,
        currentEntry,
      });
    }

    setReopenedEntry(entry);
    setUploadResult(entry.uploadResult || null);
    setDetectionResult(entry.result || null);
    setCurrentEntry(entry);

    if (entry.status === "failed" || (!entry.result && entry.errorMessage)) {
      setPhase("error");
      setFailedStage(entry.uploadResult ? "detect" : "upload");
      setAnalysisError(entry.errorMessage || "Analysis failed.");
    } else if (entry.status === "insufficient" || !entry.result?.predicted_label) {
      setPhase("insufficient");
      setFailedStage(null);
      setAnalysisError(entry.errorMessage || null);
    } else {
      setPhase("done");
      setFailedStage(null);
      setAnalysisError(null);
    }

    setActiveView("new-analysis");
  };

  const handleRestoreCurrentAnalysis = () => {
    if (!activeBackup) {
      setReopenedEntry(null);
      return;
    }
    setPhase(activeBackup.phase);
    setFailedStage(activeBackup.failedStage);
    setAnalysisError(activeBackup.analysisError);
    setUploadResult(activeBackup.uploadResult);
    setDetectionResult(activeBackup.detectionResult);
    setCurrentEntry(activeBackup.currentEntry);
    setReopenedEntry(null);
    setActiveBackup(null);
  };

  const suspiciousThreshold =
    healthData?.model_config_summary?.frame_suspiciousness_threshold ?? 0.7;
  const headerInfo = HEADER_META[activeView] || HEADER_META["new-analysis"];

  const previewMatchesDisplayed =
    !reopenedEntry ||
    (videoFile && reopenedEntry.originalFilename === videoFile.name);

  return (
    <div className="app-shell">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        isOpen={menuOpen}
        onClose={() => setMenuOpen(false)}
      />

      <div className="workspace">
        <TopHeader
          title={headerInfo.title}
          subtitle={headerInfo.subtitle}
          healthState={healthState}
          onOpenMenu={() => setMenuOpen(true)}
        />

        <main className="dashboard">
          {activeView === "new-analysis" ? (
            <>
              {reopenedEntry && (
                <div className="reopened-banner" role="status">
                  <div className="reopened-banner__info">
                    <InfoIcon size={16} />
                    <span>
                      Viewing session history record:{" "}
                      <strong>{reopenedEntry.originalFilename}</strong>
                      {!previewMatchesDisplayed &&
                        " (local video preview may differ from this record)"}
                    </span>
                  </div>
                  {activeBackup && (
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={handleRestoreCurrentAnalysis}
                    >
                      Return to Previous View
                    </button>
                  )}
                </div>
              )}

              <div className="top-grid">
                <VideoPlayerCard
                  videoRef={videoRef}
                  videoUrl={videoUrl}
                  videoFile={videoFile}
                  duration={duration}
                  currentTime={currentTime}
                  validationError={validationError}
                  isAnalyzing={isAnalyzing}
                  canAnalyze={Boolean(videoFile) && !validationError}
                  hasError={phase === "error"}
                  onSelectLocalVideo={handleSelectLocalVideo}
                  onAnalyze={handleAnalyzeVideo}
                  onClearVideo={handleClearVideo}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={handleTimeUpdate}
                  onSeek={handleSeek}
                />

                <div className="right-stack">
                  <AnalysisProgressCard
                    phase={phase}
                    uploadProgress={uploadProgress}
                    failedStage={failedStage}
                    errorMessage={analysisError}
                    aggregationStatus={detectionResult?.aggregation_status}
                  />
                  <DetectionResultCard
                    detectionResult={detectionResult}
                    isAnalyzing={isAnalyzing}
                    phase={phase}
                    errorMessage={analysisError}
                  />
                </div>
              </div>

              <div className="lower-grid">
                <div className="lower-left">
                  <SuspiciousTimelineCard
                    hasVideo={Boolean(videoUrl) && previewMatchesDisplayed}
                    isPlaying={isPlaying}
                    currentTime={currentTime}
                    duration={duration}
                    detectionResult={detectionResult}
                    phase={phase}
                    suspiciousThreshold={suspiciousThreshold}
                    onTogglePlay={handleTogglePlay}
                    onSeekPct={handleSeekPct}
                    onSeekSeconds={handleSeek}
                  />
                  <FrameEvidenceCard
                    detectionResult={detectionResult}
                    phase={phase}
                    suspiciousThreshold={suspiciousThreshold}
                    hasVideo={Boolean(videoUrl) && previewMatchesDisplayed}
                    onSeekSeconds={handleSeek}
                  />
                </div>

                <VideoDetailsCard
                  videoFile={videoFile}
                  duration={duration}
                  dimensions={dimensions}
                  uploadResult={uploadResult}
                  detectionResult={detectionResult}
                />
              </div>
            </>
          ) : (
            <SecondaryView
              viewId={activeView}
              healthData={healthData}
              healthState={healthState}
              healthError={healthError}
              lastSuccessAt={lastHealthSuccessAt}
              lastCheckedAt={lastHealthCheckedAt}
              onRefreshHealth={refreshHealth}
              historyItems={historyItems}
              currentReportEntry={currentEntry}
              onOpenHistoryItem={handleOpenHistoryItem}
              onBackToAnalysis={() => setActiveView("new-analysis")}
            />
          )}
        </main>
      </div>
    </div>
  );
}
