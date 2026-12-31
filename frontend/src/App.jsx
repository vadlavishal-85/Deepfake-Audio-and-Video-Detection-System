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
import {
  checkHealth,
  detectVideo,
  uploadVideo,
  validateVideoFile,
} from "./api/client.js";

const HEADER_META = {
  "new-analysis": {
    title: "Forensic Video Analysis",
    subtitle: "AI-powered deepfake detection and evidence analysis",
  },
  history: {
    title: "Analysis History",
    subtitle: "Completed video-only forensic runs from this session",
  },
  reports: {
    title: "Reports",
    subtitle: "Structured deepfake evidence summaries",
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
  const [historyItems, setHistoryItems] = useState([]);

  const isAnalyzing = phase === "uploading" || phase === "detecting";

  const refreshHealth = useCallback(async () => {
    setHealthState("checking");
    setHealthError(null);
    try {
      const data = await checkHealth();
      setHealthData(data);
      setHealthState(data.status === "ok" ? "ok" : "degraded");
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
      setFailedStage("upload");
      setAnalysisError(err.message || "Video upload failed.");
      setPhase("error");
      return;
    }

    try {
      setPhase("detecting");
      const { classified, result } = await detectVideo(uploaded.video_id);
      setDetectionResult(result);
      setPhase(classified ? "done" : "insufficient");

      if (classified) {
        setHistoryItems((prev) => [
          {
            videoId: uploaded.video_id,
            originalFilename: uploaded.original_filename || videoFile.name,
            completedAt: Date.now(),
            uploadResult: uploaded,
            result,
          },
          ...prev,
        ]);
      }
    } catch (err) {
      setFailedStage("detect");
      setAnalysisError(err.message || "Video detection failed.");
      setPhase("error");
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
    setUploadResult(entry.uploadResult);
    setDetectionResult(entry.result);
    setPhase("done");
    setAnalysisError(null);
    setFailedStage(null);
    setActiveView("new-analysis");
  };

  const suspiciousThreshold =
    healthData?.model_config_summary?.frame_suspiciousness_threshold ?? 0.7;
  const headerInfo = HEADER_META[activeView] || HEADER_META["new-analysis"];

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
                    hasVideo={Boolean(videoUrl)}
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
                    hasVideo={Boolean(videoUrl)}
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
              onRefreshHealth={refreshHealth}
              historyItems={historyItems}
              latestResult={detectionResult}
              onOpenHistoryItem={handleOpenHistoryItem}
              onBackToAnalysis={() => setActiveView("new-analysis")}
            />
          )}
        </main>
      </div>
    </div>
  );
}
