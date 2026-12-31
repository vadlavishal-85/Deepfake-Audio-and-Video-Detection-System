import { useEffect, useRef, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import TopHeader from "./components/TopHeader.jsx";
import VideoPlayerCard from "./components/VideoPlayerCard.jsx";
import AnalysisProgressCard from "./components/AnalysisProgressCard.jsx";
import DetectionResultCard from "./components/DetectionResultCard.jsx";
import SuspiciousTimelineCard from "./components/SuspiciousTimelineCard.jsx";
import FrameEvidenceCard from "./components/FrameEvidenceCard.jsx";
import VideoDetailsCard from "./components/VideoDetailsCard.jsx";
import SecondaryView from "./components/SecondaryView.jsx";

const HEADER_META = {
  "new-analysis": {
    title: "Forensic Video Analysis",
    subtitle: "AI-powered deepfake detection and evidence analysis",
  },
  history: {
    title: "Analysis History",
    subtitle: "Previous video-only forensic runs",
  },
  reports: {
    title: "Reports",
    subtitle: "Structured deepfake evidence summaries",
  },
  "system-status": {
    title: "System Status",
    subtitle: "Backend pipeline and model readiness overview",
  },
  about: {
    title: "About REALREEL",
    subtitle: "Video-only deepfake detection system overview",
  },
};

export default function App() {
  const [activeView, setActiveView] = useState("new-analysis");
  const [menuOpen, setMenuOpen] = useState(false);

  // Local client-side video preview state (no backend upload or inference in Phase 10)
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const videoRef = useRef(null);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleSelectLocalVideo = (file) => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const nextUrl = URL.createObjectURL(file);
    setVideoFile(file);
    setVideoUrl(nextUrl);
    setDuration(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setDimensions({ width: 0, height: 0 });
  };

  const handleClearVideo = () => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setVideoFile(null);
    setVideoUrl(null);
    setDuration(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setDimensions({ width: 0, height: 0 });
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
                  onSelectLocalVideo={handleSelectLocalVideo}
                  onClearVideo={handleClearVideo}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={handleTimeUpdate}
                  onSeek={handleSeek}
                />

                <div className="right-stack">
                  <AnalysisProgressCard />
                  <DetectionResultCard />
                </div>
              </div>

              <div className="lower-grid">
                <div className="lower-left">
                  <SuspiciousTimelineCard
                    hasVideo={Boolean(videoUrl)}
                    isPlaying={isPlaying}
                    currentTime={currentTime}
                    duration={duration}
                    onTogglePlay={handleTogglePlay}
                    onSeekPct={handleSeekPct}
                  />
                  <FrameEvidenceCard />
                </div>

                <VideoDetailsCard
                  videoFile={videoFile}
                  duration={duration}
                  dimensions={dimensions}
                />
              </div>
            </>
          ) : (
            <SecondaryView
              viewId={activeView}
              onBackToAnalysis={() => setActiveView("new-analysis")}
            />
          )}
        </main>
      </div>
    </div>
  );
}
