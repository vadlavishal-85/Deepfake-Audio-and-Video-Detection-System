import {
  AiChipBadge,
  ClockIcon,
  CloseIcon,
  FaceScanIcon,
  FilmIcon,
  HomeIcon,
  InfoIcon,
  PulseIcon,
  RealReelLogoMark,
  ReportIcon,
} from "./Icons.jsx";
import { NAV_ITEMS, PLACEHOLDER_CAPABILITIES } from "../data/placeholders.js";

const NAV_ICON_MAP = {
  "new-analysis": HomeIcon,
  history: ClockIcon,
  reports: ReportIcon,
  "system-status": PulseIcon,
  about: InfoIcon,
};

const CAPABILITY_ICON_MAP = {
  face: FaceScanIcon,
  frame: FilmIcon,
  video: PulseIcon,
  interval: ReportIcon,
};

export default function Sidebar({ activeView, onSelectView, isOpen, onClose }) {
  return (
    <>
      {isOpen && (
        <div
          className="sidebar-backdrop"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside className={`sidebar ${isOpen ? "sidebar--open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar__top">
          <div className="brand">
            <RealReelLogoMark size={38} />
            <div className="brand__text">
              <span className="brand__name">REALREEL</span>
              <span className="brand__tagline">Video Deepfake Detection</span>
            </div>
          </div>
          <button
            type="button"
            className="sidebar__close"
            onClick={onClose}
            aria-label="Close navigation menu"
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = NAV_ICON_MAP[item.id] || HomeIcon;
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${isActive ? "nav-item--active" : ""}`}
                onClick={() => {
                  onSelectView(item.id);
                  onClose();
                }}
                aria-current={isActive ? "page" : undefined}
              >
                <span className="nav-item__icon">
                  <Icon size={18} />
                </span>
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar__footer-card">
          <div className="sidebar__chip">
            <AiChipBadge />
          </div>
          <div className="capability-panel">
            {PLACEHOLDER_CAPABILITIES.map((cap) => {
              const CapIcon = CAPABILITY_ICON_MAP[cap.id] || FilmIcon;
              return (
                <div key={cap.id} className="capability-row">
                  <span className="capability-row__icon">
                    <CapIcon size={14} />
                  </span>
                  <span>{cap.label}</span>
                </div>
              );
            })}
          </div>
          <p className="sidebar__modality-note">Video-only analysis pipeline</p>
        </div>
      </aside>
    </>
  );
}
