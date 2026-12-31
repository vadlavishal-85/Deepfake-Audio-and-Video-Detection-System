import { MenuIcon, VideoCameraIcon } from "./Icons.jsx";

export default function TopHeader({ title, subtitle, healthState, onOpenMenu }) {
  const pillClass =
    healthState === "ok"
      ? "mode-pill mode-pill--online"
      : healthState === "degraded"
      ? "mode-pill mode-pill--degraded"
      : healthState === "offline"
      ? "mode-pill mode-pill--offline"
      : "mode-pill";

  const pillLabel =
    healthState === "ok"
      ? "Backend Online · Ready"
      : healthState === "degraded"
      ? "Backend Degraded"
      : healthState === "offline"
      ? "Backend Offline"
      : "Checking Backend…";

  return (
    <header className="top-header">
      <div className="top-header__left">
        <button
          type="button"
          className="menu-toggle"
          onClick={onOpenMenu}
          aria-label="Open navigation menu"
        >
          <MenuIcon size={20} />
        </button>
        <div className="top-header__icon" aria-hidden="true">
          <VideoCameraIcon size={24} />
        </div>
        <div className="top-header__titles">
          <h1 className="top-header__heading">{title}</h1>
          <p className="top-header__subtitle">{subtitle}</p>
        </div>
      </div>

      <div className="top-header__right">
        <span className={pillClass} role="status">
          <span className="mode-pill__dot" aria-hidden="true" />
          {pillLabel}
        </span>
      </div>

      <svg
        className="top-header__wave"
        viewBox="0 0 600 90"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <path
          d="M0 70 C 120 10, 260 95, 420 35 C 500 5, 555 25, 600 12 L 600 0 L 0 0 Z"
          fill="#EDE9FE"
          fillOpacity="0.65"
        />
        <path
          d="M120 85 C 240 25, 380 90, 520 28 C 560 12, 585 18, 600 16"
          stroke="#C4B5FD"
          strokeWidth="2"
          fill="none"
          strokeOpacity="0.55"
        />
      </svg>
    </header>
  );
}
