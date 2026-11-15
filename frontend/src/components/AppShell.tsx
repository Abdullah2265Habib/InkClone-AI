import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";

import { useAsync } from "../hooks/useJob";
import { api } from "../services/api";
import { formatBytes } from "../services/format";
import { StatusBadge } from "./ui";

const NAV = [
  { to: "/", label: "Studio", icon: "✎", end: true },
  { to: "/generate", label: "Generate", icon: "❯" },
  { to: "/documents", label: "Documents", icon: "▤" },
  { to: "/settings", label: "Settings", icon: "⚙" },
];

export function AppShell() {
  const { data: health } = useAsync(() => api.health(), []);
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  const free = health?.storage.free_bytes;

  return (
    <div className={`shell ${menuOpen ? "shell--menu-open" : ""}`}>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <aside className="sidebar">
        <div className="brand">
          <span className="brand__mark" aria-hidden="true">
            Ic
          </span>
          <span>
            <span className="brand__name">InkClone</span>
            <span className="brand__tag">local handwriting studio</span>
          </span>
        </div>

        <nav className="nav" aria-label="Main">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `nav__link ${isActive ? "nav__link--active" : ""}`}
            >
              <span className="nav__icon" aria-hidden="true">
                {item.icon}
              </span>
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar__footer">
          <div className="sidebar__status">
            <span className="sidebar__status-label">Everything stays on this machine</span>
            {health ? (
              <StatusBadge
                status={health.status === "ok" ? "ready" : "failed"}
                label={health.status === "ok" ? "Storage ready" : "Storage degraded"}
              />
            ) : (
              <StatusBadge status="queued" label="Checking storage" />
            )}
          </div>
          <dl className="sidebar__facts">
            <div>
              <dt>Free disk</dt>
              <dd>{free === undefined ? "—" : formatBytes(free)}</dd>
            </div>
            <div>
              <dt>Training on</dt>
              <dd title={health?.compute?.name}>
                {health?.compute
                  ? health.compute.kind === "cpu"
                    ? `CPU · ${health.compute.threads} threads`
                    : `GPU · ${health.compute.kind.toUpperCase()}`
                  : "—"}
              </dd>
            </div>
          </dl>
          <p className="sidebar__version">InkClone {health?.version ?? "1.0.0"}</p>
        </div>
      </aside>

      <div className="main-column">
        <button
          type="button"
          className="menu-button"
          onClick={() => setMenuOpen((value) => !value)}
          aria-expanded={menuOpen}
          aria-controls="main"
        >
          {menuOpen ? "Close menu" : "Menu"}
        </button>
        <main id="main" className="main">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
