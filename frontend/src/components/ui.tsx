import type { ReactNode } from "react";

import { titleCase } from "../services/format";

/* ------------------------------------------------------------------ badges */

type Tone = "ok" | "busy" | "warn" | "bad" | "neutral";

const TONES: Record<string, Tone> = {
  ready: "ok",
  succeeded: "ok",
  processed: "ok",
  baseline: "ok",
  trained: "ok",
  review: "warn",
  queued: "busy",
  running: "busy",
  processing: "busy",
  generating: "busy",
  uploading: "busy",
  failed: "bad",
  cancelled: "bad",
  insufficient: "bad",
  unavailable: "bad",
  draft: "neutral",
  untrained: "neutral",
  included: "ok",
  excluded: "neutral",
};

export function StatusBadge({
  status,
  label,
  tone,
}: {
  status: string;
  label?: string;
  tone?: Tone;
}) {
  const resolved = tone ?? TONES[status] ?? "neutral";
  return (
    <span className={`badge badge--${resolved}`} data-tone={resolved}>
      <span className="badge__dot" aria-hidden="true" />
      {label ?? titleCase(status)}
    </span>
  );
}

/* ---------------------------------------------------------------- progress */

export function ProgressBar({
  value,
  label,
  stage,
  compact = false,
}: {
  value: number;
  label?: string;
  stage?: string;
  compact?: boolean;
}) {
  const percent = Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className={`progress ${compact ? "progress--compact" : ""}`}>
      {(label || stage) && (
        <div className="progress__meta">
          <span>{label}</span>
          <span className="progress__stage">{stage}</span>
        </div>
      )}
      <div
        className="progress__track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-label={label ?? "Progress"}
      >
        <div className="progress__fill" style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}

/* ----------------------------------------------------------------- notices */

export function Notice({
  tone = "info",
  title,
  children,
  onClose,
  action,
}: {
  tone?: "info" | "success" | "warning" | "danger";
  title?: string;
  children?: ReactNode;
  onClose?: () => void;
  action?: ReactNode;
}) {
  return (
    <div className={`notice notice--${tone}`} role={tone === "danger" ? "alert" : "status"}>
      <div className="notice__body">
        {title && <strong className="notice__title">{title}</strong>}
        {children && <div className="notice__text">{children}</div>}
      </div>
      {action}
      {onClose && (
        <button type="button" className="icon-button" onClick={onClose} aria-label="Dismiss">
          ×
        </button>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------- cards */

export function StatCard({
  label,
  value,
  hint,
  accent,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  accent?: boolean;
}) {
  return (
    <div className={`stat ${accent ? "stat--accent" : ""}`}>
      <span className="stat__label">{label}</span>
      <span className="stat__value">{value}</span>
      {hint && <span className="stat__hint">{hint}</span>}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty__mark" aria-hidden="true">
        ✎
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string;
  title: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {description && <p className="page-header__description">{description}</p>}
      </div>
      {actions && <div className="page-header__actions">{actions}</div>}
    </header>
  );
}

/* ------------------------------------------------------------------ dialog */

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
  children,
}: {
  open: boolean;
  title: string;
  description?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
  children?: ReactNode;
}) {
  if (!open) return null;
  return (
    <div className="overlay" role="presentation" onClick={onCancel}>
      <div
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={(event) => event.stopPropagation()}
      >
        <h2>{title}</h2>
        {description && <p className="dialog__description">{description}</p>}
        {children}
        <div className="dialog__actions">
          <button type="button" className="button button--ghost" onClick={onCancel} disabled={busy}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`button ${danger ? "button--danger" : "button--primary"}`}
            onClick={onConfirm}
            disabled={busy}
          >
            {busy ? "Working…" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ spinner */

export function Loading({ label = "Loading local data" }: { label?: string }) {
  return (
    <div className="loading" role="status">
      <span className="loading__spinner" aria-hidden="true" />
      {label}
    </div>
  );
}
