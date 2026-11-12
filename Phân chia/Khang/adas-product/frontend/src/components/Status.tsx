import type { ReactNode } from 'react';
import type { Level } from '../api/types';
import { LEVEL_EN, LEVEL_LABEL } from '../lib/levels';

export function LevelBadge({ level }: { level: Level | null | undefined }) {
  if (level === null || level === undefined) return <span className="muted">—</span>;
  return (
    <span className={`badge lvl-${level}`}>
      <span className="dot" aria-hidden="true" />
      {LEVEL_LABEL[level]}
    </span>
  );
}

export function FcwBanner({ level, fucStatus, ms, msDetail }: { level: Level; fucStatus?: string; ms?: number | null; msDetail?: Record<string, number> }) {
  return (
    <div className={`fcw lvl-${level}`} role="status" aria-live="polite">
      <div className="fcw-main">
        <span className="fcw-kicker">Cảnh báo va chạm phía trước (FCW)</span>
        <span className="fcw-level">
          {LEVEL_LABEL[level]} <span className="fcw-en">/ {LEVEL_EN[level]}</span>
        </span>
      </div>
      <div className="fcw-meta">
        {fucStatus && (
          <span className="badge neutral" title="Trạng thái FUC">
            FUC: <strong className="mono">{fucStatus}</strong>
          </span>
        )}
        {ms != null && (
          <span className="mono muted" title={msDetail ? Object.entries(msDetail).map(([k, v]) => `${k}: ${v.toFixed(1)} ms`).join(', ') : undefined}>
            {ms.toFixed(0)} ms
          </span>
        )}
      </div>
    </div>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <div className="state" role="status">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorState({ title, detail, action }: { title: string; detail?: string | null; action?: ReactNode }) {
  return (
    <div className="state error" role="alert">
      <strong>{title}</strong>
      {detail && <span className="muted">{detail}</span>}
      {action}
    </div>
  );
}

export function EmptyState({ title, detail, action }: { title: string; detail?: string; action?: ReactNode }) {
  return (
    <div className="state">
      <strong>{title}</strong>
      {detail && <span className="muted">{detail}</span>}
      {action}
    </div>
  );
}
