import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { getHistory } from '../api/client';
import type { HistoryItem } from '../api/types';
import { EmptyState, ErrorState, LevelBadge, Spinner } from '../components/Status';
import { asLevel } from '../lib/levels';

/** Rows requested from the gateway (capacity constant). */
export const HISTORY_LIMIT = 100;

export function feedbackLabel(f: unknown): string {
  if (f === 'up') return 'Tốt';
  if (f === 'down') return 'Chưa đúng';
  if (f === null || f === undefined || f === '') return '—';
  return 'Đã sửa';
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('vi-VN');
}

export function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  const reload = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    getHistory(HISTORY_LIMIT, ctrl.signal)
      .then(setItems)
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e instanceof Error ? e.message : 'lỗi không rõ');
      });
    return () => ctrl.abort();
  }, [tick]);

  return (
    <section className="page">
      <header className="page-head">
        <h1>Lịch sử dự đoán</h1>
        <button type="button" className="btn" onClick={reload}>Làm mới</button>
      </header>

      {error ? (
        <ErrorState title="Không tải được lịch sử" detail={error} action={<button className="btn" onClick={reload}>Thử lại</button>} />
      ) : !items ? (
        <Spinner label="Đang tải lịch sử…" />
      ) : items.length === 0 ? (
        <EmptyState title="Chưa có dự đoán nào" detail="Tải lên ảnh hoặc video để bắt đầu." action={<Link to="/" className="btn primary">Tải lên</Link>} />
      ) : (
        <div className="card flush table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Thời gian</th>
                <th>Loại</th>
                <th>Tệp</th>
                <th>Mức cảnh báo</th>
                <th>Phản hồi</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((it) => (
                <tr key={`${it.kind}:${it.id}`}>
                  <td className="mono">{formatTime(it.created_at)}</td>
                  <td>{it.kind === 'job' ? 'Video' : 'Ảnh'}</td>
                  <td className="ellipsis cell-file" title={it.filename ?? undefined}>{it.filename ?? "—"}</td>
                  <td><LevelBadge level={asLevel(it.fcw_level)} /></td>
                  <td>{feedbackLabel(it.feedback)}</td>
                  <td className="num"><Link className="btn small-btn" to={`/result/${it.kind}/${encodeURIComponent(it.id)}`}>Mở lại</Link></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
