import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { getAllJobFrames } from '../api/client';
import type { FrameRecord, FrameResult, JobInfo, Level } from '../api/types';
import { GroundTruthForm, ThumbsForm } from '../components/FeedbackPanel';
import { MediaViewer } from '../components/MediaViewer';
import { ObjectTable } from '../components/ObjectTable';
import { EmptyState, ErrorState, FcwBanner, LevelBadge, Spinner } from '../components/Status';
import { loadFrame } from '../lib/frameCache';
import { maxLevel } from '../lib/levels';
import { useJobPoll } from '../lib/useJobPoll';

const STATUS_VI = { queued: 'Đang xếp hàng', running: 'Đang phân tích', done: 'Hoàn tất', error: 'Lỗi' } as const;
const NO_WRONG: ReadonlySet<number> = new Set();

export function ResultPage() {
  const { kind, id } = useParams();
  if (!id || (kind !== 'frame' && kind !== 'job')) {
    return <ErrorState title="Đường dẫn không hợp lệ" action={<Link to="/" className="btn">Về trang tải lên</Link>} />;
  }
  return kind === 'frame' ? <FrameResultView id={id} /> : <JobResultView id={id} />;
}

function frameToRecord(r: FrameResult): FrameRecord {
  return { frame_index: 0, t_s: 0, width: r.width, height: r.height, objects: r.objects, lanes: r.lanes, fcw_level: r.fcw_level, fuc_status: r.fuc_status, ms: r.ms, ms_detail: r.ms_detail };
}

function FrameResultView({ id }: { id: string }) {
  const cached = useMemo(() => loadFrame(id), [id]);
  const records = useMemo(() => (cached ? [frameToRecord(cached.result)] : []), [cached]);
  if (!cached) {
    return (
      <section className="page narrow">
        <EmptyState
          title="Không còn dữ liệu ảnh này"
          detail="Kết quả ảnh chỉ lưu cục bộ trên trình duyệt đã tải lên (gateway chưa có API đọc lại từng ảnh)."
          action={<Link to="/" className="btn primary">Tải ảnh mới</Link>}
        />
      </section>
    );
  }
  return (
    <ResultLayout title={cached.filename} subtitle={`Ảnh · ${id}`} itemId={id} mediaKind="image" src={cached.src} records={records} isJob={false} notSaved={cached.result.history_saved === false} />
  );
}

function JobResultView({ id }: { id: string }) {
  const { job, error: pollError } = useJobPoll(id);
  const [records, setRecords] = useState<FrameRecord[] | null>(null);
  const [framesError, setFramesError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const done = job?.status === 'done';

  useEffect(() => {
    if (!done) return;
    const ctrl = new AbortController();
    setFramesError(null);
    getAllJobFrames(id, ctrl.signal)
      .then((r) => setRecords([...r].sort((a, b) => a.t_s - b.t_s)))
      .catch((e) => {
        if (!ctrl.signal.aborted) setFramesError(e instanceof Error ? e.message : 'lỗi không rõ');
      });
    return () => ctrl.abort();
  }, [done, id, attempt]);

  const back = <Link to="/history" className="btn">Về lịch sử</Link>;
  if (pollError) return <section className="page narrow"><ErrorState title="Không lấy được trạng thái tác vụ" detail={pollError} action={back} /></section>;
  if (!job) return <section className="page narrow"><Spinner label="Đang tải tác vụ…" /></section>;
  if (job.status === 'error') return <section className="page narrow"><ErrorState title="Tác vụ xử lý thất bại" detail={job.error} action={back} /></section>;
  if (!done) {
    const pct = Math.round(job.progress * 100);
    return (
      <section className="page narrow">
        <div className="card" aria-live="polite">
          <div className="progress-head"><span>{STATUS_VI[job.status]}</span><span className="mono">{pct}%</span></div>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}><div className="bar" style={{ width: `${pct}%` }} /></div>
        </div>
      </section>
    );
  }
  if (framesError) {
    return <section className="page narrow"><ErrorState title="Không tải được dữ liệu từng khung" detail={framesError} action={<button className="btn" onClick={() => setAttempt((a) => a + 1)}>Thử lại</button>} /></section>;
  }
  if (!records) return <section className="page narrow"><Spinner label="Đang tải dữ liệu từng khung…" /></section>;
  if (records.length === 0 || !job.video_url) {
    return <section className="page narrow"><EmptyState title="Tác vụ không có dữ liệu" detail="Gateway trả về 0 khung hoặc không có video." action={back} /></section>;
  }
  return (
    <ResultLayout title={`Video ${id}`} subtitle={`${records.length} khung`} itemId={id} mediaKind="video" src={job.video_url} records={records} isJob job={job} />
  );
}

interface LayoutProps {
  title: string;
  subtitle: string;
  itemId: string;
  mediaKind: 'image' | 'video';
  src: string;
  records: FrameRecord[];
  isJob: boolean;
  job?: JobInfo;
  notSaved?: boolean;
}

function ResultLayout({ title, subtitle, itemId, mediaKind, src, records, isJob, job, notSaved }: LayoutProps) {
  const [idx, setIdx] = useState(0);
  const [wrongByFrame, setWrongByFrame] = useState<Record<number, number[]>>({});
  const onIndex = useCallback((i: number) => setIdx(i), []);

  const rec = records[idx] ?? records[0];
  const level: Level = rec.fcw_level ?? maxLevel(rec.objects);
  const wrong = wrongByFrame[rec.frame_index] ?? [];
  const wrongSet = useMemo<ReadonlySet<number>>(() => (wrong.length ? new Set(wrong) : NO_WRONG), [wrong]);

  const toggleWrong = useCallback(
    (trackId: number) =>
      setWrongByFrame((m) => {
        const cur = m[rec.frame_index] ?? [];
        const next = cur.includes(trackId) ? cur.filter((t) => t !== trackId) : [...cur, trackId].sort((a, b) => a - b);
        return { ...m, [rec.frame_index]: next };
      }),
    [rec.frame_index],
  );

  return (
    <section className="page">
      <header className="page-head">
        <div>
          <h1 className="ellipsis">{title}</h1>
          <p className="muted mono">{subtitle}</p>
        </div>
        <Link to="/history" className="btn">Lịch sử</Link>
      </header>

      <FcwBanner level={level} fucStatus={rec.fuc_status} ms={rec.ms} msDetail={rec.ms_detail} />

      {notSaved && <div className="state error" role="status"><strong>Kết quả chưa được lưu vào lịch sử</strong><span className="muted">Cơ sở dữ liệu của gateway tạm thời không khả dụng; kết quả phân tích vẫn hợp lệ.</span></div>}

      {job?.summary && (
        <dl className="stats">
          <div><dt>Sự kiện FCW</dt><dd className="mono">{job.summary.fcw_events}</dd></div>
          <div><dt>Mức cao nhất</dt><dd><LevelBadge level={job.summary.max_level} /></dd></div>
          <div><dt>Độ trễ p50</dt><dd className="mono">{job.summary.ms_p50 == null ? '—' : `${job.summary.ms_p50.toFixed(0)} ms`}</dd></div>
          <div><dt>Số khung</dt><dd className="mono">{job.n_frames ?? '—'}</dd></div>
        </dl>
      )}

      <div className="result-grid">
        <div className="card flush">
          <MediaViewer key={src} kind={mediaKind} src={src} records={records} wrongIds={wrongSet} onToggleWrong={toggleWrong} onIndexChange={onIndex} />
        </div>
        <aside className="side">
          <div className="card">
            <h2>Đối tượng ({rec.objects.length})</h2>
            <ObjectTable objects={rec.objects} wrongIds={wrongSet} onToggleWrong={toggleWrong} />
          </div>
          <div className="card">
            <ThumbsForm key={itemId} itemId={itemId} />
            <GroundTruthForm
              key={`${itemId}:${rec.frame_index}`}
              itemId={itemId}
              frameIndex={isJob ? rec.frame_index : undefined}
              predicted={level}
              wrongIds={wrong}
              onClearWrong={() => setWrongByFrame((m) => ({ ...m, [rec.frame_index]: [] }))}
            />
          </div>
        </aside>
      </div>
    </section>
  );
}
