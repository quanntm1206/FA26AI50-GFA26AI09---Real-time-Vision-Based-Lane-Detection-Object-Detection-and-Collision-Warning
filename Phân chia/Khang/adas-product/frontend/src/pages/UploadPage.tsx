import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { createJob, postFrame } from '../api/client';
import { Icon } from '../components/Icon';
import { saveFrame } from '../lib/frameCache';
import { useJobPoll } from '../lib/useJobPoll';
import { formatBytes, validateFile, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, type MediaKind } from '../lib/validate';

const STATUS_VI = { queued: 'Đang xếp hàng', running: 'Đang phân tích', done: 'Hoàn tất', error: 'Lỗi' } as const;

export function UploadPage() {
  const nav = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [kind, setKind] = useState<MediaKind | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const { job, error: pollError } = useJobPoll(jobId);

  useEffect(() => {
    if (jobId && job?.status === 'done') nav(`/result/job/${encodeURIComponent(jobId)}`);
  }, [job?.status, jobId, nav]);

  const pick = (f: File | undefined) => {
    if (!f) return;
    const v = validateFile(f);
    setJobId(null);
    if (!v.ok) {
      setFile(null);
      setKind(null);
      setError(v.error ?? 'Tệp không hợp lệ.');
      return;
    }
    setError(null);
    setFile(f);
    setKind(v.kind ?? null);
  };

  const run = async () => {
    if (!file || !kind) return;
    setError(null);
    setUploading(true);
    try {
      if (kind === 'image') {
        const result = await postFrame(file);
        await saveFrame(file, result);
        nav(`/result/frame/${encodeURIComponent(result.frame_id)}`);
      } else {
        setJobId(await createJob(file));
      }
    } catch (e) {
      setError(`Tải lên thất bại: ${e instanceof Error ? e.message : 'lỗi không rõ'}`);
    } finally {
      setUploading(false);
    }
  };

  const busy = uploading || (jobId !== null && job?.status !== 'error' && !pollError);
  const failed = job?.status === 'error' ? (job.error ?? 'Gateway báo lỗi khi xử lý video.') : pollError;
  const pct = Math.round((job?.progress ?? 0) * 100);

  return (
    <section className="page narrow">
      <h1>Phân tích cảnh lái xe</h1>
      <p className="lede">Tải lên một ảnh hoặc đoạn video từ camera hành trình. Hệ thống phát hiện làn đường, đối tượng, tính khoảng cách, TTC và mức cảnh báo va chạm.</p>

      <div
        className={`drop${dragging ? ' over' : ''}${busy ? ' disabled' : ''}`}
        role="button"
        tabIndex={busy ? -1 : 0}
        aria-disabled={busy}
        aria-label="Vùng kéo thả tệp. Nhấn Enter để chọn tệp."
        onClick={() => !busy && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (!busy && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (!busy) pick(e.dataTransfer.files[0]);
        }}
      >
        <Icon name="upload" size={32} />
        <strong>Kéo thả tệp vào đây, hoặc nhấn để chọn</strong>
        <span className="muted">
          Ảnh JPG/PNG tối đa {formatBytes(MAX_IMAGE_BYTES)} · Video MP4 tối đa {formatBytes(MAX_VIDEO_BYTES)}
        </span>
        <input
          ref={inputRef}
          type="file"
          hidden
          accept="image/jpeg,image/png,video/mp4,.mp4,.jpg,.jpeg,.png"
          onChange={(e) => {
            pick(e.target.files?.[0]);
            e.target.value = '';
          }}
        />
      </div>

      {error && <p className="err-text" role="alert">{error}</p>}

      {file && (
        <div className="card file-card">
          <div>
            <div className="file-name">{file.name}</div>
            <div className="muted mono">
              {kind === 'video' ? 'Video' : 'Ảnh'} · {formatBytes(file.size)}
            </div>
          </div>
          <button type="button" className="btn primary" disabled={busy} onClick={run}>
            {uploading ? 'Đang tải lên…' : kind === 'video' ? 'Tải lên & phân tích' : 'Phân tích ảnh'}
          </button>
        </div>
      )}

      {jobId && !failed && (
        <div className="card" aria-live="polite">
          <div className="progress-head">
            <span>{job ? STATUS_VI[job.status] : 'Đang tải lên…'}</span>
            <span className="mono">{pct}%</span>
          </div>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
            <div className="bar" style={{ width: `${pct}%` }} />
          </div>
          <p className="muted small">Mã tác vụ <span className="mono">{jobId}</span> · tự động mở kết quả khi xong.</p>
        </div>
      )}
      {failed && (
        <div className="card state error" role="alert">
          <strong>Xử lý thất bại</strong>
          <span className="muted">{failed}</span>
          <button type="button" className="btn" onClick={() => { setJobId(null); }}>Thử lại</button>
        </div>
      )}
    </section>
  );
}
