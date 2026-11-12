import { useState } from 'react';
import { postFeedback } from '../api/client';
import type { Level, Thumbs } from '../api/types';
import { LEVEL_LABEL } from '../lib/levels';
import { Icon } from './Icon';

type Send = { state: 'idle' } | { state: 'sending' } | { state: 'ok'; msg: string } | { state: 'error'; msg: string };

const LEVELS: Level[] = [0, 1, 2];

function SendStatus({ s }: { s: Send }) {
  if (s.state === 'ok') return <span className="ok-text" role="status">{s.msg}</span>;
  if (s.state === 'error') return <span className="err-text" role="alert">{s.msg}</span>;
  if (s.state === 'sending') return <span className="muted" role="status">Đang gửi…</span>;
  return null;
}

/** Overall rating of a whole item. Remount with a new key per item. */
export function ThumbsForm({ itemId }: { itemId: string }) {
  const [thumbs, setThumbs] = useState<Thumbs>(null);
  const [send, setSend] = useState<Send>({ state: 'idle' });

  const choose = async (next: 'up' | 'down') => {
    const value: Thumbs = thumbs === next ? null : next;
    setSend({ state: 'sending' });
    try {
      await postFeedback({ item_id: itemId, thumbs: value });
      setThumbs(value);
      setSend({ state: 'ok', msg: value ? 'Đã ghi nhận đánh giá.' : 'Đã bỏ đánh giá.' });
    } catch (e) {
      setSend({ state: 'error', msg: `Gửi thất bại: ${e instanceof Error ? e.message : 'lỗi không rõ'}` });
    }
  };

  return (
    <div className="fb-block">
      <h3>Đánh giá kết quả</h3>
      <div className="thumbs">
        <button type="button" className="btn thumb" aria-pressed={thumbs === 'up'} onClick={() => choose('up')}>
          <Icon name="up" /> Tốt
        </button>
        <button type="button" className="btn thumb down" aria-pressed={thumbs === 'down'} onClick={() => choose('down')}>
          <Icon name="down" /> Chưa đúng
        </button>
        <SendStatus s={send} />
      </div>
    </div>
  );
}

interface GtProps {
  itemId: string;
  /** Set for video jobs: feedback targets this frame. */
  frameIndex?: number;
  predicted: Level;
  wrongIds: number[];
  onClearWrong: () => void;
}

/** Ground-truth edit for one frame. Remount per (item, frame) with a key. */
export function GroundTruthForm({ itemId, frameIndex, predicted, wrongIds, onClearWrong }: GtProps) {
  const [level, setLevel] = useState<Level | null>(null);
  const [note, setNote] = useState('');
  const [send, setSend] = useState<Send>({ state: 'idle' });

  const corrected = level !== null && level !== predicted ? level : null;
  const dirty = corrected !== null || wrongIds.length > 0 || note.trim() !== '';

  const submit = async () => {
    setSend({ state: 'sending' });
    try {
      await postFeedback({
        item_id: itemId,
        ...(frameIndex !== undefined && { frame_index: frameIndex }),
        ...(corrected !== null && { corrected_level: corrected }),
        ...(wrongIds.length > 0 && { wrong_track_ids: wrongIds }),
        ...(note.trim() && { note: note.trim() }),
      });
      setSend({ state: 'ok', msg: 'Đã lưu ground truth.' });
    } catch (e) {
      setSend({ state: 'error', msg: `Gửi thất bại: ${e instanceof Error ? e.message : 'lỗi không rõ'}` });
    }
  };

  return (
    <div className="fb-block">
      <h3>Sửa ground truth{frameIndex !== undefined ? ` · khung ${frameIndex + 1}` : ''}</h3>
      <fieldset className="levels">
        <legend>Mức cảnh báo đúng</legend>
        {LEVELS.map((l) => (
          <label key={l} className={`radio lvl-${l}`}>
            <input type="radio" name={`lvl-${itemId}`} checked={(level ?? predicted) === l} onChange={() => setLevel(l)} />
            <span>
              {LEVEL_LABEL[l]}
              {l === predicted && <em> (mô hình)</em>}
            </span>
          </label>
        ))}
      </fieldset>
      <div className="wrong-row">
        <span className="muted">Khung sai:</span>
        {wrongIds.length === 0 ? (
          <span className="muted">chưa chọn (nhấp khung trên video hoặc tick cột “Sai”)</span>
        ) : (
          <>
            {wrongIds.map((id) => (
              <span key={id} className="chip mono">#{id}</span>
            ))}
            <button type="button" className="link-btn" onClick={onClearWrong}>Bỏ chọn</button>
          </>
        )}
      </div>
      <label className="field">
        <span>Ghi chú</span>
        <textarea rows={2} value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} placeholder="Ví dụ: xe phía trước ở làn bên, không nên cảnh báo" />
      </label>
      <div className="thumbs">
        <button type="button" className="btn primary" disabled={!dirty || send.state === 'sending'} onClick={submit}>
          <Icon name="check" /> Gửi phản hồi
        </button>
        <SendStatus s={send} />
      </div>
    </div>
  );
}
