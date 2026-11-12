import { useCallback, useEffect, useRef, useState } from 'react';
import type { FrameRecord } from '../api/types';
import { findRecordIndex, formatClock } from '../lib/overlay';
import { OverlayCanvas } from './OverlayCanvas';
import { Icon } from './Icon';

/** Seek a hair past t_s so float rounding in currentTime cannot land on the previous record. */
const SEEK_EPS = 1e-3;

interface Props {
  kind: 'image' | 'video';
  src: string;
  records: FrameRecord[];
  wrongIds: ReadonlySet<number>;
  onToggleWrong: (trackId: number) => void;
  onIndexChange: (index: number) => void;
}

export function MediaViewer({ kind, src, records, wrongIds, onToggleWrong, onIndexChange }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [native, setNative] = useState({ w: 0, h: 0 });
  const [mediaError, setMediaError] = useState(false);

  const idx = Math.max(0, findRecordIndex(records, time));
  const rec = records[idx] ?? null;

  useEffect(() => {
    onIndexChange(idx);
  }, [idx, onIndexChange]);

  // Keep the overlay locked to the video clock while playing (rAF), and on seeks when paused.
  useEffect(() => {
    const v = videoRef.current;
    if (kind !== 'video' || !v) return;
    let raf = 0;
    const loop = () => {
      setTime(v.currentTime);
      raf = requestAnimationFrame(loop);
    };
    const onPlay = () => {
      setPlaying(true);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(loop);
    };
    const onPause = () => {
      setPlaying(false);
      cancelAnimationFrame(raf);
      setTime(v.currentTime);
    };
    const onSync = () => setTime(v.currentTime);
    const onMeta = () => setNative({ w: v.videoWidth, h: v.videoHeight });
    v.addEventListener('play', onPlay);
    v.addEventListener('pause', onPause);
    v.addEventListener('ended', onPause);
    v.addEventListener('seeked', onSync);
    v.addEventListener('timeupdate', onSync);
    v.addEventListener('loadedmetadata', onMeta);
    if (v.readyState >= 1) onMeta();
    return () => {
      cancelAnimationFrame(raf);
      v.removeEventListener('play', onPlay);
      v.removeEventListener('pause', onPause);
      v.removeEventListener('ended', onPause);
      v.removeEventListener('seeked', onSync);
      v.removeEventListener('timeupdate', onSync);
      v.removeEventListener('loadedmetadata', onMeta);
    };
  }, [kind, src]);

  const seekToIndex = useCallback(
    (i: number) => {
      const target = records[Math.min(records.length - 1, Math.max(0, i))];
      const v = videoRef.current;
      if (!target || !v) return;
      v.pause();
      v.currentTime = target.t_s + SEEK_EPS;
      setTime(target.t_s + SEEK_EPS);
    },
    [records],
  );

  const srcSize = {
    w: rec?.width ?? native.w,
    h: rec?.height ?? native.h,
  };

  return (
    <div className="viewer">
      <div className="stage">
        {kind === 'image' ? (
          <img
            src={src}
            alt="Ảnh đã phân tích"
            className="media"
            onLoad={(e) => setNative({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            onError={() => setMediaError(true)}
          />
        ) : (
          <video
            ref={videoRef}
            src={src}
            className="media"
            muted
            playsInline
            preload="auto"
            onError={() => setMediaError(true)}
          />
        )}
        <OverlayCanvas frame={rec} srcSize={srcSize} wrongIds={wrongIds} onPick={onToggleWrong} />
        {mediaError && (
          <div className="stage-error" role="alert">
            Không tải được {kind === 'video' ? 'video' : 'ảnh'}. Kết quả phát hiện vẫn hiển thị ở bảng bên dưới.
          </div>
        )}
      </div>

      {kind === 'video' && records.length > 0 && (
        <div className="transport" role="group" aria-label="Điều khiển video">
          <button
            type="button"
            className="btn icon-btn"
            aria-label={playing ? 'Tạm dừng' : 'Phát'}
            onClick={() => {
              const v = videoRef.current;
              if (!v) return;
              if (v.paused) void v.play();
              else v.pause();
            }}
          >
            <Icon name={playing ? 'pause' : 'play'} />
          </button>
          <button type="button" className="btn icon-btn" aria-label="Khung trước" onClick={() => seekToIndex(idx - 1)}>
            <Icon name="prev" />
          </button>
          <button type="button" className="btn icon-btn" aria-label="Khung sau" onClick={() => seekToIndex(idx + 1)}>
            <Icon name="next" />
          </button>
          <input
            type="range"
            className="scrubber"
            aria-label="Thanh tua khung hình"
            min={0}
            max={records.length - 1}
            step={1}
            value={idx}
            onChange={(e) => seekToIndex(Number(e.target.value))}
          />
          <span className="mono clock">
            {formatClock(rec?.t_s ?? 0)} · khung {idx + 1}/{records.length}
          </span>
        </div>
      )}
      <p className="hint">Nhấp vào khung phát hiện để đánh dấu là sai (nhấp lại để bỏ).</p>
    </div>
  );
}
