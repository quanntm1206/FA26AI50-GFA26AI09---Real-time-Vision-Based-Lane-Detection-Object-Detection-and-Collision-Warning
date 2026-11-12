import { useEffect, useRef, useState } from 'react';
import type { DetObject, Lane } from '../api/types';
import { LEVEL_COLOR } from '../lib/levels';
import { containFit, formatMeters, formatTtc, hitTest, mapBox, mapLane, type Fit, type Size } from '../lib/overlay';

export interface OverlayFrame {
  objects: DetObject[];
  lanes: Lane[];
}

interface Props {
  frame: OverlayFrame | null;
  /** Source pixel size the coordinates refer to (video/image native size). */
  srcSize: Size;
  wrongIds: ReadonlySet<number>;
  onPick?: (trackId: number) => void;
}

const LANE_COLOR = '#5cc8ff';

function draw(ctx: CanvasRenderingContext2D, cssW: number, cssH: number, fit: Fit, f: OverlayFrame, wrong: ReadonlySet<number>) {
  ctx.clearRect(0, 0, cssW, cssH);
  if (fit.scale === 0) return;

  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = LANE_COLOR;
  ctx.globalAlpha = 0.9;
  for (const lane of f.lanes) {
    const pts = mapLane(lane, fit);
    if (pts.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  ctx.font = '600 12px ui-monospace, SFMono-Regular, Consolas, monospace';
  ctx.textBaseline = 'middle';
  for (const o of f.objects) {
    const r = mapBox(o.box, fit);
    const isWrong = wrong.has(o.track_id);
    const color = isWrong ? '#8b95a3' : LEVEL_COLOR[o.level];
    ctx.strokeStyle = color;
    ctx.lineWidth = o.level === 2 && !isWrong ? 3 : 2;
    ctx.setLineDash(isWrong ? [6, 4] : []);
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.setLineDash([]);

    const label = `#${o.track_id} ${o.cls} · ${formatMeters(o.z_m)} · TTC ${formatTtc(o.ttc_s)}${isWrong ? ' · SAI' : ''}`;
    const tw = ctx.measureText(label).width + 12;
    const lh = 20;
    const ly = r.y - lh >= 0 ? r.y - lh : r.y;
    const lx = Math.min(Math.max(0, r.x), Math.max(0, cssW - tw));
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, tw, lh);
    ctx.fillStyle = '#0b0e12';
    ctx.fillText(label, lx + 6, ly + lh / 2 + 0.5);
  }
}

/** Transparent canvas stacked over the media element; redraws from records, never from pixels. */
export function OverlayCanvas({ frame, srcSize, wrongIds, onPick }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [box, setBox] = useState<Size>({ w: 0, h: 0 });

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setBox({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = containFit(srcSize, box);

  useEffect(() => {
    const c = canvasRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx || box.w === 0) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(box.w * dpr);
    c.height = Math.round(box.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (frame) draw(ctx, box.w, box.h, fit, frame, wrongIds);
    else ctx.clearRect(0, 0, box.w, box.h);
  });

  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!frame || !onPick) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const hit = hitTest(frame.objects, [e.clientX - rect.left, e.clientY - rect.top], fit);
    if (hit) onPick(hit.track_id);
  };

  return (
    <div ref={wrapRef} className="overlay-wrap">
      <canvas ref={canvasRef} className="overlay-canvas" onClick={onClick} aria-label="Lớp phủ khung phát hiện" />
    </div>
  );
}
