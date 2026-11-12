import type { Box, DetObject, FrameRecord, Lane } from '../api/types';

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}
export interface Fit extends Rect {
  scale: number;
}
export interface Size {
  w: number;
  h: number;
}

/** Rect occupied by a src-sized image inside a dst-sized box with object-fit: contain. */
export function containFit(src: Size, dst: Size): Fit {
  if (src.w <= 0 || src.h <= 0 || dst.w <= 0 || dst.h <= 0) {
    return { x: 0, y: 0, w: 0, h: 0, scale: 0 };
  }
  const scale = Math.min(dst.w / src.w, dst.h / src.h);
  const w = src.w * scale;
  const h = src.h * scale;
  return { x: (dst.w - w) / 2, y: (dst.h - h) / 2, w, h, scale };
}

export function mapPoint(p: [number, number], fit: Fit): [number, number] {
  return [fit.x + p[0] * fit.scale, fit.y + p[1] * fit.scale];
}

export function mapBox(box: Box, fit: Fit): Rect {
  const [x1, y1, x2, y2] = box;
  return {
    x: fit.x + Math.min(x1, x2) * fit.scale,
    y: fit.y + Math.min(y1, y2) * fit.scale,
    w: Math.abs(x2 - x1) * fit.scale,
    h: Math.abs(y2 - y1) * fit.scale,
  };
}

export function mapLane(lane: Lane, fit: Fit): [number, number][] {
  return lane.map((p) => mapPoint(p, fit));
}

/** Inverse of mapPoint: canvas point -> source-image pixel. */
export function unmapPoint(p: [number, number], fit: Fit): [number, number] {
  if (fit.scale === 0) return [0, 0];
  return [(p[0] - fit.x) / fit.scale, (p[1] - fit.y) / fit.scale];
}

/** Smallest-area object whose mapped box contains the canvas point (the one drawn "on top"). */
export function hitTest(objects: DetObject[], p: [number, number], fit: Fit): DetObject | null {
  let best: DetObject | null = null;
  let bestArea = Infinity;
  for (const o of objects) {
    const r = mapBox(o.box, fit);
    if (p[0] >= r.x && p[0] <= r.x + r.w && p[1] >= r.y && p[1] <= r.y + r.h) {
      const area = r.w * r.h;
      if (area < bestArea) {
        best = o;
        bestArea = area;
      }
    }
  }
  return best;
}

/**
 * Index of the record shown at time t: the last record with t_s <= t (clamped to the ends).
 * Records must be sorted by t_s ascending. Binary search: O(log n).
 */
export function findRecordIndex(records: Pick<FrameRecord, 't_s'>[], t: number): number {
  if (records.length === 0) return -1;
  if (t <= records[0].t_s) return 0;
  let lo = 0;
  let hi = records.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (records[mid].t_s <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function formatMeters(z: number | null): string {
  return z === null || !Number.isFinite(z) ? '—' : `${z.toFixed(1)} m`;
}

export function formatTtc(ttc: number | null): string {
  return ttc === null || !Number.isFinite(ttc) ? '—' : `${ttc.toFixed(1)} s`;
}

export function formatClock(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${String(m).padStart(2, '0')}:${r.toFixed(2).padStart(5, '0')}`;
}
