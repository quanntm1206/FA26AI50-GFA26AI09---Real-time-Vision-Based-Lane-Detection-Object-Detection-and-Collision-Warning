import { describe, expect, it } from 'vitest';
import type { DetObject } from '../api/types';
import {
  containFit,
  findRecordIndex,
  formatClock,
  formatMeters,
  formatTtc,
  hitTest,
  mapBox,
  mapLane,
  mapPoint,
  unmapPoint,
} from './overlay';

const obj = (id: number, box: DetObject['box']): DetObject => ({
  track_id: id,
  cls: 'car',
  conf: 0.9,
  box,
  z_m: 10,
  ttc_s: null,
  level: 0,
  in_path: true,
});

describe('containFit', () => {
  it('letterboxes a 16:9 frame in a square box (bars top/bottom)', () => {
    const f = containFit({ w: 1280, h: 720 }, { w: 640, h: 640 });
    expect(f.scale).toBeCloseTo(0.5);
    expect(f.w).toBeCloseTo(640);
    expect(f.h).toBeCloseTo(360);
    expect(f.x).toBeCloseTo(0);
    expect(f.y).toBeCloseTo(140);
  });

  it('pillarboxes a tall frame in a wide box (bars left/right)', () => {
    const f = containFit({ w: 720, h: 1280 }, { w: 800, h: 640 });
    expect(f.scale).toBeCloseTo(0.5);
    expect(f.w).toBeCloseTo(360);
    expect(f.x).toBeCloseTo(220);
    expect(f.y).toBeCloseTo(0);
  });

  it('returns a zero fit for degenerate sizes', () => {
    expect(containFit({ w: 0, h: 720 }, { w: 100, h: 100 }).scale).toBe(0);
    expect(containFit({ w: 100, h: 100 }, { w: 0, h: 0 }).scale).toBe(0);
  });
});

describe('mapping', () => {
  const fit = containFit({ w: 1280, h: 720 }, { w: 640, h: 640 });

  it('maps a source box into the letterboxed canvas space', () => {
    expect(mapBox([640, 360, 1280, 720], fit)).toEqual({ x: 320, y: 320, w: 320, h: 180 });
  });

  it('normalises swapped corners', () => {
    expect(mapBox([1280, 720, 640, 360], fit)).toEqual({ x: 320, y: 320, w: 320, h: 180 });
  });

  it('maps lane polylines point by point', () => {
    expect(
      mapLane(
        [
          [0, 720],
          [640, 360],
        ],
        fit,
      ),
    ).toEqual([
      [0, 500],
      [320, 320],
    ]);
  });

  it('unmapPoint inverts mapPoint', () => {
    const p: [number, number] = [123.4, 567.8];
    const back = unmapPoint(mapPoint(p, fit), fit);
    expect(back[0]).toBeCloseTo(p[0]);
    expect(back[1]).toBeCloseTo(p[1]);
  });
});

describe('hitTest', () => {
  const fit = containFit({ w: 1000, h: 1000 }, { w: 500, h: 500 });
  const big = obj(1, [0, 0, 1000, 1000]);
  const small = obj(2, [400, 400, 600, 600]);

  it('prefers the smallest box when boxes overlap', () => {
    expect(hitTest([big, small], [250, 250], fit)?.track_id).toBe(2);
  });
  it('returns null outside every box', () => {
    expect(hitTest([small], [10, 10], fit)).toBeNull();
  });
});

describe('findRecordIndex', () => {
  const recs = [0, 0.1, 0.2, 0.3, 0.4].map((t_s) => ({ t_s }));
  it('picks the last record at or before t', () => {
    expect(findRecordIndex(recs, 0.25)).toBe(2);
    expect(findRecordIndex(recs, 0.3)).toBe(3);
  });
  it('clamps to both ends', () => {
    expect(findRecordIndex(recs, -5)).toBe(0);
    expect(findRecordIndex(recs, 99)).toBe(4);
  });
  it('returns -1 for no records', () => {
    expect(findRecordIndex([], 1)).toBe(-1);
  });
});

describe('formatters', () => {
  it('formats distance, TTC and clock', () => {
    expect(formatMeters(12.34)).toBe('12.3 m');
    expect(formatMeters(null)).toBe('—');
    expect(formatTtc(2.26)).toBe('2.3 s');
    expect(formatTtc(null)).toBe('—');
    expect(formatTtc(Infinity)).toBe('—');
    expect(formatClock(65.5)).toBe('01:05.50');
  });
});
