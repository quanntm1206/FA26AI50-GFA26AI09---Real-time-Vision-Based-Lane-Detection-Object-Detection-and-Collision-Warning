import type { DetObject, FrameRecord, FrameResult, Lane, Level } from '../api/types';

/** Synthetic detections for the mock API. Deterministic in (index, t) so tests are stable. */
export const MOCK_W = 1280;
export const MOCK_H = 720;
export const MOCK_FPS = 10;
export const MOCK_DURATION_S = 60;

export function levelFor(z: number, ttc: number | null, inPath: boolean): Level {
  if (!inPath || ttc === null) return 0;
  if (ttc < 1.5 || z < 8) return 2;
  if (ttc < 3.5) return 1;
  return 0;
}

export function mockLanes(w = MOCK_W, h = MOCK_H): Lane[] {
  const horizon = h * 0.58;
  return [
    [
      [w * 0.12, h],
      [w * 0.46, horizon],
    ],
    [
      [w * 0.88, h],
      [w * 0.54, horizon],
    ],
  ];
}

/** t in seconds -> objects. A lead car closes in and recedes in a 20 s loop, others drift. */
export function mockObjects(t: number, w = MOCK_W, h = MOCK_H): DetObject[] {
  const phase = (t % 20) / 20;
  const closing = 1 - Math.abs(2 * phase - 1); // 0..1..0
  const zLead = 32 - closing * 28; // 32 -> 4 -> 32 m
  const ttcLead = closing > 0.5 && phase < 0.5 ? Math.max(0.4, zLead / 8) : null;
  const sLead = 1 / Math.max(zLead, 3);
  const cx = w * 0.5;
  const bw = Math.min(w * 0.4, 700 * sLead * 1.6);
  const bh = bw * 0.75;
  const by2 = h * 0.58 + 340 * sLead;
  const lead: DetObject = {
    track_id: 1,
    cls: 'car',
    conf: 0.93,
    box: [cx - bw / 2, by2 - bh, cx + bw / 2, by2],
    z_m: Math.round(zLead * 10) / 10,
    ttc_s: ttcLead === null ? null : Math.round(ttcLead * 10) / 10,
    level: levelFor(zLead, ttcLead, true),
    in_path: true,
  };
  const side: DetObject = {
    track_id: 2,
    cls: 'truck',
    conf: 0.88,
    box: [w * 0.14, h * 0.5, w * 0.3, h * 0.72],
    z_m: 21.4,
    ttc_s: null,
    level: 0,
    in_path: false,
  };
  const ped: DetObject = {
    track_id: 3,
    cls: 'person',
    conf: 0.71,
    box: [w * 0.74 + Math.sin(t) * 12, h * 0.52, w * 0.78 + Math.sin(t) * 12, h * 0.68],
    z_m: 14.2,
    ttc_s: 6.8,
    level: 0,
    in_path: false,
  };
  return [lead, side, ped];
}

export function mockRecord(index: number): FrameRecord {
  const t = index / MOCK_FPS;
  const objects = mockObjects(t);
  const lvl = objects.reduce<Level>((m, o) => (o.level > m ? o.level : m), 0);
  return {
    frame_index: index,
    t_s: Math.round(t * 1000) / 1000,
    width: MOCK_W,
    height: MOCK_H,
    objects,
    lanes: mockLanes(),
    fcw_level: lvl,
    fuc_status: lvl === 2 ? 'ACTIVE' : 'READY',
    ms: 38 + (index % 7),
    ms_detail: { detect_track: 12, lane: 20, fusion: 0.5, e2e: 38 + (index % 7) },
  };
}

export function mockFrameResult(frameId: string, width = MOCK_W, height = MOCK_H): FrameResult {
  const objects = mockObjects(8.4, width, height);
  const lvl = objects.reduce<Level>((m, o) => (o.level > m ? o.level : m), 0);
  return {
    frame_id: frameId,
    width,
    height,
    objects,
    lanes: mockLanes(width, height),
    fcw_level: lvl,
    fuc_status: lvl === 2 ? 'ACTIVE' : 'READY',
    ms: 41,
    ms_detail: { detect_track: 14, lane: 24, fusion: 0.5, e2e: 41 },
    history_saved: true,
  };
}
