import type { FrameResult } from '../api/types';

/**
 * The gateway contract has no "GET frame by id", so single-image results are kept client-side
 * (in memory for the session + a downscaled JPEG thumbnail and the JSON in localStorage) so
 * History can reopen them. Jobs are re-fetched from the gateway instead.
 */
export interface CachedFrame {
  result: FrameResult;
  /** URL usable as <img src>: blob URL (this session) or data URL (restored from storage). */
  src: string;
  filename: string;
}

const PREFIX = 'adas.frame.';
const INDEX_KEY = 'adas.frame.index';
/** Max persisted frame results (capacity boundary: localStorage is ~5 MB). */
export const FRAME_CACHE_MAX = 20;
const THUMB_MAX_W = 960;
const THUMB_QUALITY = 0.72;

const mem = new Map<string, CachedFrame>();

function readIndex(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(INDEX_KEY) ?? '[]');
    return Array.isArray(v) ? v.map(String) : [];
  } catch {
    return [];
  }
}

async function makeThumb(file: File): Promise<string | null> {
  try {
    const bmp = await createImageBitmap(file);
    const scale = Math.min(1, THUMB_MAX_W / bmp.width);
    const c = document.createElement('canvas');
    c.width = Math.round(bmp.width * scale);
    c.height = Math.round(bmp.height * scale);
    c.getContext('2d')?.drawImage(bmp, 0, 0, c.width, c.height);
    bmp.close();
    return c.toDataURL('image/jpeg', THUMB_QUALITY);
  } catch {
    return null;
  }
}

export async function saveFrame(file: File, result: FrameResult): Promise<void> {
  const entry: CachedFrame = { result, src: URL.createObjectURL(file), filename: file.name };
  mem.set(result.frame_id, entry);
  try {
    const thumb = await makeThumb(file);
    const idx = [result.frame_id, ...readIndex().filter((i) => i !== result.frame_id)];
    for (const old of idx.splice(FRAME_CACHE_MAX)) localStorage.removeItem(PREFIX + old);
    localStorage.setItem(PREFIX + result.frame_id, JSON.stringify({ result, thumb, filename: file.name }));
    localStorage.setItem(INDEX_KEY, JSON.stringify(idx));
  } catch {
    /* storage full / unavailable: the in-memory copy still works this session */
  }
}

export function loadFrame(id: string): CachedFrame | null {
  const hit = mem.get(id);
  if (hit) return hit;
  try {
    const raw = localStorage.getItem(PREFIX + id);
    if (!raw) return null;
    const p = JSON.parse(raw) as { result: FrameResult; thumb: string | null; filename: string };
    if (!p.thumb) return null;
    return { result: p.result, src: p.thumb, filename: p.filename };
  } catch {
    return null;
  }
}
