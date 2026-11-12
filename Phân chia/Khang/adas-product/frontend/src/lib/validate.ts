export type MediaKind = 'image' | 'video';

const mb = (v: unknown, fallback: number): number => {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? n : fallback;
};

export const MAX_IMAGE_BYTES = mb(import.meta.env?.VITE_MAX_IMAGE_MB, 10) * 1024 * 1024;
export const MAX_VIDEO_BYTES = mb(import.meta.env?.VITE_MAX_VIDEO_MB, 200) * 1024 * 1024;

export interface Validation {
  ok: boolean;
  kind?: MediaKind;
  error?: string;
}

interface FileLike {
  name: string;
  type: string;
  size: number;
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function detectKind(f: Pick<FileLike, 'name' | 'type'>): MediaKind | null {
  const name = f.name.toLowerCase();
  if (f.type === 'video/mp4' || name.endsWith('.mp4')) return 'video';
  if (f.type === 'image/jpeg' || f.type === 'image/png' || /\.(jpe?g|png)$/.test(name)) return 'image';
  return null;
}

export function validateFile(
  f: FileLike,
  limits = { image: MAX_IMAGE_BYTES, video: MAX_VIDEO_BYTES },
): Validation {
  const kind = detectKind(f);
  if (!kind) return { ok: false, error: 'Định dạng không hỗ trợ. Chỉ nhận ảnh JPG/PNG hoặc video MP4.' };
  if (f.size === 0) return { ok: false, kind, error: 'Tệp rỗng.' };
  const max = kind === 'image' ? limits.image : limits.video;
  if (f.size > max) {
    return {
      ok: false,
      kind,
      error: `Tệp quá lớn (${formatBytes(f.size)}). Tối đa ${formatBytes(max)} cho ${kind === 'image' ? 'ảnh' : 'video'}.`,
    };
  }
  return { ok: true, kind };
}
