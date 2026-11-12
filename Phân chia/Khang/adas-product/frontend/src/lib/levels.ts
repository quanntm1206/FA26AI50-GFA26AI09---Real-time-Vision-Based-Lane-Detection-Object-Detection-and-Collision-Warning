import type { DetObject, Level } from '../api/types';

export const LEVEL_LABEL: Record<Level, string> = {
  0: 'An toàn',
  1: 'Cảnh báo',
  2: 'Nguy hiểm',
};

export const LEVEL_EN: Record<Level, string> = { 0: 'Safe', 1: 'Warning', 2: 'Critical' };

/** Canvas colours (canvas cannot read CSS vars cheaply; keep in sync with styles.css --safe/--warn/--crit). */
export const LEVEL_COLOR: Record<Level, string> = {
  0: '#3ddc97',
  1: '#ffb020',
  2: '#ff4d5e',
};

export function maxLevel(objects: DetObject[]): Level {
  return objects.reduce<Level>((m, o) => (o.level > m ? o.level : m), 0);
}

export function asLevel(v: unknown): Level | null {
  return v === 0 || v === 1 || v === 2 ? v : null;
}
