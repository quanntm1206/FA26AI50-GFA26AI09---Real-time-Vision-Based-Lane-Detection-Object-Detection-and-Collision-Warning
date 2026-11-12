import { describe, expect, it } from 'vitest';
import { detectKind, validateFile } from './validate';

const limits = { image: 1000, video: 5000 };

describe('validateFile', () => {
  it('accepts jpg/png images and mp4 video within limits', () => {
    expect(validateFile({ name: 'a.JPG', type: 'image/jpeg', size: 10 }, limits)).toEqual({ ok: true, kind: 'image' });
    expect(validateFile({ name: 'a.png', type: '', size: 10 }, limits)).toEqual({ ok: true, kind: 'image' });
    expect(validateFile({ name: 'clip.mp4', type: 'video/mp4', size: 4000 }, limits)).toEqual({ ok: true, kind: 'video' });
  });
  it('rejects unsupported types', () => {
    const r = validateFile({ name: 'a.gif', type: 'image/gif', size: 10 }, limits);
    expect(r.ok).toBe(false);
    expect(r.error).toMatch(/Định dạng/);
  });
  it('rejects oversize and empty files with a kind-specific limit', () => {
    expect(validateFile({ name: 'a.png', type: 'image/png', size: 1001 }, limits).error).toMatch(/quá lớn/);
    expect(validateFile({ name: 'a.mp4', type: 'video/mp4', size: 1001 }, limits).ok).toBe(true);
    expect(validateFile({ name: 'a.mp4', type: 'video/mp4', size: 0 }, limits).ok).toBe(false);
  });
  it('detectKind falls back to the extension', () => {
    expect(detectKind({ name: 'x.mp4', type: '' })).toBe('video');
    expect(detectKind({ name: 'x.txt', type: 'text/plain' })).toBeNull();
  });
});
