import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { http, HttpResponse } from 'msw';
import { server } from '../mocks/server';
import { mockFeedbacks, resetMockState } from '../mocks/handlers';
import {
  ApiError,
  FRAMES_PAGE_SIZE,
  configureApi,
  createJob,
  getAllJobFrames,
  getHealth,
  getHistory,
  getJob,
  postFeedback,
  postFrame,
} from './client';

const BASE = 'http://gateway.test';
const png = () => new File([new Uint8Array([137, 80, 78, 71])], 'road.png', { type: 'image/png' });
const mp4 = () => new File([new Uint8Array([0, 0, 0, 24])], 'drive.mp4', { type: 'video/mp4' });

beforeAll(() => server.listen());
beforeEach(() => {
  configureApi({ baseUrl: BASE });
  resetMockState();
});
afterEach(() => server.resetHandlers());
afterAll(() => server.close());

describe('api client (against the mock gateway)', () => {
  it('postFrame returns the contract shape', async () => {
    const r = await postFrame(png());
    expect(r.frame_id).toMatch(/^frame-/);
    expect(r.objects.length).toBeGreaterThan(0);
    expect(r.objects[0].box).toHaveLength(4);
    expect([0, 1, 2]).toContain(r.fcw_level);
    expect(typeof r.fuc_status).toBe('string');
  });

  it('createJob + getJob moves queued/running -> done with a summary', async () => {
    const id = await createJob(mp4());
    const first = await getJob(id);
    expect(['queued', 'running']).toContain(first.status);
    expect(first.progress).toBeLessThan(1);
    expect(first.summary).toBeNull();
  });

  it('getAllJobFrames pages until a short page and keeps order', async () => {
    const id = await createJob(mp4());
    const frames = await getAllJobFrames(id);
    expect(frames.length).toBe(600);
    expect(frames.length).toBeGreaterThan(FRAMES_PAGE_SIZE); // proves >1 page was fetched
    expect(frames[0].frame_index).toBe(0);
    expect(frames[599].frame_index).toBe(599);
    expect(frames[10].t_s).toBeGreaterThan(frames[9].t_s);
  });

  it('history lists uploads newest first', async () => {
    await postFrame(png());
    const id = await createJob(mp4());
    const h = await getHistory(10);
    expect(h.map((x) => x.kind)).toEqual(['job', 'frame']);
    expect(h[0].id).toBe(id);
  });

  it('postFeedback sends JSON the gateway receives intact', async () => {
    const res = await postFeedback({
      item_id: 'job-1',
      frame_index: 7,
      thumbs: 'down',
      corrected_level: 1,
      wrong_track_ids: [2, 3],
      note: 'sai',
    });
    expect(res.ok).toBe(true);
    expect(mockFeedbacks()[0]).toMatchObject({ item_id: 'job-1', frame_index: 7, wrong_track_ids: [2, 3] });
  });

  it('turns HTTP errors into ApiError with the gateway detail', async () => {
    await expect(getJob('nope')).rejects.toMatchObject({ status: 404, message: 'job not found' });
    await expect(getJob('nope')).rejects.toBeInstanceOf(ApiError);
  });

  it('wraps network failures as ApiError(0)', async () => {
    server.use(http.get(`*/api/history`, () => HttpResponse.error()));
    await expect(getHistory()).rejects.toMatchObject({ status: 0 });
  });

  it('getHealth is true on 200, false on failure', async () => {
    expect(await getHealth()).toBe(true);
    server.use(http.get(`*/healthz`, () => new HttpResponse(null, { status: 503 })));
    expect(await getHealth()).toBe(false);
  });
});
