import { delay, http, HttpResponse } from 'msw';
import type { FeedbackPayload, HistoryItem, JobInfo, Level } from '../api/types';
import { MOCK_DURATION_S, MOCK_FPS, mockFrameResult, mockRecord } from './data';

interface MockJob {
  id: string;
  filename: string;
  createdAt: number;
  videoUrl: string | null;
  fail: boolean;
}

/** How long a mock job takes to reach `done`. */
export const MOCK_JOB_MS = 4000;
const N_FRAMES = MOCK_DURATION_S * MOCK_FPS;

const jobs = new Map<string, MockJob>();
const history: HistoryItem[] = [];
const feedbacks: FeedbackPayload[] = [];
let seq = 0;

export function resetMockState(): void {
  jobs.clear();
  history.length = 0;
  feedbacks.length = 0;
  seq = 0;
}
export const mockFeedbacks = (): readonly FeedbackPayload[] => feedbacks;

function jobInfo(job: MockJob): JobInfo {
  const elapsed = Date.now() - job.createdAt;
  const p = Math.min(1, elapsed / MOCK_JOB_MS);
  if (job.fail && p > 0.4) {
    return { status: 'error', progress: 0.4, n_frames: 0, video_url: null, summary: null, error: 'Mô phỏng lỗi suy luận' };
  }
  const status = p >= 1 ? 'done' : p < 0.1 ? 'queued' : 'running';
  return {
    status,
    progress: p,
    n_frames: N_FRAMES,
    video_url: status === 'done' ? job.videoUrl : null,
    summary: status === 'done' ? { fcw_events: 3, max_level: 2, ms_p50: 41 } : null,
  };
}

function safeObjectUrl(file: File): string | null {
  try {
    return URL.createObjectURL(file);
  } catch {
    return null;
  }
}

async function imageSize(file: File): Promise<[number, number] | null> {
  try {
    if (typeof createImageBitmap !== 'function') return null;
    const bmp = await createImageBitmap(file);
    const s: [number, number] = [bmp.width, bmp.height];
    bmp.close();
    return s;
  } catch {
    return null;
  }
}

function filenameOf(form: FormData): { file: File | null; name: string } {
  const f = form.get('file');
  return f instanceof File ? { file: f, name: f.name } : { file: null, name: 'unknown' };
}

export const handlers = [
  http.get('*/healthz', () => HttpResponse.json({ status: 'ok' })),

  http.post('*/api/frame', async ({ request }) => {
    await delay(300);
    const { file, name } = filenameOf(await request.formData());
    if (!file) return HttpResponse.json({ detail: 'missing file' }, { status: 422 });
    const [w, h] = (await imageSize(file)) ?? [1280, 720];
    const id = `frame-${++seq}`;
    const result = mockFrameResult(id, w, h);
    history.unshift({
      id,
      kind: 'frame',
      created_at: new Date().toISOString(),
      filename: name,
      fcw_level: result.fcw_level,
      feedback: null,
    });
    return HttpResponse.json(result);
  }),

  http.post('*/api/jobs', async ({ request }) => {
    await delay(300);
    const { file, name } = filenameOf(await request.formData());
    if (!file) return HttpResponse.json({ detail: 'missing file' }, { status: 422 });
    const id = `job-${++seq}`;
    jobs.set(id, {
      id,
      filename: name,
      createdAt: Date.now(),
      videoUrl: safeObjectUrl(file),
      fail: name.toLowerCase().includes('fail'),
    });
    history.unshift({
      id,
      kind: 'job',
      created_at: new Date().toISOString(),
      filename: name,
      fcw_level: 2 as Level,
      feedback: null,
    });
    return HttpResponse.json({ job_id: id });
  }),

  http.get('*/api/jobs/:id/frames', ({ params, request }) => {
    if (!jobs.has(String(params.id))) return HttpResponse.json({ detail: 'job not found' }, { status: 404 });
    const q = new URL(request.url).searchParams;
    const offset = Math.max(0, Number(q.get('offset') ?? 0));
    const limit = Math.min(1000, Math.max(1, Number(q.get('limit') ?? 100)));
    const out = [];
    for (let i = offset; i < Math.min(N_FRAMES, offset + limit); i++) out.push(mockRecord(i));
    return HttpResponse.json(out);
  }),

  http.get('*/api/jobs/:id', ({ params }) => {
    const job = jobs.get(String(params.id));
    if (!job) return HttpResponse.json({ detail: 'job not found' }, { status: 404 });
    return HttpResponse.json(jobInfo(job));
  }),

  http.get('*/api/history', ({ request }) => {
    const limit = Number(new URL(request.url).searchParams.get('limit') ?? 50);
    return HttpResponse.json(history.slice(0, limit));
  }),

  http.post('*/api/feedback', async ({ request }) => {
    const body = (await request.json()) as FeedbackPayload;
    if (!body.item_id) return HttpResponse.json({ detail: 'item_id required' }, { status: 422 });
    feedbacks.push(body);
    const item = history.find((h) => h.id === body.item_id);
    if (item) {
      item.feedback =
        body.thumbs ?? (body.corrected_level !== undefined || body.wrong_track_ids?.length ? 'corrected' : item.feedback);
    }
    return HttpResponse.json({ ok: true });
  }),
];
