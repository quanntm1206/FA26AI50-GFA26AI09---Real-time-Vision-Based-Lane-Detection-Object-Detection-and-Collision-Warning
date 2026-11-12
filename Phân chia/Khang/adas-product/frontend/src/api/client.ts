import type {
  FeedbackPayload,
  FrameRecord,
  FrameResult,
  HistoryItem,
  JobInfo,
} from './types';

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

interface ApiConfig {
  baseUrl: string;
}

const config: ApiConfig = {
  baseUrl: (import.meta.env?.VITE_API_BASE as string | undefined) ?? '',
};

/** Override the API origin (tests, or a gateway on another host). Empty = same origin. */
export function configureApi(partial: Partial<ApiConfig>): void {
  Object.assign(config, partial);
}

function url(path: string): string {
  const origin = config.baseUrl || globalThis.location?.origin || 'http://localhost'; // scalability-ok: last-resort fallback when no origin exists (node tests)
  return new URL(path, origin).toString();
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = (await res.clone().json()) as { detail?: unknown; message?: unknown };
    const d = body.detail ?? body.message;
    if (typeof d === 'string') return d;
    if (d !== undefined) return JSON.stringify(d);
  } catch {
    /* not JSON */
  }
  return res.statusText || `HTTP ${res.status}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url(path), init);
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError(0, e instanceof Error ? e.message : 'Network error');
  }
  if (!res.ok) throw new ApiError(res.status, await errorMessage(res));
  return (await res.json()) as T;
}

function fileForm(file: File): FormData {
  const fd = new FormData();
  fd.append('file', file, file.name);
  return fd;
}

export function postFrame(file: File, signal?: AbortSignal): Promise<FrameResult> {
  return request('/api/frame', { method: 'POST', body: fileForm(file), signal });
}

export async function createJob(file: File, signal?: AbortSignal): Promise<string> {
  const r = await request<{ job_id: string }>('/api/jobs', {
    method: 'POST',
    body: fileForm(file),
    signal,
  });
  return r.job_id;
}

export function getJob(id: string, signal?: AbortSignal): Promise<JobInfo> {
  return request(`/api/jobs/${encodeURIComponent(id)}`, { signal });
}

export function getJobFrames(
  id: string,
  offset: number,
  limit: number,
  signal?: AbortSignal,
): Promise<FrameRecord[]> {
  const q = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  return request(`/api/jobs/${encodeURIComponent(id)}/frames?${q}`, { signal });
}

/** Page size for frame fetching (named constant: capacity boundary). */
export const FRAMES_PAGE_SIZE = 500;
/** Safety ceiling so a misbehaving gateway cannot loop us forever. */
export const FRAMES_MAX_PAGES = 200;

/** Fetch every frame record of a job by paging until a short page is returned. */
export async function getAllJobFrames(id: string, signal?: AbortSignal): Promise<FrameRecord[]> {
  const out: FrameRecord[] = [];
  for (let page = 0; page < FRAMES_MAX_PAGES; page++) {
    const chunk = await getJobFrames(id, out.length, FRAMES_PAGE_SIZE, signal);
    out.push(...chunk);
    if (chunk.length < FRAMES_PAGE_SIZE) break;
  }
  return out;
}

export function getHistory(limit = 100, signal?: AbortSignal): Promise<HistoryItem[]> {
  return request(`/api/history?limit=${limit}`, { signal });
}

export function postFeedback(payload: FeedbackPayload): Promise<{ ok: boolean }> {
  return request('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function getHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const res = await fetch(url('/healthz'), { signal });
    return res.ok;
  } catch {
    return false;
  }
}
