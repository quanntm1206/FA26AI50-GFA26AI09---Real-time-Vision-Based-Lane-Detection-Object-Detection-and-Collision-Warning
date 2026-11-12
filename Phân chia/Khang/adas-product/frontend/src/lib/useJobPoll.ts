import { useEffect, useState } from 'react';
import { getJob } from '../api/client';
import type { JobInfo } from '../api/types';

/** Polling interval (ms) and tolerated consecutive failures before giving up. */
export const POLL_MS = 1000;
export const POLL_MAX_FAILS = 5;

export interface PollState {
  job: JobInfo | null;
  error: string | null;
}

/** Polls GET /api/jobs/{id} until status is done/error. Pass null to idle. No streaming. */
export function useJobPoll(jobId: string | null, intervalMs = POLL_MS): PollState {
  const [state, setState] = useState<PollState>({ job: null, error: null });

  useEffect(() => {
    setState({ job: null, error: null });
    if (!jobId) return;
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let fails = 0;

    const tick = async () => {
      try {
        const job = await getJob(jobId, ctrl.signal);
        fails = 0;
        setState({ job, error: null });
        if (job.status === 'done' || job.status === 'error') return;
      } catch (e) {
        if (ctrl.signal.aborted) return;
        fails++;
        if (fails >= POLL_MAX_FAILS) {
          setState((s) => ({ ...s, error: e instanceof Error ? e.message : 'Lỗi kết nối' }));
          return;
        }
      }
      timer = setTimeout(tick, intervalMs);
    };
    void tick();

    return () => {
      ctrl.abort();
      if (timer) clearTimeout(timer);
    };
  }, [jobId, intervalMs]);

  return state;
}
