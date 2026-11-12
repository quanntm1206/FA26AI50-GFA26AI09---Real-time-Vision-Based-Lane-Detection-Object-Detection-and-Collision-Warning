export type Level = 0 | 1 | 2;
export type Box = [number, number, number, number]; // x1,y1,x2,y2 in source-image pixels
export type Lane = [number, number][];

export interface DetObject {
  track_id: number;
  cls: string;
  conf: number;
  box: Box;
  z_m: number | null;
  ttc_s: number | null;
  level: Level;
  in_path: boolean;
}

export interface FrameResult {
  frame_id: string;
  width: number;
  height: number;
  objects: DetObject[];
  lanes: Lane[];
  fcw_level: Level;
  fuc_status: string;
  /** End-to-end ms (null if the engine reported none). */
  ms: number | null;
  /** Per-stage ms: detect_track, lane, fusion, e2e. */
  ms_detail?: Record<string, number>;
  /** false = the gateway DB was down: the result is valid but not in history. */
  history_saved?: boolean;
}

/** Per-frame record of a video job. width/height/fcw_level/fuc_status are optional in the contract. */
export interface FrameRecord {
  frame_index: number;
  t_s: number;
  width?: number;
  height?: number;
  objects: DetObject[];
  lanes: Lane[];
  fcw_level?: Level;
  fuc_status?: string;
  ms?: number | null;
  ms_detail?: Record<string, number>;
}

export type JobStatus = 'queued' | 'running' | 'done' | 'error';

export interface JobSummary {
  fcw_events: number;
  max_level: Level;
  ms_p50: number | null;
}

export interface JobInfo {
  status: JobStatus;
  progress: number; // 0..1
  n_frames: number | null;
  video_url: string | null;
  summary: JobSummary | null;
  error?: string | null;
}

export type HistoryKind = 'frame' | 'job';

export interface HistoryItem {
  id: string;
  kind: HistoryKind;
  created_at: string;
  filename: string | null;
  fcw_level: Level | null;
  feedback: unknown;
}

export type Thumbs = 'up' | 'down' | null;

export interface FeedbackPayload {
  item_id: string;
  frame_index?: number;
  thumbs?: Thumbs;
  corrected_level?: Level;
  wrong_track_ids?: number[];
  note?: string;
}
