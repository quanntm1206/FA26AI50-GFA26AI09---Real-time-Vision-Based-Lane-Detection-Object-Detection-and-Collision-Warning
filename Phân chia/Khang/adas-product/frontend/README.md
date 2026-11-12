# ADAS Vision — frontend (Task 3)

React 18 + Vite + TypeScript SPA (UI tiếng Việt) for the ADAS pipeline: upload an image/MP4, see boxes, lanes,
per-object distance (m) and TTC (s), FCW level (An toàn / Cảnh báo / Nguy hiểm), browse history, send feedback.
Talks to the FastAPI gateway through `/api/*` and `/healthz`. No streaming: video jobs are polled.

## Run

Requires Node >= 22.12 (MSW 3 / Vitest 5).

```bash
npm ci
npm run dev        # http://localhost:5173 with the MSW mock API (no backend needed)
npm test           # Vitest (overlay maths, API client against the mock gateway, validation)
npm run build      # tsc --noEmit + vite build -> dist/
```

`npm run dev` mocks the whole API in the browser via MSW (service worker in `public/mockServiceWorker.js`).
To use a real gateway instead:

```bash
VITE_MOCK=0 GATEWAY_URL=http://localhost:8000 npm run dev   # Vite proxies /api and /healthz
```

Mock behaviour: a video job takes ~4 s (queued → running → done) and returns 600 synthetic frame records
(10 fps, 60 s) — the records are not tied to the real video length. A filename containing `fail` makes the job error.
Mock state is in memory (lost on reload).

## Docker

```bash
docker build -t adas-frontend .
docker run --rm -p 8080:80 -e GATEWAY_URL=http://gateway:8000 adas-frontend
```

Multi-stage: `node:22-alpine` builds, `nginx:1.27-alpine` serves `dist/` and proxies `/api/` and `/healthz` to
`GATEWAY_URL` (default `http://gateway:8000`, resolved at request time via the container's DNS resolver, so nginx starts
even if the gateway is not up). Uploads up to 512 MB (`client_max_body_size`). Compose snippet:

```yaml
frontend:
  build: ./adas-product-frontend
  ports: ["8080:80"]
  environment: { GATEWAY_URL: http://gateway:8000 }
  depends_on: [gateway]
```

The production bundle never starts the mock (it is gated on `import.meta.env.DEV`).

## API contract used

| Call | Where |
|---|---|
| `POST /api/frame` (multipart `file`) | `src/api/client.ts` `postFrame` |
| `POST /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/frames?offset&limit` | `createJob`, `getJob`, `getAllJobFrames` (pages of 500) |
| `GET /api/history?limit=` | `getHistory` |
| `POST /api/feedback` | `postFeedback` |
| `GET /healthz` | `getHealth` (header dot, every 15 s) |

Types: `src/api/types.ts`. Per-frame job records may omit `width/height/fcw_level/fuc_status/ms`; the UI falls back to the
video's native size and the max object level.

## Pages

- **Tải lên** (`/`): drag-drop / click / keyboard; validates type (JPG/PNG/MP4) and size (10 MB image, 200 MB video;
  `VITE_MAX_IMAGE_MB`, `VITE_MAX_VIDEO_MB`). Image → `/api/frame` → result. Video → job → progress bar by polling every 1 s
  → auto-open result.
- **Kết quả** (`/result/frame/:id`, `/result/job/:id`): media with a canvas overlay drawn client-side from the records
  (lanes, boxes coloured by level, `#id cls · z · TTC`), FCW banner coloured by level, FUC badge, frame scrubber +
  prev/next + play synced to `video.currentTime`, per-object table.
- **Lịch sử** (`/history`): table of past predictions, reopen, refresh.
- **Phản hồi** (on Result): 👍/👎 (whole item), corrected warning level, mark boxes wrong (click the box or tick “Sai”),
  note. For videos the ground-truth edit is sent with the current `frame_index`.

## Contract gaps to be aware of (for the gateway)

1. There is no `GET /api/frames/{id}`, so single-image results cannot be re-read from the server. The frontend keeps the
   JSON + a downscaled thumbnail in `localStorage` (last 20) and the blob in memory; reopening an image from another
   browser shows an empty state. Suggest `GET /api/frames/{id}` returning the `/api/frame` payload + `image_url`.
2. Frame records carry no image size; if the video's native size differs from the size the pipeline ran at, boxes will be
   scaled wrong. Put `width,height` on each record (the UI already prefers them) or keep coordinates in native pixels.
3. `video_url` is used as-is (relative URLs go through the nginx `/api` proxy; the video must support range requests for
   seeking).
4. `history.feedback`: UI shows `up` → Tốt, `down` → Chưa đúng, any other non-null value → Đã sửa.

## Layout

```
src/api        types + fetch client (ApiError, paging)
src/lib        overlay maths (containFit, mapBox, hitTest, findRecordIndex), validation, poll hook, frame cache
src/components OverlayCanvas, MediaViewer, ObjectTable, FeedbackPanel, Status
src/pages      UploadPage, ResultPage, HistoryPage
src/mocks      MSW handlers (shared by browser worker and Vitest node server)
```

Copy this folder into the monorepo as-is; it has no dependency on anything outside itself.
