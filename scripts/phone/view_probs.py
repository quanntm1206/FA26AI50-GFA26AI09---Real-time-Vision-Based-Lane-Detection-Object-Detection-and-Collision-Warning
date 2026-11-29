"""amendment 58 C: per-row P(front) of every 4-wheel row of a phone run (input of the S10 suppressor in warn_rules_replay.py).

Crops every row of class car / truck / bus / van of <run>/tracks.csv from the run video (10 % box padding, clamped to the frame, resized to 96x96
with INTER_AREA, as E:/week_runs/a51b_eval.py) and runs the amendment 51b classifier (timm mobilenetv3_small_100, 3 classes, class 1 = front,
softmax). Output <out>/<run folder name>/view_probs.csv with columns video_ms, track_id, p_front.

Frame choice: one sequential decode of the video; each distinct video_ms of the 4-wheel rows takes the decoded frame whose presentation time is
nearest (a51b_eval seeks with CAP_PROP_POS_MSEC; the sequential pass gives the same frame up to rounding and is much faster on 20 min videos).
Rows whose nearest frame is more than --max-gap-ms away, or whose padded crop is smaller than 4 px, get no probability (counted in meta.json).

  python scripts/phone/view_probs.py --run E:/week_runs/tier2/T/T_20261004_082052 --video-dir E:/A73_raw/drive_20261004/raw/Movies/LaneTeach \
      --out E:/week_runs/a58/view_probs
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

FOUR = {"car", "truck", "bus", "van"}
MODEL_PATH = Path("E:/week_runs/a51/view_cls/view_mnv3s.pt")
CROP = 96
PAD = 0.10
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def crop_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int, pad: float = PAD) -> tuple[int, int, int, int] | None:
    """a51b_eval crop: box grown by `pad` of its width / height on each side, clamped to the frame; None when smaller than 4 px."""
    bw, bh = x2 - x1, y2 - y1
    a, b = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
    c, d = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
    if c - a < 4 or d - b < 4:
        return None
    return a, b, c, d


def crop_96(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray | None:
    import cv2
    box = crop_box(x1, y1, x2, y2, img.shape[1], img.shape[0])
    if box is None:
        return None
    a, b, c, d = box
    return cv2.resize(img[b:d, a:c], (CROP, CROP), interpolation=cv2.INTER_AREA)


def iter_nearest(frames: Iterable[tuple[float, np.ndarray]], targets_ms: Iterable[float]) -> Iterator[tuple[float, float, np.ndarray]]:
    """frames: (t_ms, image) in time order; targets: video_ms values. Yields (target_ms, frame_t_ms, image) with the nearest frame of every
    target in ascending target order (target before the first frame -> first frame; after the last -> last frame). One-frame look-behind."""
    targets = sorted(set(float(t) for t in targets_ms))
    i, prev = 0, None
    for t, img in frames:
        while i < len(targets) and targets[i] <= t:
            tg = targets[i]
            if prev is not None and abs(prev[0] - tg) < abs(t - tg):
                yield tg, prev[0], prev[1]
            else:
                yield tg, t, img
            i += 1
        prev = (t, img)
        if i >= len(targets):
            return
    while i < len(targets) and prev is not None:
        yield targets[i], prev[0], prev[1]
        i += 1


def read_frames(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield cap.get(cv2.CAP_PROP_POS_MSEC), img
    finally:
        cap.release()


class ViewClassifier:
    """timm mobilenetv3_small_100 (3 classes, class 1 = front) of amendment 51b."""

    def __init__(self, path: Path = MODEL_PATH, device: str | None = None) -> None:
        import timm
        import torch
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=3).to(self.dev).eval()
        self.m.load_state_dict(torch.load(str(path), map_location=self.dev))
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)

    def p_front(self, crops: list[np.ndarray]) -> np.ndarray:
        """crops: BGR uint8 96x96 -> P(front) (softmax class 1), as a51b_eval.pfront."""
        torch = self.torch
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            return self.m((x - self.mean) / self.std).softmax(-1)[:, 1].cpu().numpy()


def run_one(run: Path, video: Path, out_dir: Path, clf, max_gap_ms: float = 50.0, batch: int = 256) -> dict:
    t0 = time.time()
    tr = pd.read_csv(run / "tracks.csv")
    four = tr[tr.cls.isin(FOUR)].copy()
    four["video_ms"] = pd.to_numeric(four.video_ms, errors="coerce")
    four = four.dropna(subset=["video_ms", "track_id", "x1", "y1", "x2", "y2"])
    by_ms = {float(k): g for k, g in four.groupby("video_ms")}
    out_rows, pending, n_gap, n_small = [], [], 0, 0

    def flush():
        if not pending:
            return
        p = clf.p_front([c for _, _, c in pending])
        out_rows.extend((vm, tid, float(pp)) for (vm, tid, _), pp in zip(pending, p))
        pending.clear()
    for tg, ft, img in iter_nearest(read_frames(video), by_ms):
        g = by_ms[tg]
        if abs(ft - tg) > max_gap_ms:
            n_gap += len(g)
            continue
        for r in g.itertuples():
            c = crop_96(img, r.x1, r.y1, r.x2, r.y2)
            if c is None:
                n_small += 1
                continue
            pending.append((int(round(tg)), int(r.track_id), c))
        if len(pending) >= batch:
            flush()
    flush()
    d = out_dir / run.name
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows, columns=["video_ms", "track_id", "p_front"]).to_csv(d / "view_probs.csv", index=False)
    meta = {"run": run.name, "video": str(video), "rows_4wheel": int(len(four)), "rows_with_p_front": len(out_rows),
            "rows_gap_gt_max": n_gap, "rows_crop_too_small": n_small, "max_gap_ms": max_gap_ms, "device": getattr(clf, "dev", "?"),
            "wall_s": round(time.time() - t0, 1)}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--run", type=Path, action="append", required=True, help="phone run folder (tracks.csv); repeatable")
    ap.add_argument("--video-dir", type=Path, required=True, help="folder with LaneTeach_<seg>.mp4 (run folder T_<seg>)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-gap-ms", type=float, default=50.0)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    a = ap.parse_args(argv)
    clf = ViewClassifier(a.model)
    for run in a.run:
        seg = run.name.split("T_", 1)[-1]
        print(json.dumps(run_one(run, a.video_dir / f"LaneTeach_{seg}.mp4", a.out, clf, a.max_gap_ms)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
