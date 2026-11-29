"""Owner ego-lane match of a lane student on the owner-labelled frames (app_fps_protocol_v1 amendment_56a, G_lane).

For a model (torch checkpoint .pth of UfldV2Student, or an fp32 ONNX with the shipped interface) run on the saved app lane inputs of
owner_lane_labels.py (<owner-dir>/img, 800x320, = the app input): decode the 4 slots (lane_mirror.decode_ufldv2, window 1) -> full-frame
1920x1080 lanes (lane_mirror.map_to_bitmap with the app crop, as lane_replay / the app) -> ego pair with lead_ext_replay.ego_lane(lanes, 1920,
1080) (no pair returned = both sides absent). Per frame and side: match when owner and model both have a line and the CULane mask IoU >= 0.5
(a73_eval.lane_pair_counts drawn at 1920x1080, width 30 * 1920 / 1640 = 35 px), or both are absent. Frame match = both sides match.
Report per split (val = scored, train = reported only) and subset (all / hard / edited): n, frame match %, ego-left %, ego-right %, and the
frame ids that do not match.

  python scripts/lane/owner_ego_eval.py --model D:/FA26AI71_lane_student/a13_d2_export/ufldv2s800_student_a13d2.onnx \
      --owner-dir E:/week_runs/a56/owner_labels --out E:/week_runs/a56/owner_eval_baseline.json     (PYTHONPATH=src not needed)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phone"))
import a73_eval  # noqa: E402
from owner_lane_labels import CROP_TOP_FRAC, LABEL_DIR, read_owner  # noqa: E402

W, H = 1920, 1080
CANVAS = (W, H)
THICK = int(round(30 * W / 1640))     # 35
SUBSETS = ("all", "hard", "edited")


def owner_lines(item: dict):
    """(left, right) owner polylines in full-frame px, None = no line."""
    out = []
    for k in ("left", "right"):
        s = (item[k] or "").strip()
        pts = json.loads(s) if s else []
        out.append(pts if len(pts) >= 2 else None)
    return tuple(out)


def side_match(owner, model) -> bool:
    if owner is None and model is None:
        return True
    if owner is None or model is None:
        return False
    tp = a73_eval.lane_pair_counts([{"points": [list(map(float, p)) for p in owner]}], [{"points": [list(map(float, p)) for p in model]}],
                                   W, H, CANVAS, THICK)["tp"]
    return tp == 1


def score_frames(items: list[dict], model_pairs: dict) -> list[dict]:
    """Per frame {frame_id, split, kind, edited, left, right, match}; model_pairs[frame_id] = (left, right) full-frame lanes or None."""
    rows = []
    for it in items:
        ol, orr = owner_lines(it)
        ml, mr = model_pairs.get(it["frame_id"], (None, None))
        left, right = side_match(ol, ml), side_match(orr, mr)
        rows.append({"frame_id": it["frame_id"], "split": it["split"], "kind": it["kind"], "edited": bool(it["edited"]),
                     "left": left, "right": right, "match": left and right})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for split in ("val", "train"):
        for name in SUBSETS:
            r = [x for x in rows if x["split"] == split and (name == "all" or (name == "hard" and x["kind"] == "hard")
                                                             or (name == "edited" and x["edited"]))]
            n = len(r)
            pct = lambda k: (100.0 * sum(x[k] for x in r) / n) if n else None  # noqa: E731
            out[f"{split}_{name}"] = {"n": n, "frame_match_pct": pct("match"), "ego_left_pct": pct("left"), "ego_right_pct": pct("right"),
                                      "mismatched": [x["frame_id"] for x in r if not x["match"]]}
    return out


def load_model_runner(path: Path):
    """run(x float32 (1, 3, 320, 800)) -> flat logits (numpy)."""
    if path.suffix == ".onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda x: sess.run(None, {name: x})[0].reshape(-1)
    import torch
    from ufldv2_student import UfldV2Student
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = UfldV2Student(grid=ck["grid"], hidden=ck["hidden"])
    model.load_state_dict(ck["model"])
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    def run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x).to(dev)).cpu().numpy().reshape(-1)
    return run


def model_pairs(items: list[dict], owner_dir: Path, run) -> dict:
    import cv2
    import lane_mirror as LM
    import lane_replay as LR
    from lead_ext_replay import ego_lane
    from score_g3_frame import app_crop

    top, ch = app_crop(W, H, CROP_TOP_FRAC)
    out = {}
    for it in items:
        img = cv2.imread(str(owner_dir / "img" / it["session"] / f"{it['video_ms']:08d}.jpg"))
        if img is None:
            raise SystemExit(f"missing owner input of {it['frame_id']}")
        x = np.ascontiguousarray((img.astype(np.float32) / 255.0).transpose(2, 0, 1))[None]
        flat = run(x)
        lanes = LM.decode_ufldv2({"logits": flat}, LR.infer_grid({"logits": flat}), lanes=LR.N_LANES, rows=LR.N_ROWS)
        full = [[(float(px), float(py)) for px, py in ln] for ln in LM.map_to_bitmap(lanes, 0, top, W, ch)]
        pair = ego_lane(full, W, H)
        out[it["frame_id"]] = (None, None) if pair is None else (pair[0], pair[1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--owner-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items = read_owner(a.label_dir)
    rows = score_frames(items, model_pairs(items, a.owner_dir, load_model_runner(a.model)))
    res = {"model": str(a.model), "summary": summarize(rows), "frames": rows,
           "params": {"canvas": list(CANVAS), "thickness": THICK, "iou": 0.5, "crop_top_frac": CROP_TOP_FRAC}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("n", "frame_match_pct", "ego_left_pct", "ego_right_pct")} for k, v in res["summary"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
