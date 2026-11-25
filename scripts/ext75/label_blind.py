"""amendment 75: blind owner labelling of the NEW A73 warning onsets of all compared systems (no system name on the page).

Onsets with no owner label within loso_eval.MATCH_S (1 s) are taken from every system's A73 run folder (loso_eval.classify -> unlabelled),
merged across systems when within 1.0 s in the same segment, shuffled with seed 75 and renamed x75_0001...; each clip is
[t - 5 s, t + 5 s] of LaneTeach_<seg>.mp4 at 960 px (H.264 via ffmpeg), red border for t >= onset, green box = the warned lead box of
the first system of the cluster (box only, no name). Page = the label_t11 label.html UI with this DATA (same columns: label in
{valid, invalid, unsure}, threat_developed in {y, n}, note; IVBSS definition of amendment 37). The cluster -> systems map is written to a
separate private file (not next to the page).

  python scripts/ext75/label_blind.py --system OURS_PC=/mnt/f/a75_runs/OURS_PC/a73/replay --system LYNE=... \
      --out /mnt/f/a75_label --private /mnt/e/week_runs/a75/label_map_private.csv
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
import loso_eval as le  # noqa: E402
import stats_s0_s12 as st  # noqa: E402

VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
TEMPLATE = Path("/mnt/e/week_runs/label_t11/label.html")
MERGE_S, PRE, POST, OUT_W, SEED = 1.0, 5.0, 5.0, 960, 75
SEG_RE = re.compile(r"\d{8}_\d{6}")


def unlabelled(name: str, d: Path, labels: pd.DataFrame) -> list[dict]:
    out = []
    cls = le.classify(le.load_point(d), labels)
    for seg, c in cls.items():
        run = next((p for p in d.iterdir() if seg in p.name and (p / "tracks.csv").is_file()), None)
        tr = pd.read_csv(run / "tracks.csv") if run else None
        if tr is not None:
            tr = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1]
        for t, _ttc in c["unlabelled"]:
            box = None
            if tr is not None and len(tr):
                k = int(np.argmin(np.abs(pd.to_numeric(tr.video_ms, errors="coerce").to_numpy() / 1000.0 - t)))
                r = tr.iloc[k]
                if all(pd.notna(r[c2]) and str(r[c2]) != "" for c2 in ("x1", "y1", "x2", "y2")):
                    box = [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]
            out.append({"system": name, "segment": seg, "t_s": float(t), "box": box})
    return out


def cluster(items: list[dict]) -> list[dict]:
    items = sorted(items, key=lambda x: (x["segment"], x["t_s"]))
    cl: list[dict] = []
    for it in items:
        c = cl[-1] if cl else None
        if c and c["segment"] == it["segment"] and it["t_s"] - c["t_s"] <= MERGE_S:
            c["systems"].add(it["system"])
            if c["box"] is None:
                c["box"] = it["box"]
            continue
        cl.append({"segment": it["segment"], "t_s": it["t_s"], "box": it["box"], "systems": {it["system"]}})
    return cl


def cut_clip(seg: str, t: float, box, dst: Path) -> None:
    cap = cv2.VideoCapture(str(VIDEO / f"LaneTeach_{seg}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t0 = max(0.0, t - PRE)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = OUT_W / w
    oh = int(round(h * s / 2) * 2)
    ff = subprocess.Popen(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT_W}x{oh}",
                           "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", str(dst)], stdin=subprocess.PIPE)
    n = int((min(t + POST, 1e9) - t0) * fps)
    for _ in range(n):
        ok, img = cap.read()
        if not ok:
            break
        tc = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        img = cv2.resize(img, (OUT_W, oh))
        if tc >= t:
            cv2.rectangle(img, (0, 0), (OUT_W - 1, oh - 1), (0, 0, 255), 6)
        if box is not None and abs(tc - t) <= 0.5:
            x1, y1, x2, y2 = (int(v * s) for v in box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()


COLS = ["onset_id", "clip", "label", "threat_developed", "note"]


def page(data: list[dict], rows: list[dict]) -> str:
    """label_t11 label.html with its one-line declaration `const DATA = [...], COLS = [...], RAW = [...], KEY = ...;` rebuilt
    (DATA drives the UI, COLS / RAW the CSV export, KEY the localStorage progress -> a new key so old progress never mixes in)."""
    html = TEMPLATE.read_text(encoding="utf-8")
    i0 = html.index("const DATA = ")
    i1 = html.index(";\n", i0)
    decl = f"const DATA = {json.dumps(data)}, COLS = {json.dumps(COLS)}, RAW = {json.dumps(rows)}, KEY = \"fcw-labels-\" + \"label_a75\""
    return html[:i0] + decl + html[i1:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args(argv)
    labels = le.load_labels(st.LABELS)
    items = []
    for spec in a.system:
        name, d = spec.split("=", 1)
        items += unlabelled(name, Path(d), labels)
    cl = cluster(items)
    random.Random(SEED).shuffle(cl)
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    data, priv, rows = [], [], []
    for i, c in enumerate(cl, 1):
        oid = f"x75_{i:04d}"
        clip = f"clips/{oid}.mp4"
        if not a.no_clips and not (a.out / clip).is_file():
            cut_clip(c["segment"], c["t_s"], c["box"], a.out / clip)
        data.append({"id": oid, "clip": clip, "seg": "", "t": "", "mark": round(min(PRE, c["t_s"]), 2), "label": "", "threat": "", "note": "",
                     "group": "", "reason": "", "relabel": False})
        rows.append({"onset_id": oid, "clip": clip, "label": "", "threat_developed": "", "note": ""})
        priv.append({"onset_id": oid, "segment": c["segment"], "t_s": round(c["t_s"], 3), "systems": ";".join(sorted(c["systems"]))})
    pd.DataFrame(rows).to_csv(a.out / "labels.csv", index=False)
    a.private.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(priv).to_csv(a.private, index=False)
    (a.out / "label.html").write_text(page(data, rows), encoding="utf-8")
    (a.out / "README.md").write_text(
        "# Gán nhãn cảnh báo mới (amendment 75, ẩn tên hệ thống)\n\nMở label.html trong thư mục này (cùng chỗ với clips/). Mỗi clip là 10 s quanh một lần cảnh báo; "
        "viền đỏ = đang cảnh báo, hộp xanh = đối tượng được cảnh báo. Định nghĩa như các lần trước (IVBSS): valid = có xe / người trong đường đi thực tế "
        "hoặc dự định lúc cảnh báo; invalid = không có / đánh giá sai / nhiễu; unsure khi không chắc. threat_developed = y nếu tình huống nguy hiểm "
        "thực sự xảy ra. Gán xong bấm xuất (export) và lưu file vào thư mục này.\n", encoding="utf-8")
    print(json.dumps({"systems": [s.split("=")[0] for s in a.system], "raw_unlabelled": len(items), "clusters": len(cl)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
