"""amendment 76 (V1 lead swap): re-select the lead row of phone-format runs with the PC corridor rule of pc_ttc_kitti.py, nothing else changed.

Per frame (distinct video_ms, row order kept): candidates = rows whose cls is a pc_ttc_kitti class (D1_TO_KITTI keys), box height > 1 px and a
numeric range_m; lateral = pc_ttc_kitti.lateral_m(u, y2, cx, cam_h, horizon_y) with cx, horizon_y = v0, cam_h = H of the segment in the A73
calibration (calib_a73_t11.json, the values run_tierb.py passes to pc_ttc_kitti); lead = the candidate with |lateral| <= HALF_W (1.75 m) and the
smallest range_m (first in row order on a tie, as Python min). is_lead := 1 on that row, 0 on every other row. No hold, no lane model.
Every other column is copied unchanged (string level); level / ttc_s are recomputed downstream by warn_rules_replay.py on the new lead rows.

  python scripts/ext75/a76_corridor_lead.py --runs /mnt/e/week_runs/a73/runs_identity --calib /mnt/e/week_runs/a58/calib_a73_t11.json \
      --out /mnt/e/week_runs/a76/V1/lead
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
from pc_ttc_kitti import D1_TO_KITTI, HALF_W, lateral_m  # noqa: E402

SEG_RE = re.compile(r"\d{8}_\d{6}")


def _num(v: str) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def select_rows(rows: list[dict], cx: float, cam_h: float, horizon_y: float) -> list[str]:
    """is_lead flag ("1" / "0") per row."""
    frames: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        frames.setdefault(r["video_ms"], []).append(i)
    flags = ["0"] * len(rows)
    for idx in frames.values():
        best, best_z = None, None
        for i in idx:
            r = rows[i]
            if r["cls"] not in D1_TO_KITTI:
                continue
            x1, y1, x2, y2, z = (_num(r[k]) for k in ("x1", "y1", "x2", "y2", "range_m"))
            if None in (x1, y1, x2, y2, z) or y2 - y1 <= 1:
                continue
            lat = lateral_m(0.5 * (x1 + x2), y2, cx, cam_h, horizon_y)
            if lat is None or abs(lat) > HALF_W:
                continue
            if best_z is None or z < best_z:
                best, best_z = i, z
        if best is not None:
            flags[best] = "1"
    return flags


def process(run: Path, out: Path, c: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for f in ("headless.json", "run.json"):
        if (run / f).is_file():
            shutil.copyfile(run / f, out / f)
    raw = (run / "tracks.csv").read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    with open(run / "tracks.csv", newline="", encoding="utf-8") as fi:
        rd = csv.DictReader(fi)
        fields, rows = rd.fieldnames, list(rd)
    old = [r["is_lead"] for r in rows]
    flags = select_rows(rows, c["cx"], c["H"], c["v0"])
    for r, f in zip(rows, flags):
        r["is_lead"] = f
    with open(out / "tracks.csv", "w", newline="", encoding="utf-8") as fo:
        wr = csv.DictWriter(fo, fieldnames=fields, lineterminator=eol)
        wr.writeheader()
        wr.writerows(rows)
    same = sum(int(_num(a) == 1) == int(b == "1") for a, b in zip(old, flags))
    return {"rows": len(rows), "lead_rows_in": sum(_num(a) == 1 for a in old), "lead_rows_out": flags.count("1"),
            "rows_same_is_lead": same, "rows_diff_is_lead": len(rows) - same}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    calib = json.loads(a.calib.read_text(encoding="utf-8"))
    summ = {}
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        m = SEG_RE.search(run.name)
        if not m or m.group(0) not in calib:
            continue
        summ[run.name] = process(run, a.out / run.name, calib[m.group(0)])
        print(json.dumps({"run": run.name, **summ[run.name]}), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "lead_summary.json").write_text(json.dumps({"amendment": "amendment_76", "rule": "pc corridor", "runs": summ}, indent=1),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
