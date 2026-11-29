"""amendment 73 G1: median signed relative range error of rider vs car lead rows on the CARLA amendment 70 capture, with the old Cyclist prior
and with H_rider (rider rows scaled by H_rider / 1.761, exact for v2m). Gate: rider - car <= 0.10 in the GT gap bins < 10 m and 10-20 m.

  python scripts/phone/a73_range_gate.py --cap F:/carla_imm/cap_hw_tailgate_v1 --replay F:/a70_pc/replay/camera_base \
      --prior E:/week_runs/a73/rider_prior.json --out E:/week_runs/a73/g1_range.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

OLD = 1.7609398183829443
BINS = [(0, 10, "lt10"), (10, 20, "10_20"), (20, 40, "20_40")]
MAX_DIFF = 0.10


def rows(cap: Path, replay: Path) -> pd.DataFrame:
    gt: dict[str, dict] = {}
    for line in open(cap / "frames.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("hazard_inpath") and r.get("gt_gap_m", 0) > 0:
            gt.setdefault(r["episode"], {})[round(r["t_s"], 1)] = r["gt_gap_m"]
    recs = []
    for ep, fr in gt.items():
        d = replay / f"base_T_{re.sub(r'[^0-9A-Za-z]', 'x', cap.name + '__' + ep)}"
        if not (d / "tracks.csv").is_file():
            continue
        tr = pd.read_csv(d / "tracks.csv", usecols=["video_ms", "is_lead", "cls", "v2m_m"])
        tr = tr[(tr.is_lead == 1) & tr.cls.isin(["car", "rider"])]
        for r in tr.itertuples():
            g = fr.get(round(r.video_ms / 1000.0, 1))
            if g and pd.notna(r.v2m_m):
                recs.append({"cls": r.cls, "gap": g, "v2m": float(r.v2m_m)})
    return pd.DataFrame(recs)


def gate(df: pd.DataFrame, h_rider: float) -> dict:
    df = df.copy()
    df["v2m_new"] = df.v2m.where(df.cls != "rider", df.v2m * h_rider / OLD)
    out = {}
    for lo, hi, name in BINS:
        b = df[(df.gap >= lo) & (df.gap < hi)]
        e = {}
        for c in ("car", "rider"):
            s = b[b.cls == c]
            e[c] = {"n": int(len(s)), "old": float(((s.v2m - s.gap) / s.gap).median()) if len(s) else None,
                    "new": float(((s.v2m_new - s.gap) / s.gap).median()) if len(s) else None}
        diff_old = e["rider"]["old"] - e["car"]["old"] if e["rider"]["n"] and e["car"]["n"] else None
        diff_new = e["rider"]["new"] - e["car"]["new"] if e["rider"]["n"] and e["car"]["n"] else None
        out[name] = {**e, "rider_minus_car_old": diff_old, "rider_minus_car_new": diff_new}
    out["pass"] = all(out[n]["rider_minus_car_new"] is not None and out[n]["rider_minus_car_new"] <= MAX_DIFF for n in ("lt10", "10_20"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for k in ("--cap", "--replay", "--prior", "--out"):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    h = json.loads(a.prior.read_text(encoding="utf-8"))["H_rider_m"]
    res = {"H_rider_m": h, **gate(rows(a.cap, a.replay), h)}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print("G1", "PASS" if res["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
