"""amendment 63 stage 1: direction-aware miss-distance gate at the owner-labelled dev onsets (offline, onset level).

  python scripts/phone/miss_distance_eval.py --labels E:/week_runs/label_dev4/labels_owner_dev4.csv --s0 E:/week_runs/a61/replay_dev/S0 \
      --video-root E:/A73_raw/drive_20261004/raw/Movies/LaneTeach --calib-json E:/week_runs/a60/e1.json --out E:/week_runs/a63

Method is registered in docs/reports/app/app_fps_protocol_v1.json (amendment_63); this file only implements it. Matching, track rows and
frame reading are those of klt_lateral.py (amendment 62). Candidate A: lateral rate from the box-centre shift; candidate B: from the KLT
median shift. A blocked onset counts as removed (a later re-fire is not modelled).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import klt_lateral as kl  # noqa: E402

HW_GRID = (1.0, 1.25, 1.5, 2.0)
TTC_CAP_S = 4.0
CANDIDATES = ("A", "B")
MIN_INVALID_REMOVED = 10
GROUPS = ("invalid", "valid_threat", "valid_no_threat")


def centre_dus(rows: pd.DataFrame) -> list[float]:
    """Candidate A: box-centre shift between consecutive rows."""
    u = ((rows["x1"].to_numpy(float) + rows["x2"].to_numpy(float)) / 2).tolist()
    return [u[k + 1] - u[k] for k in range(len(u) - 1)]


def x_now_of(onset, calib: dict) -> float | None:
    """X_now of the onset row; None when y2 <= v0 + 2."""
    y2 = float(onset["y2"])
    if not np.isfinite(y2) or y2 <= calib["v0"] + 2:
        return None
    return float(((float(onset["x1"]) + float(onset["x2"])) / 2 - calib["cx"]) * calib["H"] / (y2 - calib["v0"]))


def row_record(base: dict, ctx: dict | None) -> dict:
    """One stage1_rows.csv row: X_now, ttc, v_A, v_B and the blocked flags for every hw."""
    rec = {"onset_id": base["onset_id"], "segment": base["segment"], "t_s": base["t_s"], "group": base["group"],
           "X_now": None, "ttc": None, "v_A": None, "v_B": None}
    x_now = ttc = v_a = v_b = None
    if ctx is not None:
        calib, rows = ctx["calib"], ctx["rows"]
        x_now = x_now_of(ctx["onset"], calib)
        t = ctx["onset"].get("ttc_s", np.nan)
        ttc = float(t) if t is not None and np.isfinite(t) else None
        if len(rows) >= 2:
            v_a = kl.v_lat_klt(rows, centre_dus(rows), calib)
            v_b = kl.v_lat_klt(rows, ctx["dus"], calib)
    rec.update({"X_now": x_now, "ttc": ttc, "v_A": v_a, "v_B": v_b})
    for cand, v in (("A", v_a), ("B", v_b)):
        for hw in HW_GRID:
            rec[f"blocked_{cand}_{hw}"] = bool(x_now is not None and kl.miss_block(x_now, v, ttc, hw, TTC_CAP_S))
    return rec


def summarize(df: pd.DataFrame) -> dict:
    """Per candidate per hw removal counts, pass, chosen_hw and B_vs_A."""
    n = {g: int((df["group"] == g).sum()) for g in GROUPS}
    res: dict = {"n": n, "ttc_cap_s": TTC_CAP_S, "hw_grid": list(HW_GRID), "candidates": {}}
    for cand in CANDIDATES:
        per_hw = {}
        for hw in HW_GRID:
            blocked = df[f"blocked_{cand}_{hw}"].astype(bool)
            per_hw[str(hw)] = {"invalid_removed": int((blocked & (df["group"] == "invalid")).sum()),
                               "valid_threat_removed": int((blocked & (df["group"] == "valid_threat")).sum()),
                               "valid_no_threat_removed": int((blocked & (df["group"] == "valid_no_threat")).sum())}
        passing = [hw for hw in HW_GRID if per_hw[str(hw)]["valid_threat_removed"] == 0
                   and per_hw[str(hw)]["invalid_removed"] >= MIN_INVALID_REMOVED]
        chosen = min(HW_GRID, key=lambda hw: (per_hw[str(hw)]["valid_threat_removed"], -per_hw[str(hw)]["invalid_removed"], hw))
        res["candidates"][cand] = {"per_hw": per_hw, "pass": bool(passing), "passing_hw": passing, "chosen_hw": chosen,
                                   "at_chosen": per_hw[str(chosen)]}
    a, b = res["candidates"]["A"], res["candidates"]["B"]
    res["B_vs_A"] = (b["at_chosen"]["invalid_removed"] - a["at_chosen"]["invalid_removed"]) if a["pass"] and b["pass"] else None
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--s0", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, required=True)
    ap.add_argument("--calib-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    labels, point, runs, calib_all = kl.load_inputs(a.labels, a.s0, a.calib_json)
    recs = [row_record(base, ctx) for base, ctx in kl.label_records(labels, point, runs, calib_all, a.video_root)]
    cols = (["onset_id", "segment", "t_s", "group", "X_now", "ttc", "v_A", "v_B"]
            + [f"blocked_A_{hw}" for hw in HW_GRID] + [f"blocked_B_{hw}" for hw in HW_GRID])
    df = pd.DataFrame(recs, columns=cols)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "stage1_rows.csv", index=False)
    res = summarize(df)
    (a.out / "stage1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for cand in CANDIDATES:
        c = res["candidates"][cand]
        print(f"{cand}: pass={c['pass']} chosen_hw={c['chosen_hw']} at_chosen={c['at_chosen']}")
    print(f"B_vs_A: {res['B_vs_A']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
