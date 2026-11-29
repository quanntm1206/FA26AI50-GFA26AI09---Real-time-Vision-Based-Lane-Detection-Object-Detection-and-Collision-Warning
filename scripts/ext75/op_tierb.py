"""amendment 75 tier B for openpilot (OP) and flowpilot (FP): their model lead (x, v, prob) into OUR warning rule, written as tracks.csv.

Input: per-frame csv of scripts/oprun/op_offline.py / scripts/ext_fcw/flowpilot_run.py (t_s, src_t_s, lead_x, lead_y, lead_v, lead_a, lead_prob,
...), 20 Hz. Lead valid when lead_prob > 0.5 (openpilot radard get_lead: lead_prob > .5). Closing = v_ego - lead_v (model lead v is the
absolute lead speed); TTC = lead_x / closing when closing > 0.5 m/s (the app's min closing). Our rule: stage_gate on40 (range <= 40 m,
closing <= 25 m/s) and TtcHysteresis with the app's thresholds / off thresholds / min hold (warn_rules_replay.load_params, depth_ttc_v1.json);
the hysteresis restarts when the lead disappears or jumps by more than 30 % in range (a new lead). One lead row per frame (track_id = lead
episode), video_ms = src_t_s * 1000 (video time). Ego speed: A73 ego csv (video_ms, speed_mps); comma2k19 CAN speed (processed_log/CAN/speed).

  python scripts/ext75/op_tierb.py --system OP --src E:/week_runs/a58/op_a73 --dataset a73 --ego-dir E:/week_runs/ego --out F:/a75_runs/OP/a73/replay
  python scripts/ext75/op_tierb.py --system OP --src E:/week_runs/a58/op_c2k --dataset c2k --index E:/week_runs/c2k/index.txt --out F:/a75_runs/OP/c2k
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
import warn_rules_replay as wr  # noqa: E402

HEADER = ["t_ns", "frame_id", "video_ms", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "range_m", "v2m_m", "ttc_s", "level", "is_lead",
          "fuc_status", "predicted"]
PROB_MIN = 0.5
MIN_CLOSING = 0.5
NEW_LEAD_JUMP = 0.30


def levels(df: pd.DataFrame, v_ego: np.ndarray, params: dict) -> pd.DataFrame:
    kf = params["kf"]
    hyst = None
    tid, prev_x = 0, None
    rows = []
    for i, r in enumerate(df.itertuples()):
        t = float(r.src_t_s)
        valid = r.lead_prob > PROB_MIN and np.isfinite(r.lead_x) and r.lead_x > 0
        if not valid:
            hyst, prev_x = None, None
            continue
        if prev_x is None or abs(r.lead_x - prev_x) > NEW_LEAD_JUMP * prev_x:
            tid += 1
            hyst = wr.TtcHysteresis(params["warn_s"], params["critical_s"], kf["warn_off_s"], kf["critical_off_s"], kf["min_hold_s"])
        prev_x = float(r.lead_x)
        closing = v_ego[i] - float(r.lead_v) if np.isfinite(v_ego[i]) else np.nan
        ttc = float(r.lead_x) / closing if np.isfinite(closing) and closing > MIN_CLOSING else None
        g = wr.stage_gate(float(r.lead_x), ttc)
        lv = hyst.step(None if g is None else 1.0 / g, t) if g is not None else hyst.step(None, t)
        rows.append([int(round(t * 1e9)), i + 1, int(round(t * 1000)), tid, "car", f"{r.lead_prob:.4f}", "", "", "", "",
                     f"{r.lead_x:.3f}", f"{r.lead_x:.3f}", "" if g is None else f"{g:.4f}", lv, 1, "", 0])
    return pd.DataFrame(rows, columns=HEADER)


def ego_at(times_s: np.ndarray, ego_t_s: np.ndarray, ego_v: np.ndarray, tol: float = 0.3) -> np.ndarray:
    o = np.argsort(ego_t_s)
    et, ev = ego_t_s[o], ego_v[o]
    j = np.clip(np.searchsorted(et, times_s), 1, len(et) - 1)
    k = np.where(np.abs(et[j - 1] - times_s) <= np.abs(et[j] - times_s), j - 1, j)
    return np.where(np.abs(et[k] - times_s) <= tol, ev[k], np.nan)


def c2k_speed(seg_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    d = seg_dir / "processed_log" / "CAN" / "speed"
    t, v = np.load(d / "t"), np.load(d / "value").reshape(-1)
    ft = np.load(seg_dir / "global_pose" / "frame_times")
    return t - ft[0], v                      # seconds from the first video frame


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", choices=("OP", "FP"), required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dataset", choices=("a73", "c2k"), required=True)
    ap.add_argument("--ego-dir", type=Path)
    ap.add_argument("--index", type=Path, help="c2k: index.txt (cNNN <segment dir>)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    params = wr.load_params()
    seg_dirs = {}
    if a.dataset == "c2k":
        for line in open(a.index, encoding="utf-8"):
            p = line.split()
            if len(p) == 2:
                seg_dirs[p[0]] = Path(re.sub(r"^/mnt/([a-z])/", lambda m: f"{m.group(1).upper()}:/", p[1]))
    summary = {}
    for f in sorted(a.src.glob("*.csv")):
        if f.stem.endswith("_onsets"):
            continue
        df = pd.read_csv(f)
        ts = df.src_t_s.to_numpy(float)
        if a.dataset == "a73":
            eg = pd.read_csv(a.ego_dir / f"a73_{f.stem}.csv")
            v = ego_at(ts, eg.video_ms.to_numpy(float) / 1000.0, eg.speed_mps.to_numpy(float))
            run = a.out / f"T_{f.stem}"
        else:
            if f.stem not in seg_dirs:
                continue
            et, ev = c2k_speed(seg_dirs[f.stem])
            v = ego_at(ts, et, ev)
            run = a.out / f.stem
        tr = levels(df, v, params)
        run.mkdir(parents=True, exist_ok=True)
        tr.to_csv(run / "tracks.csv", index=False)
        rc = {"range": f"{a.system.lower()}_lead", "ttc": "x_over_closing", "lead": f"{a.system.lower()}_model"}
        (run / "run.json").write_text(json.dumps({"mode": "ext75", "settings": {"run_config": rc}}), encoding="utf-8")
        (run / "headless.json").write_text(json.dumps({"video": f.stem, "run_config": rc}), encoding="utf-8")
        summary[f.stem] = {"frames": int(len(df)), "lead_rows": int(len(tr)), "onsets_l1": int(((tr.level >= 1) & (tr.level.shift(1, fill_value=0) == 0)).sum())}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"runs": len(summary), "onsets_l1": sum(v["onsets_l1"] for v in summary.values())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
