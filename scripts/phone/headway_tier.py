"""amendment 69c: headway (tailgating) visual tier, no sound, levels 1 / 2 unchanged.

Tier on when headway = lead range / ego speed <= h with ego speed > 30 km/h, held >= 1.0 s (onset = the moment it turns on); off when the
condition fails. A73: tier onsets / h per segment (B12 replay lead rows + ego csv), h chosen per LOSO fold = the smallest h whose CARLA
condition holds (CARLA does not depend on the fold) -> held-out rate. CARLA: LBRAKE warnable episodes with the tier on at t_c - 1.2 s.
Gate (amendment_69.69c_headway_tier.gate): held-out A73 rate <= 6 / h AND CARLA share >= 0.8.

  python scripts/phone/headway_tier.py --a73-replay /mnt/e/week_runs/a68/replay/B12/m2 --a73-ego /mnt/e/week_runs/ego \
      --carla-replay /mnt/e/week_runs/a66/pc66b/replay/camera_base --carla-ego /mnt/e/week_runs/a66/pc66b/ego \
      --carla-rows /mnt/e/week_runs/a66/pc66b/scores_p2/imm_rows.csv --out /mnt/e/week_runs/a69/headway
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

H_GRID = (0.6, 0.8, 1.0)
V_MIN_MPS = 30 / 3.6
HOLD_S = 1.0
LEAD_S = 1.2
MAX_RATE = 6.0
MIN_CARLA = 0.8
SEG_RE = re.compile(r"\d{8}_\d{6}")


def lead_series(tracks: pd.DataFrame, ego: pd.DataFrame) -> pd.DataFrame:
    """Per video_ms of the lead: t_s, range_m (v2m_m), ego speed (nearest ego sample <= 150 ms)."""
    tr = tracks[pd.to_numeric(tracks["is_lead"], errors="coerce").fillna(0) == 1]
    tr = tr.assign(vm=pd.to_numeric(tr["video_ms"], errors="coerce"), r=pd.to_numeric(tr["v2m_m"], errors="coerce"))
    tr = tr.dropna(subset=["vm"]).sort_values("r").drop_duplicates("vm").sort_values("vm")
    em = pd.to_numeric(ego["video_ms"], errors="coerce").to_numpy(float)
    es = pd.to_numeric(ego["speed_mps"], errors="coerce").to_numpy(float)
    o = np.argsort(em)
    em, es = em[o], es[o]
    vm = tr["vm"].to_numpy(float)
    j = np.clip(np.searchsorted(em, vm), 1, max(len(em) - 1, 1)) if len(em) else np.zeros(len(vm), int)
    if len(em):
        lo, hi = np.maximum(j - 1, 0), np.minimum(j, len(em) - 1)
        k = np.where(np.abs(em[lo] - vm) <= np.abs(em[hi] - vm), lo, hi)
        v = np.where(np.abs(em[k] - vm) <= 150.0, es[k], np.nan)
    else:
        v = np.full(len(vm), np.nan)
    return pd.DataFrame({"t_s": vm / 1000.0, "range_m": tr["r"].to_numpy(float), "v_ego": v})


def tier_on(s: pd.DataFrame, h: float, hold_s: float = HOLD_S, v_min: float = V_MIN_MPS, gap_s: float = 0.3) -> tuple[np.ndarray, list[float]]:
    """(on flags per row, onset times). The condition must hold continuously (rows <= gap_s apart) for hold_s before the tier turns on."""
    t, r, v = s["t_s"].to_numpy(float), s["range_m"].to_numpy(float), s["v_ego"].to_numpy(float)
    cond = np.isfinite(r) & np.isfinite(v) & (v > v_min) & (r / np.where(v > 0, v, np.nan) <= h)
    on = np.zeros(len(t), bool)
    onsets, start = [], None
    for i in range(len(t)):
        if cond[i] and (i == 0 or not cond[i - 1] or t[i] - t[i - 1] > gap_s):
            start = t[i] if cond[i] else None
        if not cond[i]:
            start = None
        if cond[i] and start is not None and t[i] - start >= hold_s - 1e-9:
            on[i] = True
            if i == 0 or not on[i - 1]:
                onsets.append(float(t[i]))
    return on, onsets


def a73_rates(replay: Path, ego_dir: Path) -> dict[str, dict]:
    out = {}
    for run in sorted(p for p in replay.iterdir() if (p / "tracks.csv").is_file()):
        m = SEG_RE.search(run.name)
        if not m:
            continue
        seg = m.group(0)
        ego = pd.read_csv(ego_dir / f"a73_{seg}.csv")
        s = lead_series(pd.read_csv(run / "tracks.csv", usecols=["video_ms", "is_lead", "v2m_m"]), ego)
        dur_h = float(pd.to_numeric(ego["video_ms"], errors="coerce").max()) / 3.6e6
        out[seg] = {"hours": dur_h, **{f"h{h}": len(tier_on(s, h)[1]) for h in H_GRID}}
    return out


def carla_share(replay: Path, ego_dir: Path, rows_csv: Path) -> dict[str, dict]:
    rows = pd.read_csv(rows_csv)
    w = rows[(rows.warnable == True) & (rows.family == "LBRAKE")]   # noqa: E712
    safe = lambda s: re.sub(r"[^0-9A-Za-z]", "x", s)   # noqa: E731
    res = {f"h{h}": {"n": 0, "on_1p2": 0} for h in H_GRID}
    for r in w.itertuples():
        d = replay / f"base_T_{safe(r.episode)}"
        e = ego_dir / f"a73_{safe(r.episode)}.csv"
        if not (d / "tracks.csv").is_file() or not e.is_file():
            continue
        s = lead_series(pd.read_csv(d / "tracks.csv", usecols=["video_ms", "is_lead", "v2m_m"]), pd.read_csv(e))
        for h in H_GRID:
            on, _ = tier_on(s, h)
            t = s["t_s"].to_numpy(float)
            k = np.nonzero(t <= r.t_c - LEAD_S + 1e-9)[0]
            res[f"h{h}"]["n"] += 1
            res[f"h{h}"]["on_1p2"] += int(len(k) > 0 and bool(on[k[-1]]))
    for v in res.values():
        v["share"] = v["on_1p2"] / v["n"] if v["n"] else None
    return res


def loso(a73: dict, carla: dict) -> dict:
    segs = sorted(a73)
    ok_h = [h for h in H_GRID if (carla[f"h{h}"]["share"] or 0) >= MIN_CARLA - 1e-9]
    chosen, onsets, hours = {}, 0, 0.0
    for s in segs:
        train = [x for x in segs if x != s]
        cand = ok_h or list(H_GRID)
        best = min(cand, key=lambda h: (sum(a73[x][f"h{h}"] for x in train) / sum(a73[x]["hours"] for x in train), h))
        chosen[s] = best
        onsets += a73[s][f"h{best}"]
        hours += a73[s]["hours"]
    rate = onsets / hours if hours else None
    share = {s: carla[f"h{chosen[s]}"]["share"] for s in segs}
    min_share = min(v for v in share.values() if v is not None) if share else None
    return {"chosen": chosen, "held_out_onsets": onsets, "hours": hours, "held_out_rate_per_h": rate, "carla_share_of_chosen": share,
            "gate": {"a73_rate_le_6": bool(rate is not None and rate <= MAX_RATE), "carla_ge_0.8": bool(min_share is not None and min_share >= MIN_CARLA),
                     "pass": bool(rate is not None and rate <= MAX_RATE and min_share is not None and min_share >= MIN_CARLA)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for k in ("--a73-replay", "--a73-ego", "--carla-replay", "--carla-ego", "--carla-rows", "--out"):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    a73 = a73_rates(a.a73_replay, a.a73_ego)
    carla = carla_share(a.carla_replay, a.carla_ego, a.carla_rows)
    tot_h = sum(v["hours"] for v in a73.values())
    pooled = {f"h{h}": sum(v[f"h{h}"] for v in a73.values()) / tot_h for h in H_GRID}
    res = {"a73_per_segment": a73, "a73_pooled_rate_per_h": pooled, "carla_lbrake": carla, "loso": loso(a73, carla)}
    (a.out / "headway_tier.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"a73_pooled_rate_per_h": pooled, "carla_lbrake": carla, "loso": res["loso"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
