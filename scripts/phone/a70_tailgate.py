"""amendment 70: tailgating visual tier (fixed rule h 0.8 s) confirmed on fresh data (app_fps_protocol_v1 amendment_70).

A73: tier onsets / h on the 4 dev segments from the phone default runs (tracks.csv app lead + ego csv). Pre-check: the same code on the
11 test-segment phone runs must reproduce the 69c B12-replay h0.8 onset counts per segment.
CARLA: per LBRAKE episode of the new capture, GT headway = follow gap / ego speed (from the episode name). G_tailgate: GT headway <= 0.7 s
and collision -> tier on at t_c - 1.2 s. G_safe: GT headway >= 1.2 s -> tier on at any time before the lead starts braking (first frame
with phase 'brake' in frames.jsonl).

  python scripts/phone/a70_tailgate.py --phone-runs /mnt/e/week_runs/tier2/T --ego /mnt/e/week_runs/ego \
     --ref69c /mnt/e/week_runs/a69/headway/headway_tier.json --carla-work /mnt/f/a70_pc --carla-cap /mnt/f/carla_imm/cap_hw_tailgate_v1 \
     --out /mnt/e/week_runs/a70/a70_score.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import headway_tier as ht

H = 0.8
DEV = ("20261004_090054", "20261004_094055", "20261004_100056", "20261004_122655")
TAILGATE_MAX_S, SAFE_MIN_S = 0.7, 1.2
MAX_RATE, MIN_TAILGATE, MAX_SAFE = 8.0, 0.8, 0.2
EP_RE = re.compile(r"_(\d+)kmh_.*_g(\d+)_")


def gt_headway(episode: str) -> float | None:
    m = EP_RE.search(episode)
    return int(m.group(2)) / (int(m.group(1)) / 3.6) if m else None


def a73_onsets(run: Path, ego_dir: Path, seg: str) -> tuple[int, float]:
    ego = pd.read_csv(ego_dir / f"a73_{seg}.csv")
    s = ht.lead_series(pd.read_csv(run / "tracks.csv", usecols=["video_ms", "is_lead", "v2m_m"]), ego)
    hours = float(pd.to_numeric(ego["video_ms"], errors="coerce").max()) / 3.6e6
    return len(ht.tier_on(s, H)[1]), hours


def poisson_ci(k: int, hours: float) -> tuple[float, float]:
    """Exact 95 % interval of a Poisson rate (chi-square via scipy)."""
    from scipy.stats import chi2
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return lo / hours, hi / hours


def brake_start(cap: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in open(cap / "frames.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("phase") == "brake" and r["episode"] not in out:
            out[r["episode"]] = float(r["t_s"])
    return out


def carla(work: Path, cap: Path) -> dict:
    rows = pd.read_csv(work / "scores" / "imm_rows.csv")
    rows = rows[rows.family == "LBRAKE"]
    bstart = brake_start(cap)
    safe = lambda s: re.sub(r"[^0-9A-Za-z]", "x", s)   # noqa: E731
    per = []
    for r in rows.itertuples():
        d = work / "replay" / "camera_base" / f"base_T_{safe(r.episode)}"
        e = work / "ego" / f"a73_{safe(r.episode)}.csv"
        if not (d / "tracks.csv").is_file() or not e.is_file():
            per.append({"episode": r.episode, "missing": True})
            continue
        s = ht.lead_series(pd.read_csv(d / "tracks.csv", usecols=["video_ms", "is_lead", "v2m_m"]), pd.read_csv(e))
        on, ons = ht.tier_on(s, H)
        t = s["t_s"].to_numpy(float)
        ep = r.episode.split("__", 1)[-1]
        hw = gt_headway(ep)
        k = np.nonzero(t <= r.t_c - ht.LEAD_S + 1e-9)[0] if isinstance(r.t_c, float) and math.isfinite(r.t_c) else np.array([], int)
        tb = bstart.get(ep)
        per.append({"episode": r.episode, "gt_headway_s": hw, "collision": bool(r.collision), "t_c": r.t_c, "t_brake": tb,
                    "on_at_tc_minus_1p2": bool(len(k) > 0 and on[k[-1]]),
                    "on_before_brake": bool(tb is not None and any(o < tb for o in ons)),
                    "first_on_lead_s": (round(r.t_c - ons[0], 2) if ons and isinstance(r.t_c, float) and math.isfinite(r.t_c) else None)})
    df = pd.DataFrame(per)
    ok = df[df.get("missing", pd.Series(False, index=df.index)) != True]   # noqa: E712
    tg = ok[(ok.gt_headway_s <= TAILGATE_MAX_S) & ok.collision]
    sf = ok[ok.gt_headway_s >= SAFE_MIN_S]
    mid = ok[(ok.gt_headway_s > TAILGATE_MAX_S) & (ok.gt_headway_s < SAFE_MIN_S)]
    return {"n_lbrake": int(len(rows)), "n_missing": int(len(df) - len(ok)),
            "tailgate": {"n": int(len(tg)), "on": int(tg.on_at_tc_minus_1p2.sum()), "share": float(tg.on_at_tc_minus_1p2.mean()) if len(tg) else None,
                         "median_first_on_lead_s": float(tg.first_on_lead_s.dropna().median()) if tg.first_on_lead_s.notna().any() else None},
            "safe": {"n": int(len(sf)), "on_before_brake": int(sf.on_before_brake.sum()),
                     "share": float(sf.on_before_brake.mean()) if len(sf) else None},
            "mid_descriptive": {"n": int(len(mid)), "on_at_tc_minus_1p2": int(mid.on_at_tc_minus_1p2.sum()),
                                "on_before_brake": int(mid.on_before_brake.sum())},
            "episodes": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    for k in ("--phone-runs", "--ego", "--ref69c", "--carla-work", "--carla-cap", "--out"):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args(argv)
    ref = json.loads(a.ref69c.read_text(encoding="utf-8"))["a73_per_segment"]
    pre = {}
    for seg, v in ref.items():
        n, _ = a73_onsets(a.phone_runs / f"T_{seg}", a.ego, seg)
        pre[seg] = {"phone": n, "b12_replay_69c": v[f"h{H}"]}
    pre_ok = all(v["phone"] == v["b12_replay_69c"] for v in pre.values())
    dev = {}
    for seg in DEV:
        n, hrs = a73_onsets(a.phone_runs / f"T_{seg}", a.ego, seg)
        dev[seg] = {"onsets": n, "hours": hrs}
    k, hrs = sum(v["onsets"] for v in dev.values()), sum(v["hours"] for v in dev.values())
    rate = k / hrs
    c = carla(a.carla_work, a.carla_cap)
    gate = {"G_A73": rate <= MAX_RATE,
            "G_tailgate": c["tailgate"]["share"] is not None and c["tailgate"]["share"] >= MIN_TAILGATE,
            "G_safe": c["safe"]["share"] is not None and c["safe"]["share"] <= MAX_SAFE}
    gate["pass"] = all(gate.values())
    res = {"h": H, "precheck_11_test": {"ok": pre_ok, "per_segment": pre},
           "a73_dev": {"per_segment": dev, "onsets": k, "hours": hrs, "rate_per_h": rate, "poisson95": poisson_ci(k, hrs)},
           "carla": c, "gate": gate}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k2: v for k2, v in res.items() if k2 != "carla"}, indent=1))
    print(json.dumps({k2: v for k2, v in c.items() if k2 != "episodes"}, indent=1))
    print("OVERALL", "PASS" if gate["pass"] else "FAIL", gate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
