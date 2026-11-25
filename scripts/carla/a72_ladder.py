"""amendment 72: oracle ladder - where the FCW loses warning time (app_fps_protocol_v1 amendment_72).

Per warnable valid collision episode: R2 = first t >= t_vis with GT TTC <= threshold; R1 = same AND the app has a lead row at t with v2m_m
within 30 % of gt_gap_m; R0 = app onset (imm_rows t_l1 / t_aud). Lead time = t_c - onset (no onset -> 0). Audible components:
d_est = lead(R1) - lead(R0), d_perc = lead(R2) - lead(R1), d_rule = 2.4 - lead(R2). H72: median d_rule > both other medians with the 95 %
bootstrap interval of each difference excluding 0 (2000 resamples of episodes, seed 72). Range error |v2m - gap| / gap of the lead row per
class and GT gap bin.

  python scripts/carla/a72_ladder.py --rows E:/week_runs/a66/pc66b/scores_p2/imm_rows.csv --replay E:/week_runs/a66/pc66b/replay/camera_base \
      --gt E:/carla_imm_gt --extra-range F:/a70_pc/replay/camera_base=F:/carla_imm/cap_hw_tailgate_v1 --out E:/week_runs/a72/a72_ladder.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import imm_gt

THR = {"l1": 2.7, "aud": 1.5}
NHTSA_LVD_S = 2.4
MATCH_REL = 0.30
FAMS = ("LBRAKE", "REVEAL", "CUTIN")
TWO_WHEEL = ("MOTOb", "MOTO_CUTIN", "MOTO")
GAP_BINS = [(0, 10), (10, 20), (20, 40), (40, 1e9)]


def safe(ep: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "x", ep)


def lead_rows(tracks: Path) -> pd.DataFrame:
    tr = pd.read_csv(tracks, usecols=["video_ms", "is_lead", "v2m_m"])
    tr = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1].copy()
    tr["t"] = pd.to_numeric(tr.video_ms, errors="coerce") / 1000.0
    tr["r"] = pd.to_numeric(tr.v2m_m, errors="coerce")
    return tr.dropna(subset=["t", "r"]).sort_values("r").drop_duplicates("t").sort_values("t")[["t", "r"]]


def lead_at(lr: pd.DataFrame, t: float, tol: float = 0.06) -> float | None:
    if lr.empty:
        return None
    i = int(np.argmin(np.abs(lr.t.to_numpy() - t)))
    return float(lr.r.iloc[i]) if abs(lr.t.iloc[i] - t) <= tol else None


def onsets(frames: list[dict], lr: pd.DataFrame, t_vis: float, thr: float) -> tuple[float | None, float | None]:
    """(R2 onset, R1 onset) for one threshold."""
    r2 = r1 = None
    for f in frames:
        if f["t_s"] < t_vis - 1e-9:
            continue
        ttc = imm_gt.gt_ttc(f)
        if ttc is None or ttc > thr:
            continue
        if r2 is None:
            r2 = f["t_s"]
        gap = imm_gt._num(f.get("gt_gap_m"))
        rng = lead_at(lr, f["t_s"])
        if rng is not None and gap and abs(rng - gap) <= MATCH_REL * gap:
            r1 = f["t_s"]
            break
    return r2, r1


def lead(t_c: float, t: float | None) -> float:
    return 0.0 if t is None or not np.isfinite(t) else max(0.0, t_c - t)


def boot_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 72) -> list[float]:
    """95 % percentile interval of median(a) - median(b), resampling episodes (paired)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def load_frames(gt: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for cap in gt.iterdir():
        f = cap / "frames.jsonl"
        if f.is_file():
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                out.setdefault(f"{cap.name}__{r['episode']}", []).append(r)
    for v in out.values():
        v.sort(key=lambda x: x["t_s"])
    return out


def range_errors(frames: dict[str, list[dict]], replay: Path, prefix: str = "") -> pd.DataFrame:
    recs = []
    for ep, fr in frames.items():
        d = replay / f"base_T_{safe(prefix + ep if prefix else ep)}"
        if not (d / "tracks.csv").is_file():
            continue
        lr = lead_rows(d / "tracks.csv")
        scen = fr[0].get("scenario", "")
        cls = "two_wheeler" if scen in TWO_WHEEL else "car"
        for f in fr:
            gap = imm_gt._num(f.get("gt_gap_m"))
            if not f.get("hazard_inpath") or not gap or gap <= 0:
                continue
            rng = lead_at(lr, f["t_s"])
            if rng is None:
                continue
            b = next(f"{lo}-{hi if hi < 1e8 else 'inf'}" for lo, hi in GAP_BINS if lo <= gap < hi)
            recs.append({"cls": cls, "bin": b, "rel_err": abs(rng - gap) / gap, "signed": (rng - gap) / gap})
    return pd.DataFrame(recs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--extra-range", default="", help="<replay dir>=<capture dir> for the range-error part only")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    frames = load_frames(a.gt)
    rows = pd.read_csv(a.rows)
    el = rows[(rows.valid == True) & (rows.warnable == True) & (rows.collision == True)]   # noqa: E712
    per = []
    for r in el.itertuples():
        fr = frames.get(r.episode)
        d = a.replay / f"base_T_{safe(r.episode)}"
        if not fr or not (d / "tracks.csv").is_file():
            continue
        lr = lead_rows(d / "tracks.csv")
        rec = {"episode": r.episode, "family": r.family, "cls": "two_wheeler" if r.scenario in TWO_WHEEL else "car"}
        for k, thr in THR.items():
            r2, r1 = onsets(fr, lr, r.t_vis, thr)
            app = getattr(r, f"t_{k}")
            rec.update({f"R2_{k}": lead(r.t_c, r2), f"R1_{k}": lead(r.t_c, r1),
                        f"R0_{k}": lead(r.t_c, app if isinstance(app, float) and np.isfinite(app) else None)})
        rec.update({"d_est": rec["R1_aud"] - rec["R0_aud"], "d_perc": rec["R2_aud"] - rec["R1_aud"], "d_rule": NHTSA_LVD_S - rec["R2_aud"]})
        per.append(rec)
    df = pd.DataFrame(per)

    def summary(g: pd.DataFrame) -> dict:
        s = {"n": int(len(g))}
        for c in ("R2_l1", "R1_l1", "R0_l1", "R2_aud", "R1_aud", "R0_aud", "d_est", "d_perc", "d_rule"):
            s[c] = round(float(g[c].median()), 3)
        return s

    main_set = df[df.family.isin(FAMS)]
    res = {"pooled": summary(main_set), "by_family": {f: summary(g) for f, g in df.groupby("family")},
           "by_class": {c: summary(g) for c, g in main_set.groupby("cls")}}
    rule, perc, est = (main_set[c].to_numpy(float) for c in ("d_rule", "d_perc", "d_est"))
    ci_rp, ci_re = boot_diff(rule, perc), boot_diff(rule, est)
    res["H72"] = {"median_rule_minus_perc": float(np.median(rule) - np.median(perc)), "ci95_rule_minus_perc": ci_rp,
                  "median_rule_minus_est": float(np.median(rule) - np.median(est)), "ci95_rule_minus_est": ci_re,
                  "supported": bool(np.median(rule) > np.median(perc) and np.median(rule) > np.median(est) and ci_rp[0] > 0 and ci_re[0] > 0)}
    re_err = [range_errors(frames, a.replay)]
    for spec in filter(None, a.extra_range.split(",")):
        rep, cap = spec.split("=")
        fr2: dict[str, list[dict]] = {}
        capp = Path(cap)
        for line in open(capp / "frames.jsonl", encoding="utf-8"):
            x = json.loads(line)
            fr2.setdefault(f"{capp.name}__{x['episode']}", []).append(x)
        for v in fr2.values():
            v.sort(key=lambda x: x["t_s"])
        re_err.append(range_errors(fr2, Path(rep)))
    rerr = pd.concat(re_err)
    res["range_error"] = {f"{c}|{b}": {"n": int(len(g)), "median_abs_rel": round(float(g.rel_err.median()), 3),
                                       "median_signed_rel": round(float(g.signed.median()), 3)}
                          for (c, b), g in rerr.groupby(["cls", "bin"])}
    df.to_csv(a.out.with_suffix(".csv"), index=False)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print("H72", "SUPPORTED" if res["H72"]["supported"] else "NOT SUPPORTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
