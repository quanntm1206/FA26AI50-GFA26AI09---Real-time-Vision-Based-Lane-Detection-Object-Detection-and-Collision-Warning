"""amendment 59: leave-one-segment-out (LOSO) evaluation of the S12 / S13 / S14 / combination suppressors against the owner labels.

  python scripts/phone/loso_eval.py --replay E:/week_runs/a59/replay --labels E:/week_runs/label_t11/label_F.csv \
      --out E:/week_runs/a59/loso_pre.json --unlabelled E:/week_runs/a59/unlabelled.csv

Replay layout: <replay>/S0/<run folders> and <replay>/<FIX>/<point>/<run folders> (tracks.csv, run folder name contains the segment id).
Onset = lead level 0 -> >= 1 (as a73_label_onsets). An onset takes the label of the nearest label row of the same segment within 1.0 s
(`valid` + threat_developed y = valid threat; `invalid`; everything else labelled = neutral, not counted). No label within 1.0 s =
unlabelled, scored as invalid (pessimistic). Per fold the grid point with the best training score (invalid removed - 10 x valid threats
lost, both vs S0) is chosen on the other segments (ties: fewer lost, then the more conservative point = more onsets kept, then grid order)
and evaluated on the held-out segment.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MATCH_S = 1.0
LOST_WEIGHT = 10.0
TTC_TOL_S = 0.3
SEG_RE = re.compile(r"\d{8}_\d{6}")


# ------------------------------------------------------------------ loading
def run_onsets(tr: pd.DataFrame) -> list[tuple[float, float]]:
    """(t_s, lead ttc_s at the onset row; nan if none) for every lead level 0 -> >= 1 transition (max level over lead rows per video_ms)."""
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1].copy()
    lead["video_ms"] = pd.to_numeric(lead["video_ms"], errors="coerce")
    lead["level"] = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int)
    lead["ttc_s"] = pd.to_numeric(lead["ttc_s"], errors="coerce") if "ttc_s" in lead else np.nan
    lead = lead.dropna(subset=["video_ms"]).sort_values(["video_ms", "level"], ascending=[True, False], kind="stable")
    lead = lead.drop_duplicates("video_ms")
    out, prev = [], None
    for ms, lv, ttc in zip(lead["video_ms"], lead["level"], lead["ttc_s"]):
        if prev is not None and prev == 0 and lv >= 1:
            out.append((float(ms) / 1000.0, float(ttc)))
        prev = lv
    clusters: list[tuple[float, float]] = []       # as merge_onsets / the label sheets: an onset within 1.0 s of the first of its cluster is the same onset
    for t, ttc in out:
        if not clusters or t - clusters[-1][0] > MATCH_S:
            clusters.append((t, ttc))
    return clusters


def load_point(d: Path) -> dict[str, dict]:
    """{segment: {"onsets": [(t_s, ttc)], "dur_s": float}} of the run folders in d."""
    res: dict[str, dict] = {}
    for run in sorted(p for p in Path(d).iterdir() if (p / "tracks.csv").is_file()):
        m = SEG_RE.search(run.name)
        if not m:
            continue
        tr = pd.read_csv(run / "tracks.csv", usecols=lambda c: c in ("video_ms", "is_lead", "level", "ttc_s"))
        vm = pd.to_numeric(tr["video_ms"], errors="coerce")
        res[m.group(0)] = {"onsets": run_onsets(tr), "dur_s": float(vm.max()) / 1000.0 if vm.notna().any() else 0.0}
    return res


def load_labels(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype={"segment": str})
        df = df[["segment", "t_s", "label", "threat_developed"]].copy()
        df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
        df["threat_developed"] = df["threat_developed"].fillna("").astype(str).str.strip().str.lower()
        frames.append(df[df["label"] != ""])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["segment", "t_s", "label", "threat_developed"])
    out["kind"] = np.where(out["label"] == "invalid", "invalid",
                           np.where((out["label"] == "valid") & (out["threat_developed"] == "y"), "valid", "neutral"))
    return out.reset_index(drop=True)


def classify(point: dict, labels: pd.DataFrame) -> dict[str, dict]:
    """Per segment: n onsets, invalid count (incl. unlabelled), neutral count, unlabelled [(t, ttc)], valid {label_idx: first ttc}."""
    out = {}
    by_seg = {s: g for s, g in labels.groupby("segment")}
    for seg, info in point.items():
        g = by_seg.get(seg)
        lt = g["t_s"].to_numpy(float) if g is not None else np.zeros(0)
        lk = g["kind"].to_numpy() if g is not None else np.array([])
        li = g.index.to_numpy() if g is not None else np.zeros(0, int)
        c = {"n": len(info["onsets"]), "invalid": 0, "neutral": 0, "unlabelled": [], "valid": {}, "dur_s": info["dur_s"]}
        for t, ttc in info["onsets"]:
            j = int(np.argmin(np.abs(lt - t))) if len(lt) else -1
            if j < 0 or abs(lt[j] - t) > MATCH_S:
                c["unlabelled"].append((t, ttc))
                c["invalid"] += 1
            elif lk[j] == "invalid":
                c["invalid"] += 1
            elif lk[j] == "valid":
                c["valid"].setdefault(int(li[j]), ttc)
            else:
                c["neutral"] += 1
        out[seg] = c
    return out


# ------------------------------------------------------------------ evaluation
def seg_result(s0: dict, p: dict) -> dict:
    """Numbers of point p on one segment vs S0."""
    lost = sorted(set(s0["valid"]) - set(p["valid"]))
    kept = sorted(set(s0["valid"]) & set(p["valid"]))
    return {"invalid": p["invalid"], "invalid_s0": s0["invalid"], "removed": s0["invalid"] - p["invalid"], "lost": len(lost),
            "valid_s0": len(s0["valid"]), "valid": len(p["valid"]), "n": p["n"],
            "ttc_s0": [s0["valid"][k] for k in kept], "ttc_point": [p["valid"][k] for k in kept]}


def score_of(r: dict) -> float:
    return r["removed"] - LOST_WEIGHT * r["lost"]


def poisson_ci(k: int, hours: float, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) CI of a rate k / hours."""
    if hours <= 0:
        return (float("nan"), float("nan"))
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2.0
    hi = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2.0
    return lo / hours, hi / hours


def pick_point(points: list[str], res: dict[str, dict[str, dict]], train: list[str]) -> str:
    """Best training point: max score, then fewer lost, then more onsets kept (more conservative), then grid order."""
    def key(i_p):
        i, p = i_p
        rs = [res[p][s] for s in train if s in res[p]]
        return (-sum(score_of(r) for r in rs), sum(r["lost"] for r in rs), -sum(r["n"] for r in rs), i)
    return min(enumerate(points), key=key)[1]


def loso(points: list[str], res: dict[str, dict[str, dict]], segs: list[str]) -> dict:
    """res[point][seg] = seg_result. Returns the per-fold chosen point and the held-out result."""
    chosen, held = {}, {}
    for s in segs:
        best = pick_point(points, res, [t for t in segs if t != s])
        chosen[s] = best
        held[s] = res[best][s]
    return {"chosen": chosen, "held": held}


def aggregate(held: dict[str, dict], hours: float) -> dict:
    inv = sum(r["invalid"] for r in held.values())
    lo, hi = poisson_ci(inv, hours)
    ttc0 = [x for r in held.values() for x in r["ttc_s0"]]
    ttcp = [x for r in held.values() for x in r["ttc_point"]]
    ok = [(a, b) for a, b in zip(ttc0, ttcp) if np.isfinite(a) and np.isfinite(b)]
    return {"invalid": inv, "invalid_per_h": inv / hours if hours else None, "ci95": [lo, hi],
            "invalid_s0": sum(r["invalid_s0"] for r in held.values()),
            "invalid_removed": sum(r["removed"] for r in held.values()),
            "valid_lost": sum(r["lost"] for r in held.values()), "valid_s0": sum(r["valid_s0"] for r in held.values()),
            "score": sum(score_of(r) for r in held.values()),
            "lost_per_segment": {s: r["lost"] for s, r in held.items()},
            "max_lost_in_segment": max((r["lost"] for r in held.values()), default=0),
            "median_ttc_s0_kept": float(np.median([a for a, _ in ok])) if ok else None,
            "median_ttc_point_kept": float(np.median([b for _, b in ok])) if ok else None,
            "median_ttc_diff_paired": float(np.median([b - a for a, b in ok])) if ok else None, "n_ttc_pairs": len(ok)}


def gate(fix: str, agg: dict) -> dict:
    ok_score = agg["score"] > 0
    ok_seg = agg["max_lost_in_segment"] < 2
    d = agg["median_ttc_diff_paired"]
    ok_ttc = None if not fix.startswith(("S13", "COMBO")) else (d is None or d >= -TTC_TOL_S)
    return {"score_gt_0": bool(ok_score), "no_segment_loses_2": bool(ok_seg), "ttc_not_lower_by_0.3s": ok_ttc,
            "pass": bool(ok_score and ok_seg and (ok_ttc is None or ok_ttc))}


def cluster_unlabelled(items: list[tuple[str, float, str]]) -> pd.DataFrame:
    """items (segment, t_s, point) -> one row per cluster (<= MATCH_S from the first onset): segment, t_s, variants."""
    rows = []
    for seg in sorted({i[0] for i in items}):
        cur = None
        for _, t, v in sorted((i for i in items if i[0] == seg), key=lambda i: i[1]):
            if cur is not None and t - cur["t_s"] <= MATCH_S:
                cur["variants"].add(v)
            else:
                cur = {"segment": seg, "t_s": t, "variants": {v}}
                rows.append(cur)
    return pd.DataFrame([{"segment": r["segment"], "t_s": round(r["t_s"], 3), "variants": ";".join(sorted(r["variants"]))} for r in rows],
                        columns=["segment", "t_s", "variants"])


EMPTY = {"n": 0, "invalid": 0, "neutral": 0, "unlabelled": [], "valid": {}, "dur_s": 0}


def evaluate(replay: Path, labels: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    s0_pt = load_point(replay / "S0")
    segs = sorted(s0_pt)
    cls0 = classify(s0_pt, labels)
    hours = sum(v["dur_s"] for v in cls0.values()) / 3600.0
    unl: list[tuple[str, float, str]] = [(s, t, "S0") for s, c in cls0.items() for t, _ in c["unlabelled"]]
    s0_valid = sum(len(c["valid"]) for c in cls0.values())
    s0_inv = sum(c["invalid"] for c in cls0.values())
    lo, hi = poisson_ci(s0_inv, hours)
    out = {"segments": segs, "hours": hours,
           "S0": {"onsets": sum(c["n"] for c in cls0.values()), "invalid": s0_inv, "valid_threat": s0_valid,
                  "invalid_per_h": s0_inv / hours if hours else None, "ci95": [lo, hi],
                  "unlabelled_counted_invalid": sum(len(c["unlabelled"]) for c in cls0.values())}, "fixes": {}}
    for fdir in sorted(p for p in replay.iterdir() if p.is_dir() and p.name != "S0"):
        points = sorted(p.name for p in fdir.iterdir() if p.is_dir())
        res: dict[str, dict[str, dict]] = {}
        for pn in points:
            cl = classify(load_point(fdir / pn), labels)
            unl += [(s, t, f"{fdir.name}/{pn}") for s, c in cl.items() for t, _ in c["unlabelled"]]
            res[pn] = {s: seg_result(cls0[s], cl.get(s, EMPTY)) for s in segs}
        r = loso(points, res, segs)
        agg = aggregate(r["held"], hours)
        out["fixes"][fdir.name] = {"points": points, "chosen": r["chosen"], **agg, "gate": gate(fdir.name, agg),
                                   "grid_totals": {pn: {"removed": sum(res[pn][s]["removed"] for s in segs),
                                                        "lost": sum(res[pn][s]["lost"] for s in segs)} for pn in points}}
    return out, cluster_unlabelled(unl)


def table(out: dict) -> str:
    s0 = out["S0"]
    lines = ["| fix | invalid/h (95 % CI) | invalid | removed | valid-threat lost | score | worst segment lost | median TTC diff (s) | gate |",
             "|---|---|---|---|---|---|---|---|---|",
             f"| S0 | {s0['invalid_per_h']:.1f} ({s0['ci95'][0]:.1f}-{s0['ci95'][1]:.1f}) | {s0['invalid']} | 0 | 0 of {s0['valid_threat']} | 0 | 0 | - | - |"]
    for name, f in out["fixes"].items():
        d = f["median_ttc_diff_paired"]
        lines.append(f"| {name} | {f['invalid_per_h']:.1f} ({f['ci95'][0]:.1f}-{f['ci95'][1]:.1f}) | {f['invalid']} | {f['invalid_removed']} | "
                     f"{f['valid_lost']} of {f['valid_s0']} | {f['score']:+.0f} | {f['max_lost_in_segment']} | "
                     f"{'-' if d is None else f'{d:+.2f}'} | {'PASS' if f['gate']['pass'] else 'FAIL'} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--labels", type=Path, action="append", required=True, help="label csv (segment, t_s, label, threat_developed); repeatable")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--unlabelled", type=Path, default=None)
    a = ap.parse_args(argv)
    out, unl = evaluate(a.replay, load_labels(a.labels))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if a.unlabelled is not None:
        a.unlabelled.parent.mkdir(parents=True, exist_ok=True)
        unl.to_csv(a.unlabelled, index=False)
    print(table(out))
    print(f"unlabelled onset clusters: {len(unl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
