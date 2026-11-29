"""stats_plan_v1 a-c (app_fps_protocol_v1): S0 vs S12 (B12) on the 11 A73 segments with intervals.

a) paired percentile bootstrap over segments (10000 resamples, seed 73) of the difference S12 - S0 in false level>=1 / h, false audible / h
   and the number of valid threats lost; b) exact Poisson 95 % interval of every rate; c) alarm PPV = valid / (valid + invalid) onsets,
   Wilson 95 % (level >= 1 and audible).

  python scripts/phone/stats_s0_s12.py --s0 /mnt/e/week_runs/a59/replay/S0 --s12 /mnt/e/week_runs/a68/replay/B12/m2 \
      --out /mnt/e/week_runs/stats/s0_s12.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import loso_eval as le
import tier_eval as te

LABELS = [Path("/mnt/e/week_runs/label_t11/label_F.csv"), Path("/mnt/e/week_runs/label_a59/labels.csv")]
TIERS = Path("/mnt/e/week_runs/label_tier/labels.csv")


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def per_segment(d: Path, lab_lvl, lab_t) -> dict[str, dict]:
    cls = le.classify(le.load_point(d), lab_lvl)
    aud = {}
    runs = te.load_runs(d)
    by_seg = {s: g.reset_index(drop=True) for s, g in lab_t.groupby("segment")}
    for s, c in cls.items():
        a = te.score_segment("I0", runs[s]["audible"], by_seg[s], c["dur_s"]) if s in runs and s in by_seg else None
        valid_onsets = c["n"] - c["invalid"] - c["neutral"]
        aud[s] = {"hours": c["dur_s"] / 3600.0, "l1_invalid": c["invalid"], "l1_valid_onsets": valid_onsets, "valid_set": sorted(c["valid"]),
                  "aud_invalid": a["invalid"] if a else 0, "aud_onsets": a["audible"] if a else 0,
                  "aud_valid_onsets": (a["audible"] - a["invalid"] - a["neutral"]) if a else 0}
    return aud


def totals(seg: dict[str, dict]) -> dict:
    h = sum(v["hours"] for v in seg.values())
    out = {"hours": h}
    for k in ("l1", "aud"):
        inv = sum(v[f"{k}_invalid"] for v in seg.values())
        val = sum(v[f"{k}_valid_onsets"] for v in seg.values())
        lo, hi = le.poisson_ci(inv, h)
        out[k] = {"invalid": inv, "invalid_per_h": inv / h, "poisson95": [lo, hi], "valid_onsets": val,
                  "ppv": val / (val + inv) if val + inv else None, "ppv_wilson95": wilson(val, val + inv)}
    out["valid_threats_caught"] = sum(len(v["valid_set"]) for v in seg.values())
    return out


def bootstrap(s0: dict, s12: dict, n: int = 10000, seed: int = 73) -> dict:
    segs = sorted(set(s0) & set(s12))
    h = np.array([s0[s]["hours"] for s in segs])
    m = {k: (np.array([s0[s][k] for s in segs], float), np.array([s12[s][k] for s in segs], float)) for k in ("l1_invalid", "aud_invalid")}
    lost = np.array([len(set(s0[s]["valid_set"]) - set(s12[s]["valid_set"])) for s in segs], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(segs), size=(n, len(segs)))
    res = {}
    for k, (a, b) in m.items():
        d = (b[idx].sum(1) - a[idx].sum(1)) / h[idx].sum(1)
        res[f"{k}_per_h_diff_s12_minus_s0"] = {"point": float((b.sum() - a.sum()) / h.sum()), "ci95": [float(np.percentile(d, 2.5)),
                                                                                                      float(np.percentile(d, 97.5))]}
    dl = lost[idx].sum(1)
    res["valid_threats_lost"] = {"point": int(lost.sum()), "ci95": [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))]}
    res["segments"] = len(segs)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--s0", type=Path, required=True)
    ap.add_argument("--s12", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    lab_lvl = le.load_labels(LABELS)
    lab_t = te.attach_tiers(te.load_label_table(LABELS), te.load_tiers(TIERS))
    s0, s12 = per_segment(a.s0, lab_lvl, lab_t), per_segment(a.s12, lab_lvl, lab_t)
    res = {"S0": totals(s0), "S12": totals(s12), "bootstrap": bootstrap(s0, s12)}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
