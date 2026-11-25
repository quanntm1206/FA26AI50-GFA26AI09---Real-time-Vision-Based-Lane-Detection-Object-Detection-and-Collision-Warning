"""amendment 64: warning-tier evaluation (audible / imminent rules I0, I1_A2..A4 against the owner tier labels).

  python scripts/phone/tier_eval.py --tiers E:/week_runs/label_tier/labels.csv --labels <label csv> [--labels ...] \
      --s0 <S0 replay dir> --out <dir> [--loso] [--retest E:/week_runs/label_tier/labels_retest.csv]

S0 replay dir = run folders (tracks.csv, folder name contains the segment id), as loso_eval.load_point.
Audible onset = lead level transition (< 2 -> 2), per video_ms the max-level lead row, clustered within 1.0 s. Rules: I0 = all audible
onsets; I1_A{2,3,4} keep an onset only if a_req = v_close^2 / (2 * max(range_m - 2, 0.5)) >= A with v_close = v2m_m / ttc_s (nan -> drop).
An audible onset belongs to the labelled onset of the same segment with the latest t_s in [t_aud - 6, t_aud + 1]; none = unlabelled = invalid.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loso_eval as le  # noqa: E402

CLUSTER_S = 1.0
WINDOW_BEFORE_S = 6.0
WINDOW_AFTER_S = 1.0
MISS_WEIGHT = 10.0
RANGE_OFFSET_M = 2.0
RANGE_FLOOR_M = 0.5
A_THRESHOLDS = {"I1_A2": 2.0, "I1_A3": 3.0, "I1_A4": 4.0}
RULES = ["I0", "I1_A2", "I1_A3", "I1_A4"]
GATE_INVALID_FRACTION = 0.5
GATE_TTC_S = 1.0
GATE_KAPPA = 0.6
KAPPA_TIERS = ("imminent", "advisory")


# ------------------------------------------------------------------ audible onsets and rules
def audible_onsets(tr: pd.DataFrame) -> list[dict]:
    """Lead level < 2 -> 2 transitions (max-level lead row per video_ms), clustered within CLUSTER_S of the first of the cluster."""
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1].copy()
    for c in ("video_ms", "ttc_s", "range_m", "v2m_m"):
        lead[c] = pd.to_numeric(lead[c], errors="coerce") if c in lead else np.nan
    lead["level"] = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int)
    lead = lead.dropna(subset=["video_ms"]).sort_values(["video_ms", "level"], ascending=[True, False], kind="stable")
    lead = lead.drop_duplicates("video_ms")
    out: list[dict] = []
    prev = None
    for ms, lv, ttc, rng, v2m in zip(lead["video_ms"], lead["level"], lead["ttc_s"], lead["range_m"], lead["v2m_m"]):
        if prev is not None and prev < 2 and lv >= 2:
            t = float(ms) / 1000.0
            if not out or t - out[-1]["t"] > CLUSTER_S:
                out.append({"t": t, "ttc": float(ttc), "range_m": float(rng), "v2m_m": float(v2m)})
        prev = lv
    return out


def a_req(range_m: float, v2m_m: float, ttc_s: float) -> float:
    """Required deceleration; nan when an input is not finite or ttc <= 0."""
    if not (math.isfinite(range_m) and math.isfinite(v2m_m) and math.isfinite(ttc_s)) or ttc_s <= 0:
        return float("nan")
    v_close = v2m_m / ttc_s
    return v_close * v_close / (2.0 * max(range_m - RANGE_OFFSET_M, RANGE_FLOOR_M))


def keep(rule: str, o: dict) -> bool:
    if rule == "I0":
        return True
    a = a_req(o["range_m"], o["v2m_m"], o["ttc"])
    return math.isfinite(a) and a >= A_THRESHOLDS[rule]


def load_runs(d: Path) -> dict[str, dict]:
    """{segment: {"audible": [...]}} of the run folders in d (same discovery as loso_eval.load_point)."""
    res: dict[str, dict] = {}
    for run in sorted(p for p in Path(d).iterdir() if (p / "tracks.csv").is_file()):
        m = le.SEG_RE.search(run.name)
        if not m:
            continue
        tr = pd.read_csv(run / "tracks.csv")
        res[m.group(0)] = {"audible": audible_onsets(tr)}
    return res


# ------------------------------------------------------------------ labels and tiers
def load_label_table(paths: list[Path]) -> pd.DataFrame:
    """loso_eval.load_labels plus the onset_id column (same row filter, same order)."""
    labels = le.load_labels(paths)
    ids: list[str] = []
    for p in paths:
        df = pd.read_csv(p, dtype={"segment": str})
        df = df[df["label"].fillna("").astype(str).str.strip() != ""]
        ids.extend(df["onset_id"].fillna("").astype(str).str.strip().tolist() if "onset_id" in df else [""] * len(df))
    labels["onset_id"] = ids
    labels["t_s"] = pd.to_numeric(labels["t_s"], errors="coerce")
    return labels


def load_tiers(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"segment": str, "onset_id": str})
    df["onset_id"] = df["onset_id"].fillna("").astype(str).str.strip()
    if "tier" in df:
        df["tier"] = df["tier"].fillna("").astype(str).str.strip().str.lower()
    else:
        df["tier"] = ""
    if "t_s" in df:
        df["t_s"] = pd.to_numeric(df["t_s"], errors="coerce")
    return df


def attach_tiers(labels: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """Tier of every valid-threat label: by onset_id, else same segment with |t_s diff| < 0.05; '' otherwise."""
    by_id = {o: t for o, t in zip(tiers["onset_id"], tiers["tier"]) if o}
    can_fallback = "segment" in tiers and "t_s" in tiers
    out = []
    for r in labels.itertuples():
        tier = ""
        if r.kind == "valid":
            tier = by_id.get(r.onset_id, "") if r.onset_id else ""
            if not tier and can_fallback:
                diff = (tiers["t_s"] - r.t_s).abs()
                g = tiers[(tiers["segment"] == r.segment) & (diff < 0.05)]
                if len(g):
                    tier = g.loc[diff[g.index].idxmin(), "tier"]
        out.append(tier)
    labels = labels.copy()
    labels["tier"] = out
    return labels


def match_label(t_aud: float, lt: np.ndarray) -> int:
    """Position of the label with the latest t_s in [t_aud - 6, t_aud + 1], or -1."""
    if len(lt) == 0:
        return -1
    idx = np.flatnonzero((lt >= t_aud - WINDOW_BEFORE_S) & (lt <= t_aud + WINDOW_AFTER_S))
    if len(idx) == 0:
        return -1
    return int(idx[int(np.argmax(lt[idx]))])


# ------------------------------------------------------------------ per-segment scoring
def score_segment(rule: str, onsets: list[dict], seg_labels: pd.DataFrame, dur_s: float) -> dict:
    lt = seg_labels["t_s"].to_numpy(float)
    kind = seg_labels["kind"].to_numpy(object)
    tier = seg_labels["tier"].to_numpy(object)
    kept = sorted((o for o in onsets if keep(rule, o)), key=lambda o: o["t"])
    first: dict[int, float] = {}
    invalid = unlabelled = neutral = 0
    for o in kept:
        j = match_label(o["t"], lt)
        if j < 0:
            unlabelled += 1
            invalid += 1
        elif kind[j] == "invalid":
            invalid += 1
        elif kind[j] == "valid":
            first.setdefault(j, o["ttc"])
        else:
            neutral += 1
    imm_total = int(np.sum((kind == "valid") & (tier == "imminent")))
    imm_caught = [j for j in first if tier[j] == "imminent"]
    return {"audible": len(kept), "invalid": invalid, "unlabelled": unlabelled, "neutral": neutral,
            "imminent_total": imm_total, "imminent_caught": len(imm_caught), "imminent_missed": imm_total - len(imm_caught),
            "advisory_total": int(np.sum((kind == "valid") & (tier == "advisory"))),
            "advisory_audible": sum(1 for j in first if tier[j] == "advisory"),
            "unsure_total": int(np.sum((kind == "valid") & (tier == "unsure"))),
            "ttc_first": [first[j] for j in imm_caught if math.isfinite(first[j])], "dur_s": float(dur_s)}


def total(parts: list[dict]) -> dict:
    """Sum per-segment results; rate and CI over the summed duration."""
    hours = sum(p["dur_s"] for p in parts) / 3600.0
    inv = sum(p["invalid"] for p in parts)
    lo, hi = le.poisson_ci(inv, hours)
    ttc = [x for p in parts for x in p["ttc_first"]]
    return {"audible_onsets": sum(p["audible"] for p in parts), "audible_invalid": inv,
            "audible_invalid_per_h": inv / hours if hours else None, "audible_invalid_ci95": [lo, hi],
            "audible_unlabelled": sum(p["unlabelled"] for p in parts),
            "imminent_total": sum(p["imminent_total"] for p in parts), "imminent_caught": sum(p["imminent_caught"] for p in parts),
            "imminent_missed": sum(p["imminent_missed"] for p in parts),
            "advisory_total": sum(p["advisory_total"] for p in parts), "advisory_audible": sum(p["advisory_audible"] for p in parts),
            "unsure_total": sum(p["unsure_total"] for p in parts),
            "median_ttc_first_s": float(np.median(ttc)) if ttc else None, "hours": hours}


# ------------------------------------------------------------------ LOSO
def pick_rule(res: dict[str, dict[str, dict]], train: list[str]) -> str:
    """score = audible invalid removed vs I0 - 10 x imminent missed; ties: fewer missed, more audible kept, rule order."""
    def key(i_r):
        i, r = i_r
        removed = sum(res["I0"][s]["invalid"] - res[r][s]["invalid"] for s in train)
        missed = sum(res[r][s]["imminent_missed"] for s in train)
        kept = sum(res[r][s]["audible"] for s in train)
        return (-(removed - MISS_WEIGHT * missed), missed, -kept, i)
    return min(enumerate(RULES), key=key)[1]


def loso(res: dict[str, dict[str, dict]], segs: list[str]) -> tuple[dict[str, str], dict[str, dict]]:
    chosen = {s: pick_rule(res, [t for t in segs if t != s]) for s in segs}
    return chosen, {s: res[chosen[s]][s] for s in segs}


def cohen_kappa(a: list, b: list) -> float:
    """Cohen's kappa of two label lists; identical lists give 1.0, empty gives nan."""
    if len(a) != len(b):
        raise ValueError("lists differ in length")
    n = len(a)
    if n == 0:
        return float("nan")
    if list(a) == list(b):
        return 1.0
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return 0.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def retest_kappa(tiers: pd.DataFrame, retest_path: Path | None) -> dict:
    """Kappa imminent vs advisory on the sample rows labelled both times (unsure excluded); pending without a retest file."""
    if retest_path is None or not Path(retest_path).is_file():
        return {"status": "pending", "kappa": None, "n": 0}
    again = load_tiers(Path(retest_path))
    first = {o: t for o, t in zip(tiers["onset_id"], tiers["tier"]) if o}
    a, b = [], []
    for o, t in zip(again["onset_id"], again["tier"]):
        if o in first and first[o] in KAPPA_TIERS and t in KAPPA_TIERS:
            a.append(first[o])
            b.append(t)
    if not a:
        return {"status": "pending", "kappa": None, "n": 0}
    return {"status": "done", "kappa": cohen_kappa(a, b), "n": len(a), "agreement": sum(x == y for x, y in zip(a, b)) / len(a)}


def gate(agg: dict, s0_invalid_per_h: float | None, kappa: dict) -> dict:
    """The four conditions of amendment_64.gate on the held-out aggregate."""
    c1 = agg["imminent_missed"] == 0
    rate = agg["audible_invalid_per_h"]
    c2 = bool(rate is not None and s0_invalid_per_h is not None and rate <= GATE_INVALID_FRACTION * s0_invalid_per_h)
    ttc = agg["median_ttc_first_s"]
    c3 = bool(ttc is not None and ttc >= GATE_TTC_S)
    if kappa["status"] == "pending":
        c4: object = "pending"
    else:
        c4 = bool(kappa["kappa"] is not None and kappa["kappa"] >= GATE_KAPPA)
    if not (c1 and c2 and c3) or c4 is False:
        overall: object = False
    else:
        overall = "pending" if c4 == "pending" else True
    return {"c1_no_imminent_without_audible": bool(c1), "c2_invalid_per_h_le_half_s0": c2, "c3_median_ttc_ge_1s": c3,
            "c4_kappa_ge_0.6": c4, "pass": overall}


# ------------------------------------------------------------------ main
def clean(o):
    """JSON-safe copy: numpy scalars to python, nan / inf to None."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def evaluate(s0: Path, label_paths: list[Path], tiers_path: Path, do_loso: bool, retest: Path | None) -> tuple[dict, list[dict]]:
    tiers = load_tiers(tiers_path)
    labels = attach_tiers(load_label_table(label_paths), tiers)
    runs = load_runs(s0)
    point = le.load_point(s0)
    segs = sorted(s for s in runs if s in point)
    hours = sum(point[s]["dur_s"] for s in segs) / 3600.0

    cls = le.classify({s: point[s] for s in segs}, labels)
    s0_inv = sum(c["invalid"] for c in cls.values())
    s0_lo, s0_hi = le.poisson_ci(s0_inv, hours)
    s0_rate = s0_inv / hours if hours else None
    s0_block = {"onsets": sum(c["n"] for c in cls.values()), "invalid": s0_inv, "invalid_per_h": s0_rate, "ci95": [s0_lo, s0_hi],
                "valid_threat_caught": sum(len(c["valid"]) for c in cls.values())}

    by_seg = {s: g.reset_index(drop=True) for s, g in labels.groupby("segment")}
    empty = pd.DataFrame({"t_s": pd.Series([], dtype=float), "kind": pd.Series([], dtype=object), "tier": pd.Series([], dtype=object)})
    res: dict[str, dict[str, dict]] = {r: {} for r in RULES}
    for r in RULES:
        for s in segs:
            res[r][s] = score_segment(r, runs[s]["audible"], by_seg.get(s, empty), point[s]["dur_s"])

    valid_rows = labels[labels["kind"] == "valid"]
    tier_counts = {t: int((valid_rows["tier"] == t).sum()) for t in ("imminent", "advisory", "unsure")}
    tier_counts["untiered"] = int((valid_rows["tier"] == "").sum())
    out: dict = {"segments": segs, "hours": hours, "s0_level1": s0_block, "tier_counts": tier_counts,
                 "rules": {r: total([res[r][s] for s in segs]) for r in RULES}}
    kappa = retest_kappa(tiers, retest)
    out["retest"] = kappa
    chosen: dict[str, str] = {}
    if do_loso:
        chosen, held = loso(res, segs)
        agg = total([held[s] for s in segs])
        out["loso"] = {"chosen": chosen, "held_out": agg, "gate": gate(agg, s0_rate, kappa)}
    rows = []
    for r in RULES:
        for s in segs:
            p = res[r][s]
            rows.append({"rule": r, "segment": s, **{k: v for k, v in p.items() if k != "ttc_first"},
                         "ttc_first_s": ";".join(f"{x:.3f}" for x in p["ttc_first"]),
                         "loso_chosen": int(chosen.get(s) == r) if do_loso else ""})
    return clean(out), rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--tiers", type=Path, required=True, help="labels.csv of tier_label_page.py with tier filled")
    ap.add_argument("--labels", type=Path, action="append", required=True, help="label csv (segment, t_s, label, threat_developed); repeatable")
    ap.add_argument("--s0", type=Path, required=True, help="S0 replay directory (run folders with tracks.csv)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--loso", action="store_true")
    ap.add_argument("--retest", type=Path, default=None, help="labels_retest.csv (tier filled) for the intra-rater kappa")
    a = ap.parse_args(argv)
    out, rows = evaluate(a.s0, a.labels, a.tiers, a.loso, a.retest)
    a.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1)
    (a.out / "tier_eval.json").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(a.out / "tier_rows.csv", index=False)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
