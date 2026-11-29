"""amendment 68 scoring: LOSO level>=1 gate of every arm vs B12 (loso_eval) + audible gate for RT / RE / RC (tier_eval functions).

Layout of --replay (a68_grid.py): <replay>/B12/m2, <replay>/<ARM>/<point>/<run folders>, H0 / H1s / H1m single point m2.
Views (symlink dirs) put B12 (resp. H0) at S0 for loso_eval: view_B12 = {S0: B12/m2, R13..R16, RE, RC, H1s, H1m},
view_H0 = {S0: H0/m2, H1s, H1m} (same lead mirror on both sides). Audible (amendment 64 matching, tier labels):
held-out = per fold the point loso_eval chose on the level>=1 score; RT = tier_eval LOSO over I0 / I1_A2..A4 on B12.

  python scripts/phone/a68_score.py --replay /mnt/e/week_runs/a68/replay --out /mnt/e/week_runs/a68/score
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import loso_eval as le
import tier_eval as te

LABELS = [Path("/mnt/e/week_runs/label_t11/label_F.csv"), Path("/mnt/e/week_runs/label_a59/labels.csv")]
TIERS = Path("/mnt/e/week_runs/label_tier/labels.csv")
ARMS_B12 = ["R13", "R14", "R15", "R16", "RE", "RC", "H1s", "H1m"]
ARMS_H0 = ["H1s", "H1m"]
AUDIBLE_ARMS = ("RE", "RC")
AUD_FACTOR = 1.10


def make_view(replay: Path, view: Path, base: str, arms: list[str]) -> Path:
    """Symlink view: <view>/S0 -> <replay>/<base>/m2, <view>/<arm> -> <replay>/<arm> (existing arms only)."""
    view.mkdir(parents=True, exist_ok=True)
    pairs = [("S0", replay / base / "m2")] + [(a, replay / a) for a in arms if (replay / a).is_dir()]
    for name, target in pairs:
        link = view / name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(target, link)
    return view


def audible_by_seg(d: Path, labels: pd.DataFrame, rule: str = "I0") -> dict[str, dict]:
    """{segment: tier_eval.score_segment(rule, ...)} of one replay dir."""
    runs, point = te.load_runs(d), le.load_point(d)
    by_seg = {s: g.reset_index(drop=True) for s, g in labels.groupby("segment")}
    empty = pd.DataFrame({"t_s": pd.Series([], dtype=float), "kind": pd.Series([], dtype=object), "tier": pd.Series([], dtype=object)})
    return {s: te.score_segment(rule, runs[s]["audible"], by_seg.get(s, empty), point[s]["dur_s"]) for s in runs if s in point}


def audible_gate(arm_total: dict, base_total: dict) -> dict:
    ok_rate = arm_total["audible_invalid_per_h"] <= AUD_FACTOR * base_total["audible_invalid_per_h"] + 1e-9
    ok_imm = arm_total["imminent_caught"] >= base_total["imminent_caught"]
    return {"audible_invalid_per_h_le_1.10x": bool(ok_rate), "imminent_caught_ge_base": bool(ok_imm), "pass": bool(ok_rate and ok_imm)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    labels_lvl = le.load_labels(LABELS)
    res: dict = {}
    unl_all = []
    for vname, base, arms in (("B12", "B12", ARMS_B12), ("H0", "H0", ARMS_H0)):
        if not (a.replay / base / "m2").is_dir():
            continue
        out, unl = le.evaluate(make_view(a.replay, a.out / f"view_{vname}", base, arms), labels_lvl)
        res[f"level1_vs_{vname}"] = out
        unl["base"] = vname
        unl_all.append(unl)
        (a.out / f"loso_vs_{vname}.md").write_text(le.table(out), encoding="utf-8")
    # audible
    lab_t = te.attach_tiers(te.load_label_table(LABELS), te.load_tiers(TIERS))
    b12 = audible_by_seg(a.replay / "B12" / "m2", lab_t)
    segs = sorted(b12)
    base_total = te.total([b12[s] for s in segs])
    aud = {"B12": base_total}
    rt_res = {r: audible_by_seg(a.replay / "B12" / "m2", lab_t, r) for r in te.RULES}
    rt_chosen, rt_held = te.loso(rt_res, segs)
    aud["RT"] = {"chosen": rt_chosen, "held_out": te.total([rt_held[s] for s in segs])}
    aud["RT"]["gate"] = audible_gate(aud["RT"]["held_out"], base_total)
    for arm in AUDIBLE_ARMS:
        f = res.get("level1_vs_B12", {}).get("fixes", {}).get(arm)
        if not f:
            continue
        per_pt = {pt: audible_by_seg(a.replay / arm / pt, lab_t) for pt in f["points"]}
        held = [per_pt[f["chosen"][s]][s] for s in segs if s in per_pt[f["chosen"][s]]]
        tot = te.total(held)
        aud[arm] = {"chosen": f["chosen"], "held_out": tot, "per_point": {pt: te.total(list(v.values())) for pt, v in per_pt.items()},
                    "gate": audible_gate(tot, base_total)}
    res["audible"] = aud
    # final verdict per arm
    verdict = {}
    for arm in ARMS_B12:
        f = res.get("level1_vs_B12", {}).get("fixes", {}).get(arm)
        if f is None:
            continue
        ok = f["gate"]["pass"]
        if arm in AUDIBLE_ARMS and arm in aud:
            ok = ok and aud[arm]["gate"]["pass"]
        verdict[arm] = {"level1_gate": f["gate"], "audible_gate": aud.get(arm, {}).get("gate"), "pass": bool(ok)}
    verdict["RT"] = {"audible_gate": aud["RT"]["gate"], "pass": aud["RT"]["gate"]["pass"]}
    res["verdict"] = verdict
    (a.out / "a68_score.json").write_text(json.dumps(te.clean(res), indent=1), encoding="utf-8")
    if unl_all:
        pd.concat(unl_all).to_csv(a.out / "unlabelled.csv", index=False)
    print(json.dumps(te.clean({"verdict": verdict, "unlabelled": int(sum(len(u) for u in unl_all))}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
