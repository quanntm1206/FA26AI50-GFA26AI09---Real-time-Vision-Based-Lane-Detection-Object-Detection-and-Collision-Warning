"""amendment 68 report charts (drawn from the result files; the data behind every chart is written as CSV next to the PNG).

  python scripts/phone/a68_charts.py --out docs/reports/app/s12_v68_assets
Inputs (fixed paths of the runs, see app_fps_protocol_v1 amendments 59-68):
  E:/week_runs/a68/score/a68_score.json, a68_optimistic.json      A73 LOSO of every arm on B12 (pessimistic / optimistic)
  E:/week_runs/a64/stage2/tier_eval.json                          S0 audible (amendment 64)
  E:/week_runs/a65/pc/scores_p2/imm_rows.csv                      CARLA 65 (horizon = cy 360)
  E:/week_runs/a66/pc66b/scores_p2/imm_rows.csv                   CARLA 66b (= B12 in CARLA)
  E:/week_runs/a67/score_C1/imm_rows.csv                          CARLA CAMP C1 on 66b
  E:/carla_imm_gt/<capture>/frames.jsonl                          GT for the oracle (TTC thresholds 2.7 / 1.5 s from the threat start)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla"))
import imm_gt  # noqa: E402

A68 = Path("E:/week_runs/a68/score")
GT = Path("E:/carla_imm_gt")
CARLA_RUNS = {"65 (cy 360)": "E:/week_runs/a65/pc/scores_p2/imm_rows.csv", "66b = B12": "E:/week_runs/a66/pc66b/scores_p2/imm_rows.csv",
              "CAMP C1": "E:/week_runs/a67/score_C1/imm_rows.csv"}
ARM_NAMES = {"R13": "S13 range persist.", "R14": "S14 standstill", "R15": "S15 young track", "R16": "S16 miss distance",
             "RE": "ETTC", "RC": "CAMP", "H1s": "corridor calib (seg)", "H1m": "corridor calib (mount)"}


def arm_table() -> pd.DataFrame:
    pes = json.load(open(A68 / "a68_score.json"))["level1_vs_B12"]["fixes"]
    opt = json.load(open(A68 / "a68_optimistic.json"))["B12"]["fixes"]
    rows = []
    for arm, name in ARM_NAMES.items():
        if arm in pes:
            rows.append({"arm": arm, "name": name, "removed_pess": pes[arm]["invalid_removed"], "lost": pes[arm]["valid_lost"],
                         "removed_opt": opt[arm]["invalid_removed"], "lost_opt": opt[arm]["valid_lost"],
                         "score_pess": pes[arm]["score"], "score_opt": opt[arm]["score"], "invalid_per_h_pess": pes[arm]["invalid_per_h"]})
    return pd.DataFrame(rows)


def chart_arms(out: Path) -> None:
    t = arm_table()
    t.to_csv(out / "a68_arms.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in t.itertuples():
        ax.plot([r.removed_pess, r.removed_opt], [r.lost, r.lost_opt], color="0.7", lw=1, zorder=1)
        ax.scatter(r.removed_opt, r.lost_opt, s=50, color="tab:blue", zorder=2)
        ax.scatter(r.removed_pess, r.lost, s=50, facecolor="none", edgecolor="tab:blue", zorder=2)
        ax.annotate(r.name, (r.removed_opt, r.lost_opt), textcoords="offset points", xytext=(5, 4), fontsize=8)
    xs = range(-100, 101)
    ax.plot(list(xs), [x / 10 for x in xs], "--", color="tab:red", lw=1, label="score = 0 (removed = 10 x lost)")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("invalid warnings removed vs B12 (A73, 2.98 h)")
    ax.set_ylabel("valid threats lost vs B12 (of 87)")
    ax.set_title("Fixes on top of S12 (LOSO held-out): filled = optimistic, open = pessimistic")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(-1, 36)
    fig.tight_layout()
    fig.savefig(out / "a68_arms_tradeoff.png", dpi=150)
    plt.close(fig)


def chart_s0_vs_b12(out: Path) -> None:
    s0 = json.load(open("E:/week_runs/a64/stage2/tier_eval.json"))
    b12 = json.load(open(A68 / "a68_score.json"))
    d = pd.DataFrame([
        {"metric": "level>=1 invalid / h", "S0": s0["s0_level1"]["invalid_per_h"], "S12 (B12)": b12["level1_vs_B12"]["S0"]["invalid_per_h"]},
        {"metric": "audible invalid / h", "S0": s0["rules"]["I0"]["audible_invalid_per_h"], "S12 (B12)": b12["audible"]["B12"]["audible_invalid_per_h"]},
    ])
    d.to_csv(out / "a68_s0_vs_s12.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(d))
    ax.bar([i - 0.2 for i in x], d["S0"], width=0.4, label="S0", color="0.6")
    ax.bar([i + 0.2 for i in x], d["S12 (B12)"], width=0.4, label="S12 (default)", color="tab:green")
    for i, r in d.iterrows():
        ax.text(i - 0.2, r["S0"], f"{r['S0']:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, r["S12 (B12)"], f"{r['S12 (B12)']:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x), d["metric"])
    ax.set_ylabel("per hour (A73 test, 11 segments)")
    ax.set_title("False warnings: S0 vs S12 (0 of 87 valid threats lost)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "a68_s0_vs_s12.png", dpi=150)
    plt.close(fig)


def oracle_leads(rows: pd.DataFrame) -> pd.DataFrame:
    frames: dict[str, list] = {}
    for cap in GT.iterdir():
        for line in open(cap / "frames.jsonl", encoding="utf-8"):
            r = json.loads(line)
            frames.setdefault(f"{cap.name}__{r['episode']}", []).append(r)
    out = []
    for r in rows.itertuples():
        fr = sorted(frames.get(r.episode, []), key=lambda x: x["t_s"])
        res = {}
        for name, th in (("oracle_l1", 2.7), ("oracle_aud", 1.5)):
            t0 = next((x["t_s"] for x in fr if x["t_s"] >= r.t_vis - 1e-9 and (imm_gt.gt_ttc(x) or 99) <= th), None)
            res[name] = None if t0 is None else r.t_c - t0
        out.append({"episode": r.episode, "family": r.family, **res})
    return pd.DataFrame(out)


def chart_carla(out: Path) -> None:
    base = pd.read_csv(CARLA_RUNS["66b = B12"])
    w = base[(base.warnable == True) & (base.family.isin(["LBRAKE", "REVEAL"]))]   # noqa: E712
    orc = oracle_leads(w)
    recs = []
    for fam in ("LBRAKE", "REVEAL"):
        o = orc[orc.family == fam]
        recs.append({"family": fam, "system": "oracle (GT TTC)", "lead_l1": o.oracle_l1.median(), "lead_aud": o.oracle_aud.median()})
        for name, p in CARLA_RUNS.items():
            d = pd.read_csv(p)
            d = d[(d.warnable == True) & (d.family == fam)]   # noqa: E712
            recs.append({"family": fam, "system": name, "lead_l1": d.lead_l1.median(), "lead_aud": d.lead_aud.median()})
    t = pd.DataFrame(recs)
    t.to_csv(out / "a68_carla_lead.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fam in zip(axes, ("LBRAKE", "REVEAL")):
        g = t[t.family == fam].reset_index(drop=True)
        x = range(len(g))
        ax.bar([i - 0.2 for i in x], g.lead_l1, width=0.4, label="level 1 (visual)", color="tab:orange")
        ax.bar([i + 0.2 for i in x], g.lead_aud, width=0.4, label="audible", color="tab:red")
        ax.axhline(1.2, ls="--", color="k", lw=0.8)
        ax.axhline(2.0, ls=":", color="k", lw=0.8)
        ax.set_xticks(list(x), g.system, rotation=20, fontsize=8)
        ax.set_title(f"CARLA {fam}: median warning lead before impact")
    axes[0].set_ylabel("seconds before impact (warnable episodes)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "a68_carla_lead.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    chart_arms(a.out)
    chart_s0_vs_b12(a.out)
    chart_carla(a.out)
    print("charts ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
