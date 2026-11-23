"""Trade-off curves of the CARLA oncoming pipelines (amendment 53 step 6).

Reads every <config>__<point>.json written by score_onc.py, prints a table, plots false/h against threat miss rate (one line per
config; camera = base + S9 sweep, camera_radar = no-gate + gate sweep, oracle = one point), prints the best operating point of each
config at miss <= 1 / 2 / 5 %, and checks the amendment 53 gate: camera_radar false/h <= 0.5 x camera false/h at miss <= 1 %.
Numbers come from the --subset block of each json (default gate_subset = ONC_PASS, ONC_NARROW, VN_MIX).

Usage: python tradeoff_onc.py --scores <dir> [--png docs/reports/app/carla_tradeoff_v53.png] [--subset gate_subset|overall]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

MISS_LEVELS = (0.01, 0.02, 0.05)
CONFIG_ORDER = ("camera", "camera_radar", "oracle")


def load_points(scores: Path, subset: str) -> list[dict]:
    pts = []
    for p in sorted(scores.glob("*__*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d if subset == "overall" else d.get(subset)
        if not s or s.get("miss_rate") is None or s.get("false_per_h") is None:
            continue
        pts.append({"config": d["config"], "point": d["point"], "miss": float(s["miss_rate"]), "fph": float(s["false_per_h"]),
                    "events": int(s["events"]), "missed": int(s["missed"]), "false": int(s["false"]),
                    "hours": float(s["exposure_h"]), "lead": s.get("lead_time_median_s")})
    return pts


def best_at(points: list[dict], config: str, max_miss: float) -> dict | None:
    ok = [p for p in points if p["config"] == config and p["miss"] <= max_miss + 1e-12]
    return min(ok, key=lambda p: (p["fph"], p["miss"])) if ok else None


def gate_check(points: list[dict], max_miss: float = 0.01) -> dict:
    cam, rad = best_at(points, "camera", max_miss), best_at(points, "camera_radar", max_miss)
    out = {"camera": cam, "camera_radar": rad, "pass": None}
    if cam is not None and rad is not None:
        out["pass"] = bool(rad["fph"] <= 0.5 * cam["fph"])
    return out


def _fmt(p):
    return "none" if p is None else f"{p['point']} (miss {100 * p['miss']:.2f}%, {p['fph']:.2f} false/h)"


def plot(points: list[dict], png: Path, subset: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    style = {"camera": ("tab:blue", "o"), "camera_radar": ("tab:red", "s"), "oracle": ("tab:green", "*")}
    for cfg in CONFIG_ORDER:
        pp = sorted((p for p in points if p["config"] == cfg), key=lambda p: (p["miss"], p["fph"]))
        if not pp:
            continue
        c, m = style[cfg]
        ax.plot([100 * p["miss"] for p in pp], [p["fph"] for p in pp], marker=m, color=c, label=cfg,
                linestyle="-" if len(pp) > 1 else "none", markersize=10 if cfg == "oracle" else 6)
    for lv in MISS_LEVELS:
        ax.axvline(100 * lv, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("threat miss rate (%)")
    ax.set_ylabel("false warnings per hour")
    ax.set_title(f"CARLA oncoming trade-off ({subset})")
    ax.grid(alpha=0.3)
    ax.legend()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--scores", type=Path, required=True, help="folder with the score_onc json files")
    ap.add_argument("--png", type=Path, default=Path("docs/reports/app/carla_tradeoff_v53.png"))
    ap.add_argument("--subset", choices=("gate_subset", "overall"), default="gate_subset")
    a = ap.parse_args(argv)
    pts = load_points(a.scores, a.subset)
    if not pts:
        print("no scored points found", file=sys.stderr)
        return 2
    print(f"subset: {a.subset}")
    print(f"{'config':<13}{'point':<24}{'events':>7}{'missed':>7}{'miss%':>8}{'false':>6}{'hours':>8}{'false/h':>9}{'lead_s':>8}")
    for p in sorted(pts, key=lambda p: (CONFIG_ORDER.index(p["config"]) if p["config"] in CONFIG_ORDER else 9, p["miss"], p["fph"])):
        lead = "-" if p["lead"] is None else f"{p['lead']:.2f}"
        print(f"{p['config']:<13}{p['point']:<24}{p['events']:>7}{p['missed']:>7}{100 * p['miss']:>8.2f}{p['false']:>6}"
              f"{p['hours']:>8.3f}{p['fph']:>9.2f}{lead:>8}")
    print("\nbest operating point (lowest false/h) at miss <=")
    for lv in MISS_LEVELS:
        for cfg in CONFIG_ORDER:
            print(f"  {100 * lv:g}%  {cfg:<13}{_fmt(best_at(pts, cfg, lv))}")
    g = gate_check(pts)
    verdict = {True: "PASS", False: "FAIL", None: "NOT EVALUABLE (a config has no point with miss <= 1%)"}[g["pass"]]
    print(f"\namendment 53 gate (camera_radar false/h <= 0.5 x camera false/h at miss <= 1%, {a.subset}): {verdict}")
    print(f"  camera       {_fmt(g['camera'])}\n  camera_radar {_fmt(g['camera_radar'])}")
    plot(pts, a.png, a.subset)
    print(f"plot: {a.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
