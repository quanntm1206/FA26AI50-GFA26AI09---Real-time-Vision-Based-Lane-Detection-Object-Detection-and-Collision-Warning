"""Result charts of Chapter 4 drawn with plain matplotlib (no drawing skill): fig_a75_scatter, fig_a76_2x2, fig_c2k, fig_carla, fig_ncap, fig_rootcause,
fig_tradeoff, fig_ladder. Data: repo JSON/CSV files named in each function; hand-entered values are written to charts/data_<id>.csv with their source.

  python docs/reports/final/capstone_drafts/charts/make_result_charts.py [id ...]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parents[4]
C = style.COLOR
SC = json.loads((ROOT / "docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json").read_text(encoding="utf-8"))["systems"]
AB = json.loads((ROOT / "docs/reports/final_RP_data/a76_scores/score_a76b.json").read_text(encoding="utf-8"))
OURS_COL, ACCENT = C["OURS"], "#c0392b"


def write_csv(name: str, header: list[str], rows: list[list]) -> None:
    with open(HERE / f"data_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def a75_scatter() -> None:
    fig, ax = style.figure(8.5)
    tierB = ["OURS_PC", "OP", "FP", "LYNE", "VCA", "SDI"]
    tierA = ["LYNE_A", "VCA_A", "OADAS_A"]
    for k in tierB + tierA + ["OURS"]:
        a = SC[k]["a73"]
        x, y = a["l1_false_per_h_est"], a["valid_threats_caught"]
        lo, hi = a["l1_false_per_h_pess"]["poisson95"]
        marker = "^" if k in tierA else ("D" if k == "OURS" else "o")
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=marker, ms=9 if k == "OURS" else 6.5, color=C[k], ecolor=C[k], elinewidth=0.9, capsize=2, zorder=3,
                    mec="white" if k != "OURS" else "black", mew=0.6)
        dx, dy = (4, 5)
        if k in ("LYNE", "SDI", "LYNE_A"):
            dy = -11 if k in ("LYNE", "LYNE_A") else 5
        ax.annotate(k.replace("_", " "), (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7, color=C["TEXT"])
    ax.set_xlabel("False level-1 warnings per hour (estimate; bars: exact Poisson 95 % interval)")
    ax.set_ylabel("Valid threats caught (of the 11 test segments)")
    ax.set_xlim(-1, 50)
    ax.set_ylim(0, 108)
    ax.plot([], [], "o", color=C["SDI"], label="tier B (our rule)")
    ax.plot([], [], "^", color=C["LYNE_A"], label="tier A (own rule)")
    ax.plot([], [], "D", color=OURS_COL, label="OURS (shipped)")
    ax.legend(loc="lower right", frameon=False)
    ax.text(0.99, 0.02, "up and left is better", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#666666") if False else None
    style.save(fig, "fig_a75_scatter")


def a76_2x2() -> None:
    S = AB["systems"]
    cells = {("phone", "geo"): ("OURS", S["OURS"]), ("phone", "cor"): ("V1", S["V1_OURS_corridor"]),
             ("pc", "cor"): ("OURS_PC", S["OURS_PC"]), ("pc", "geo"): ("V2", S["V2_OURS_PC_geo_hold_lanes"])}
    P = AB["paired"]
    fig, ax = style.figure(7.5)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.grid(False)
    cw, ch, x0, y0 = 3.5, 2.4, 1.9, 0.5
    cols = {"geo": 0, "cor": 1}
    rows = {"phone": 1, "pc": 0}
    colx = {"geo": x0, "cor": x0 + cw + 1.7}
    for (r, c), (name, s) in cells.items():
        x, y = colx[c], y0 + rows[r] * (ch + 0.7)
        col = OURS_COL if name == "OURS" else ("#2a9d8f" if name == "V1" else ("#e76f51" if name == "V2" else C["OURS_PC"]))
        ax.add_patch(Rectangle((x, y), cw, ch, fc="white", ec=col, lw=1.8 if name in ("OURS",) else 1.2, zorder=2))
        ax.text(x + cw / 2, y + ch - 0.42, name.replace("_", " "), ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)
        ax.text(x + cw / 2, y + ch / 2 - 0.05, f"{s['l1_false_per_h_est']:.1f} false / h", ha="center", va="center", fontsize=9)
        ax.text(x + cw / 2, y + 0.55, f"{s['valid_threats_caught']} valid threats caught", ha="center", va="center", fontsize=7.5, color="#444444")
    for c, lab in (("geo", "lead = geo_hold\n(ego-lane polygon)"), ("cor", "lead = 1.75 m corridor\n(no lane model)")):
        ax.text(colx[c] + cw / 2, y0 + 2 * (ch + 0.7) - 0.45, lab, ha="center", va="bottom", fontsize=7.5)
    for r, lab in (("phone", "phone runs\n(phone detector,\nphone tracker)"), ("pc", "PC runs\n(D-d best.pt 960 px,\nByteTrack)")):
        ax.text(x0 - 0.25, y0 + rows[r] * (ch + 0.7) + ch / 2, lab, ha="right", va="center", fontsize=7.5)

    def arrow(p0, p1, text, tag):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, color=ACCENT, lw=1.4, zorder=4))
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=7, color=ACCENT,
                bbox=dict(fc="white", ec="none", pad=0.6))
    yt = y0 + (ch + 0.7) + ch / 2
    yb = y0 + ch / 2
    pv = P["OURS_minus_V1_OURS_corridor"]["l1_invalid"]
    pp = P["OURS_PC_minus_V2_OURS_PC_geo_hold_lanes"]["l1_invalid"]
    arrow((colx["geo"] + cw, yt), (colx["cor"], yt), f"OURS - V1 = {pv['point']:+.1f}\n[{pv['ci95'][0]:.1f}, {pv['ci95'][1]:.1f}]", "v1")
    arrow((colx["cor"], yb), (colx["geo"] + cw, yb), f"OURS_PC - V2 = {pp['point']:+.1f}\n[{pp['ci95'][0]:.1f}, {pp['ci95'][1]:.1f}]", "v2")
    ax.text(5, 0.05, "Arrows: lead rule changed, perception path kept; difference in false level-1 warnings per hour (paired bootstrap, 95 % interval)",
            ha="center", va="bottom", fontsize=6.5, color="#555555")
    style.save(fig, "fig_a76_2x2")


def c2k() -> None:
    d = pd.read_csv(HERE / "data_c2k.csv")
    fig, axes = style.figure(7.5, ncols=2)
    for ax, lvl in zip(axes, (1, 2)):
        s = d[d.level == lvl].sort_values("false_per_h", ascending=True)
        names = list(s.system)
        y = np.arange(len(s))
        clip = 30 if lvl == 1 else 12
        for yi, (_, r) in zip(y, s.iterrows()):
            col = C[r.system]
            v, lo, hi = r.false_per_h, r.ci_low, r.ci_high
            ax.barh(yi, min(v, clip), color=col, height=0.62, hatch="//" if r.tier == "A" else None, edgecolor="white", linewidth=0.4)
            ax.plot([min(lo, clip), min(hi, clip)], [yi, yi], color="#222222", lw=0.9)
            if v > clip:
                ax.annotate(f"{v:.1f} (off scale)", (clip, yi), xytext=(-2, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color="white")
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace("_", " ") for n in names])
        ax.set_xlim(0, clip)
        ax.set_xlabel(f"False level-{lvl} onsets per hour")
        ax.set_title(f"Level {lvl}" + (" (visual)" if lvl == 1 else " (audible)"), loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].text(0.99, 0.02, "hatched = tier A (own rule)", transform=axes[0].transAxes, ha="right", fontsize=6.5, color="#555555")
    style.save(fig, "fig_c2k")


def carla() -> None:
    d = pd.read_csv(HERE / "data_carla.csv")
    fig, (a, b) = style.figure(7.5, ncols=2)
    keep = [(0, "v1 Town04\nscoring v2"), (1, "v1 Town04\nrescored"), (3, "v2.1 cv21d\n(frozen rule)"), (7, "v2.1 highway\npass-2")]
    y = np.arange(len(keep))[::-1]
    for yi, (i, lab) in zip(y, keep):
        r = d.iloc[i]
        a.barh(yi, r.rate, color=C["OURS"] if "v2.1" in lab else C["NAIVE"], height=0.6)
        a.plot([r.cp_lower, r.rate], [yi, yi], color="#222222", lw=1.2)
        a.text(0.02, yi + 0.33, f"{int(r.avoided)}/{int(r.n)} avoided", va="center", fontsize=6.8, color="#222222", ha="left")
    a.set_yticks(y)
    a.set_yticklabels([k[1] for k in keep])
    a.set_xlim(0, 1.05)
    a.set_xlabel("Rear-end crashes avoided (line: lower 95 % bound)")
    a.grid(axis="y", visible=False)
    fa = [(0, "v1 Town04", False), (3, "v2.1 frozen\nrule E4", False), (4, "v2.1 + R30\n(post-hoc)", True), (5, "R30 tune\nhalf", True), (6, "R30 hold-out\nhalf", True)]
    y2 = np.arange(len(fa))[::-1]
    for yi, (i, lab, post) in zip(y2, fa):
        r = d.iloc[i]
        b.barh(yi, r.fa_per_10min, color=C["V2"] if post else C["OURS"], height=0.6, hatch="//" if post else None, edgecolor="white", linewidth=0.4)
        b.plot([r.ci_low, r.ci_high], [yi, yi], color="#222222", lw=1.0)
    b.axvline(1.0, color=ACCENT, ls="--", lw=1.1)
    b.text(1.02, len(fa) - 0.45, "gate 1.0", color=ACCENT, fontsize=7, va="center")
    b.set_yticks(y2)
    b.set_yticklabels([f[1] for f in fa])
    b.set_xlabel("False warnings per 10 min (line: 95 % interval)")
    b.grid(axis="y", visible=False)
    b.text(0.99, 0.97, "hatched: chosen on the same episodes (post-hoc)", transform=b.transAxes, ha="right", va="top", fontsize=6.3, color="#555555", wrap=True)
    style.save(fig, "fig_carla")


def ncap() -> None:
    sc = ["LVS", "LVM", "LVD"]
    app = [1.07, 1.01, 0.88]
    line = [2.1, 2.0, 2.4]
    lead = {"oracle (R2)": (1.4, 1.0), "oracle + perception (R1)": (0.8, 0.0), "app (R0)": (0.0, 0.0)}
    write_csv("ncap", ["panel", "label", "value_s", "source"],
              [["a", f"{s}_app_audible_GT_TTC_median", v, "docs/reports/app/app_fps_protocol_v1.json#amendment_71.result.audible"] for s, v in zip(sc, app)]
              + [["a", f"{s}_NHTSA_line", v, "docs/reports/app/app_fps_protocol_v1.json#amendment_71.result.audible"] for s, v in zip(sc, line)]
              + [["b", f"{k}_{lvl}", v[i], "docs/reports/app/app_fps_protocol_v1.json#amendment_72.result.pooled_median_lead_s"] for k, v in lead.items() for i, lvl in enumerate(("level1", "audible"))])
    fig, (a, b) = style.figure(7.2, ncols=2, gridspec_kw={"width_ratios": [1, 1.1]})
    x = np.arange(3)
    a.bar(x - 0.18, app, 0.36, color=C["OURS"], label="app, audible onset (GT TTC, median)")
    a.bar(x + 0.18, line, 0.36, color="#cfd4da", edgecolor="#555555", label="NHTSA line")
    for xi, (v, ln) in enumerate(zip(app, line)):
        a.text(xi - 0.18, v + 0.04, f"{v:.2f}", ha="center", fontsize=7)
        a.text(xi + 0.18, ln + 0.04, f"{ln:.1f}", ha="center", fontsize=7)
    a.set_xticks(x)
    a.set_xticklabels(sc)
    a.set_ylabel("Time to collision at the audible onset (s)")
    a.set_ylim(0, 3.0)
    a.set_title("(a) 0 of 7 trials pass in each scenario", loc="left")
    a.legend(loc="upper left", frameon=False, fontsize=6.5)
    a.grid(axis="x", visible=False)
    names = list(lead)
    xx = np.arange(len(names))
    b.bar(xx - 0.18, [lead[n][0] for n in names], 0.36, color=C["OURS_PC"], label="level 1")
    b.bar(xx + 0.18, [lead[n][1] for n in names], 0.36, color=C["V2"], label="audible")
    for xi, n in enumerate(names):
        for off, v in ((-0.18, lead[n][0]), (0.18, lead[n][1])):
            b.text(xi + off, v + 0.03, f"{v:.1f}", ha="center", fontsize=7)
    b.set_xticks(xx)
    b.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=6.8)
    b.set_ylabel("Median lead time before impact (s)")
    b.set_ylim(0, 1.8)
    b.set_title("(b) Warning time lost: rule 1.4 s, perception 0.6 s", loc="left", fontsize=8.5)
    b.legend(frameon=False, loc="upper right", fontsize=6.5)
    b.grid(axis="x", visible=False)
    style.save(fig, "fig_ncap")


def rootcause() -> None:
    rows = [["a", "oncoming vehicle or beyond a median strip", 66, "docs/reports/final/capstone_drafts/ch4b_warning.md section 4.3.2 (owner grouping of 62 invalid onsets)"],
            ["a", "vehicle in a side lane or on the road edge", 27, "same"],
            ["a", "cut-in or the ego changing lane", 6, "same"],
            ["b", "belongs to another lane but inside the ego-lane polygon of the student lane model", 94, "docs/reports/app/app_fps_protocol_v1.json#amendment_45.reading"],
            ["b", "a painted line separates the lead from the ego path (46 of 62)", 74, "docs/reports/app/app_fps_protocol_v1.json#amendment_56.step0_result.invalid_62"]]
    write_csv("rootcause", ["panel", "label", "percent_of_62_invalid_onsets", "source"], rows)
    fig, (a, b) = style.figure(6.6, nrows=2, gridspec_kw={"height_ratios": [1, 1.25]})
    left = 0
    cols = [OURS_COL, C["OURS_PC"], C["NAIVE"]]
    names = ["oncoming or beyond a median", "side lane or road edge", "cut-in / lane change"]
    for v, col, n in zip((66, 27, 6), cols, names):
        a.barh(0, v, left=left, color=col, height=0.55, edgecolor="white", label=n)
        if v > 10:
            a.text(left + v / 2, 0, f"{v} %", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        else:
            a.text(left + v / 2, 0.36, f"{v} %", ha="center", va="bottom", color="#222222", fontsize=7.5)
        left += v
    a.set_xlim(0, 100)
    a.set_ylim(-0.4, 1.25)
    a.set_yticks([])
    a.set_title("(a) The 62 invalid onsets, by origin", loc="left")
    a.grid(False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5, handlelength=1.2)
    a.set_xlabel("Share of invalid onsets (%; sums to 99 % by rounding)")
    labs = ["painted line between\nlead and ego path", "other lane, but inside\nthe ego-lane polygon"]
    vals = [74, 94]
    b.barh([0, 1], vals, color=[C["V2"], ACCENT], height=0.5)
    for yi, v in zip((0, 1), vals):
        b.text(v - 1.5, yi, f"{v} %" + (" (46 of 62)" if v == 74 else ""), ha="right", va="center", color="white", fontsize=7.5, fontweight="bold")
    b.set_yticks([0, 1])
    b.set_yticklabels(labs, fontsize=7.3)
    b.set_xlim(0, 100)
    b.set_xlabel("Share of invalid onsets (%)")
    b.set_title("(b) What the image already shows", loc="left")
    b.grid(axis="y", visible=False)
    style.save(fig, "fig_rootcause")


def tradeoff() -> None:
    test = [("S12 map gate", 6, 0, "PASS"), ("S14 standstill", 8, 5, "FAIL"), ("S13 range persistence", 43, 23, "FAIL"), ("S13 + S14 + S12", 47, 28, "FAIL"),
            ("calibrated corridor H1", -2, 5, "FAIL")]
    dev = [("lead beyond 30 m ignored", 32, 1, "rule"), ("lateral offset > 1.5 m", 55, 21, "rule"), ("autonomous search, best", 19, 1, "rule"),
           ("teacher CLRNet corridor", 24, 17, "rule"), ("ByteTrack association bt", 6, 5, "rule"), ("ByteTrack association bt_k", 8, 10, "rule")]
    write_csv("tradeoff", ["panel", "candidate", "invalid_removed", "valid_lost", "source"],
              [["test", n, r, l, "docs/reports/app/app_fps_protocol_v1.json#amendment_59.result_loso_final (removed = score + 10 x lost; H1 pessimistic, amendment 68)"] for n, r, l, _ in test]
              + [["dev", n, r, l, "docs/reports/app/app_fps_protocol_v1.json#amendment_45.candidate_rules_vs_labels / amendments 46, 48, 50 (CLRNet corridor counts derived from 39 % of 62 excluded and 53 % of 36 kept)"] for n, r, l, _ in dev])
    fig, (a, b) = style.figure(8.2, ncols=2)
    for ax, data, xmax, ymax, title in ((a, test, 52, 31, "(a) 11 test segments (87 valid threats)"), (b, dev, 62, 23, "(b) development segments (62 invalid, 36 valid)")):
        xs = np.linspace(0, xmax, 10)
        ax.plot(xs, xs / 10, color="#555555", ls="--", lw=1)
        ax.fill_between(xs, xs / 10, ymax, color="#f6dcd9", alpha=0.7, zorder=0)
        ax.text(xmax * 0.97, xmax * 0.97 / 10 - 0.5, "score = 0", ha="right", va="top", fontsize=6.8, color="#555555")
        for n, r, l, v in data:
            good = v == "PASS"
            ax.scatter(r, l, s=60 if good else 36, color=C["PASS"] if good else ACCENT, zorder=3, edgecolor="white", linewidth=0.6, marker="D" if good else "o")
            dx, dy = (5, 3)
            if n in ("S14 standstill",):
                dy = -9
            if n in ("S13 + S14 + S12",):
                dy = -10
            if n == "ByteTrack association bt":
                dy = -9
            ha = "left"
            if n == "autonomous search, best":
                dx, dy, ha = (-4, 8, "right")
            if n == "lead beyond 30 m ignored":
                dx, dy = (5, 8)
            ax.annotate(n, (r, l), textcoords="offset points", xytext=(dx, dy), fontsize=6.3, ha=ha)
        ax.set_xlim(-3, xmax)
        ax.set_ylim(-1, ymax)
        ax.set_xlabel("Invalid onsets removed")
        ax.set_title(title, loc="left", fontsize=8)
    a.set_ylabel("Valid threats lost")
    b.text(0.97, 0.40, "shaded: score < 0\n(a lost threat costs\nten removed false onsets)", transform=b.transAxes, ha="right", va="center", fontsize=6.3, color="#7a3b35")
    style.save(fig, "fig_tradeoff")


def ladder() -> None:
    d = pd.read_csv(HERE / "data_ladder.csv")

    def get(ds, metric, rungs, ci=False):
        out = []
        for r in rungs:
            q = d[(d.rung == r) & (d.dataset == ds)]
            v = q[q.metric == metric].value
            lo = q[q.metric == metric.replace("absrel", "absrel_ci_lo").replace("mid_1e-4", "mid_ci_lo")].value if ci else None
            hi = q[q.metric == metric.replace("absrel", "absrel_ci_hi").replace("mid_1e-4", "mid_ci_hi")].value if ci else None
            out.append((r, float(v.iloc[0]) if len(v) else None, float(lo.iloc[0]) if ci and len(lo) else None, float(hi.iloc[0]) if ci and len(hi) else None))
        return out

    fig, axes = style.figure(10.5, nrows=2, ncols=3)
    axes = axes.ravel()

    def dots(ax, rows, xlabel, title, log=False, color=C["OURS"]):
        rows = [r for r in rows if r[1] is not None]
        y = np.arange(len(rows))[::-1]
        for yi, (n, v, lo, hi) in zip(y, rows):
            ax.plot(v, yi, "o", color=color if n not in ("FUc", "L1", "L2", "T3", "D5") else C["LYNE_A"], ms=5.5, zorder=3)
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [yi, yi], color="#444444", lw=1)
            ax.text(v, yi + 0.28, f"{v:.3g}", ha="center", fontsize=6.3)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.grid(axis="y", visible=False)
        if log:
            ax.set_xscale("log")
        ax.set_ylim(-0.7, len(rows) - 0.2)
        ax.margins(x=0.14)
        ax.set_ylim(-0.7, len(rows) - 0.2)

    dots(axes[0], get("kitti_phone_replay_16", "absrel", ["Original app", "V2-M", "D5", "FUc"]), "AbsRel", "(a) phone replay, 16 clips: distance")
    dots(axes[1], get("kitti_object_val_D1_boxes", "absrel", ["B1", "V2-M", "FUc", "L1", "L2"], ci=True), "AbsRel", "(b) KITTI Object validation")
    dots(axes[2], get("nuscenes_val_D1_boxes", "absrel", ["B1", "V2-M", "FUc", "L1", "L2"], ci=True), "AbsRel", "(c) nuScenes validation")
    dots(axes[3], get("kitti_phone_replay_16", "ttc_mae_s", ["Original app", "FUc", "LS-5", "D5", "EKF-h"]), "TTC MAE (s), log scale", "(d) phone replay: TTC", log=True)
    dots(axes[4], get("nuscenes_val_D1_tracks", "mid_1e-4", ["Two-frame ratio", "LS-5", "EKF-h", "T3"], ci=True), "MiD (x1e-4)", "(e) nuScenes tracks: TTC")
    axes[5].axis("off")
    axes[5].text(0.0, 0.8, "dark blue: shipped path\norange: rejected or research rung\nbars: 95 % interval where the\nsource gives one\nempty rung: no value in the sources", fontsize=7, va="top", transform=axes[5].transAxes)
    style.save(fig, "fig_ladder")


ALL = {"fig_a75_scatter": a75_scatter, "fig_a76_2x2": a76_2x2, "fig_c2k": c2k, "fig_carla": carla, "fig_ncap": ncap, "fig_rootcause": rootcause,
       "fig_tradeoff": tradeoff, "fig_ladder": ladder}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        ALL[k]()
