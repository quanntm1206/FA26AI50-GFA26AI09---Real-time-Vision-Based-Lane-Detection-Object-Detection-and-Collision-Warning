"""Error breakdown over ALL errors (no hand-picking) for the three lane sub-tasks.

1. CLRNet-R18 on CULane test (official evaluator, 9 categories): FP and FN counts per scenario, share of all errors.
2. C16 marking classifier on the locked BDD test (7,209 boundaries): confusion grouped into error types.
3. Lane events on A73 test (score_test_v2): every unmatched detector event / missed label, grouped by the cause noted in
   the silver label of the nearest candidate window.
Writes lane_failure_groups.json + lane_failure_groups.png.
"""
import glob
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
EXP = "E:/FA26AI71_Quan/artifacts/experiments"
LANE = "E:/FA26AI71_Quan/artifacts/lane/intrusion_next"
LE = "E:/FA26AI71_Quan/artifacts/validation_v3/lane_events"

# 1. CULane per scenario
off = glob.glob(f"{EXP}/clrnet_confirm_seed17/finalization/test/*/official")[0]
scen = {}
for f in sorted(glob.glob(os.path.join(off, "*.txt"))):
    t = open(f).read()
    m = re.search(r"tp: (\d+) fp: (\d+) fn: (\d+)", t)
    scen[Path(f).stem] = dict(zip(("tp", "fp", "fn"), map(int, m.groups())))
tot_err = sum(v["fp"] + v["fn"] for v in scen.values())
tot_gt = sum(v["tp"] + v["fn"] for v in scen.values())
culane = {k: {**v, "errors": v["fp"] + v["fn"], "share_of_errors": (v["fp"] + v["fn"]) / tot_err,
              "share_of_gt_lanes": (v["tp"] + v["fn"]) / tot_gt,
              "f1": 2 * v["tp"] / (2 * v["tp"] + v["fp"] + v["fn"]) if v["tp"] else 0.0}
          for k, v in scen.items()}

# 2. marking confusion
conf = json.load(open(f"{LANE}/dz_rv3_h3_bdd_20261003/test_C16_metrics.json"))["confusion"]


def gt_type(g):
    return ("broken" if g.startswith("dashed") else "solid", "double" if "double" in g else "single")


groups = {"đúng": 0, "liền → đứt (nguy hiểm: bỏ sót vi phạm)": 0, "đứt → liền (cảnh báo thừa)": 0,
          "đôi → đơn (cùng loại liền)": 0, "đơn → đôi": 0, "không chắc (UNKNOWN, fail-closed)": 0}
for k, n in conf.items():
    g, p = [s.strip() for s in k.split("->")]
    gt, gm = gt_type(g)
    pt, pm = p.split("/")
    if pt == "None":
        groups["không chắc (UNKNOWN, fail-closed)"] += n
    elif pt != gt:
        groups["liền → đứt (nguy hiểm: bỏ sót vi phạm)" if gt == "solid" else "đứt → liền (cảnh báo thừa)"] += n
    elif pm != gm:
        groups["đôi → đơn (cùng loại liền)" if gm == "double" else "đơn → đôi"] += n
    else:
        groups["đúng"] += n
n_all = sum(groups.values())
n_err = n_all - groups["đúng"]
marking = {"n_boundaries": n_all, "n_errors_incl_unknown": n_err,
           "groups": {k: {"n": v, "share_of_all": v / n_all, "share_of_errors": (v / n_err if k != "đúng" else None)}
                      for k, v in groups.items()}}

# 3. lane events: unmatched detector events + missed labels, cause from the nearest window's silver note
m = json.load(open(f"{LE}/score_test_v2/metrics.json"))
cands = json.load(open(f"{LE}/review_test/candidates.json"))["windows"]
labels = json.load(open(f"{LE}/review_test/silver_labels.json"))


def note_near(sess, t):
    w = min((w for w in cands if w["session_id"] == sess), key=lambda w: abs(w["t_center_s"] - t))
    lab = labels[w["window_id"]]
    return w["window_id"], lab["lane_change"], lab.get("note", "")


def cause(lc, note):
    n = note.lower()
    if "drift" in n or "on white broken line" in n or "return" in n:
        return "trôi lên vạch đứt rồi quay lại (không hoàn tất đổi làn)"
    if "intersection" in n or "crosswalk" in n:
        return "giao lộ / vạch qua đường (không có vạch làn)"
    if any(s in n for s in ("construction", "unmarked", "faded", "toll", "yard", "merge")):
        return "công trường / không vạch / vạch mờ"
    if lc in ("left", "right"):
        return "đúng thời điểm nhưng sai hướng hoặc loại event"
    return "khác (đường thẳng, không thấy nguyên nhân rõ)"


ev = []
for e in m["unmatched_detector"]:
    wid, lc, note = note_near(e["session"], e["t"])
    ev.append({"kind": "báo sai (FP)", "session": e["session"], "t_s": round(e["t"], 1), "dir": e["dir"],
               "severity": e["severity"], "window": wid, "label": lc, "note": note, "cause": cause(lc, note)})
for e in m["missed_silver"]:
    wid, lc, note = note_near(e["session"], e["t"])
    ev.append({"kind": "bỏ sót (FN)", "session": e["session"], "t_s": e["t"], "dir": e["dir"], "window": wid,
               "label": lc, "note": note, "cause": "đúng thời điểm nhưng sai hướng hoặc loại event"})
by_cause = {}
for e in ev:
    by_cause[e["cause"]] = by_cause.get(e["cause"], 0) + 1
lane_events = {"n_fp": len(m["unmatched_detector"]), "n_fn": len(m["missed_silver"]), "by_cause": by_cause, "events": ev}

json.dump({"culane_clrnet_confirm_seed17_test": culane, "culane_total_errors": tot_err, "marking_c16_bdd_test": marking,
           "lane_events_a73_test_v2": lane_events}, open(OUT / "lane_failure_groups.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ks = sorted(culane, key=lambda k: -culane[k]["errors"])
axes[0].barh(ks[::-1], [culane[k]["share_of_errors"] * 100 for k in ks[::-1]], color="#3b7dd8", label="% lỗi (FP+FN)")
axes[0].barh(ks[::-1], [culane[k]["share_of_gt_lanes"] * 100 for k in ks[::-1]], color="none", edgecolor="#c0392b",
             label="% làn GT")
axes[0].set_xlabel("%")
axes[0].set_title(f"CLRNet-R18 (confirm seed 17), CULane test: {tot_err:,} lỗi theo scenario", fontsize=9)
axes[0].legend(fontsize=8)
gk = [k for k in groups if k != "đúng"]
axes[1].barh(gk[::-1], [groups[k] for k in gk[::-1]], color="#e08a2e")
for i, k in enumerate(gk[::-1]):
    axes[1].text(groups[k] + 3, i, f"{groups[k]} ({groups[k] / n_err:.0%})", va="center", fontsize=8)
axes[1].set_title(f"C16 loại vạch, BDD test: {n_err} lỗi / {n_all} biên", fontsize=9)
axes[1].set_xlabel("số biên")
axes[1].set_xlim(0, max(groups[k] for k in gk) * 1.35)
ck = sorted(by_cause, key=lambda k: by_cause[k])
axes[2].barh(ck, [by_cause[k] for k in ck], color="#7b5ea7")
axes[2].set_title(f"Đổi làn A73 test: {lane_events['n_fp']} báo sai + {lane_events['n_fn']} bỏ sót", fontsize=9)
axes[2].set_xlabel("số event")
for ax in axes:
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "lane_failure_groups.png", dpi=150)
print(json.dumps({"culane_errors": tot_err, "marking": groups, "lane_events": by_cause}, ensure_ascii=False, indent=1))

