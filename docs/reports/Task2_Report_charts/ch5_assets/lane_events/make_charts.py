"""Charts for the lane-events report, drawn from the result JSONs (run: python make_charts.py)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


# 1) gates G1-G4 on test (final run test_v2) vs floors
m = load("score_test_v2/metrics.json")
names = ["G1 recall", "G2 precision", "G3 direction", "G4 crossed marking"]
vals = [m["recall"], m["precision"], m["direction_accuracy"], m["crossed_marking_accuracy"]]
floors = [0.80, 0.80, 0.95, 0.85]
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.bar(names, vals, color="#3b7dd8")
for b, v, f in zip(bars, vals, floors):
    ax.hlines(f, b.get_x(), b.get_x() + b.get_width(), colors="#c0392b", linestyles="--")
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0.5, 1.05)
ax.set_title(f"A73 test, 11 sessions: {m['n_silver_lane_changes']} silver lane changes, "
             f"{m['n_detector_lane_changes']} detector events (red = floor)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "gates_g1_g4.png", dpi=150)

# 2) G5 parity before / after fix 76a4993
sess = ["20261004_094055", "20261004_132657"]
metrics = [("event_rate", "events"), ("marking_rate", "marking"), ("state_rate", "state")]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
for ax, s in zip(axes, sess):
    before, after = load(f"g5/parity_{s}.json"), load(f"g5/parity_v2_{s}.json")
    xs = range(len(metrics))
    ax.bar([x - 0.2 for x in xs], [before[k] for k, _ in metrics], 0.4, label="before fix", color="#b0b0b0")
    ax.bar([x + 0.2 for x in xs], [after[k] for k, _ in metrics], 0.4, label="after 76a4993", color="#2e9d5b")
    for x, (k, _) in zip(xs, metrics):
        ax.text(x + 0.2, after[k] + 0.005, f"{after[k]:.3f}", ha="center", fontsize=8)
        ax.text(x - 0.2, before[k] + 0.005, f"{before[k]:.3f}", ha="center", fontsize=8)
    ax.axhline(0.95, color="#c0392b", ls="--", lw=1)
    ax.axhline(0.90, color="#c0392b", ls=":", lw=1)
    ax.set_xticks(list(xs), [n for _, n in metrics])
    ax.set_title(f"{s} ({after['n_frames']} frames)", fontsize=9)
axes[0].set_ylim(0.8, 1.02)
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("G5 phone (A73) vs PC parity — floors: events 0.90, marking/state 0.95", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "g5_parity_before_after.png", dpi=150)

# 3) per-session detector vs silver lane changes
ps = m["per_session"]
ks = sorted(ps)
fig, ax = plt.subplots(figsize=(8, 3.2))
xs = range(len(ks))
ax.bar([x - 0.2 for x in xs], [ps[k]["silver"] for k in ks], 0.4, label="silver labels", color="#f0a030")
ax.bar([x + 0.2 for x in xs], [ps[k]["detector"] for k in ks], 0.4, label="detector events", color="#3b7dd8")
ax.set_xticks(list(xs), [k[-6:] for k in ks], fontsize=8)
ax.set_ylabel("lane changes")
ax.legend(fontsize=8)
ax.set_title("Lane changes per test session", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "per_session_counts.png", dpi=150)
print("charts ->", OUT)
