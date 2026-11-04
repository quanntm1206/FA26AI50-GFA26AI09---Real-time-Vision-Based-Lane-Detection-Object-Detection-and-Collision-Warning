import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import datetime as dt
import os

OUT = os.path.join(os.path.dirname(__file__), "fig")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
BLUE, ORANGE, GREEN, GREY, RED = "#2a6fdb", "#e8743b", "#2e9e5b", "#9aa0a6", "#c0392b"


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color="#333"))


# 1. PC architecture
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.axis("off")
box(ax, 0.1, 1.7, 1.5, 0.9, "Camera / video\n(dash-cam, A73)\nframe_id, t_ns", "#eef1f4")
box(ax, 2.3, 3.0, 2.6, 0.95, "LANE worker\nCLRNet-R18 (ONNX Runtime)\nfallback UFLD-R18", "#dbe8fb")
box(ax, 2.3, 1.65, 2.6, 0.95, "OBJECT worker\nYOLOv8s@960 TensorRT FP16\nBoT-SORT, seg mask, vehicle type", "#fde3d6")
box(ax, 2.3, 0.3, 2.6, 0.95, "DEPTH / RANGE worker\nDepth Anything V2-S (every 3rd)\nGeoDepth Z = f*H/h + Kalman", "#d9f2e3")
box(ax, 5.6, 3.0, 2.0, 0.95, "Lane -> ground\nego corridor + horizon", "#dbe8fb")
box(ax, 5.6, 0.95, 2.0, 1.0, "Join by frame_id\n(stale > 300 ms\nmarked, fail-closed)", "#f5f0d8")
box(ax, 8.2, 1.7, 1.25, 0.95, "Fusion hook\nrisk per lane\nTTC", "#efe3f7")
box(ax, 9.7, 1.7, 1.2, 0.95, "FCW / LDW\nevents, overlay\n(warnings OFF)", "#eef1f4")
for y in (3.45, 2.1, 0.75):
    arrow(ax, 1.6, 2.15, 2.3, y)
arrow(ax, 4.9, 3.45, 5.6, 3.45)
arrow(ax, 4.9, 2.1, 5.6, 1.6)
arrow(ax, 4.9, 0.75, 5.6, 1.2)
arrow(ax, 6.6, 3.0, 6.6, 1.95)
arrow(ax, 7.6, 1.45, 8.2, 2.0)
arrow(ax, 9.45, 2.15, 9.7, 2.15)
ax.text(5.5, 4.1, "JSONL contracts: lane_frame_v1, track_frame_v1, corridor_frame_v1, track_range_risk_v1",
        ha="center", fontsize=8.5, style="italic")
fig.tight_layout(); fig.savefig(f"{OUT}/en_architecture.png", dpi=200); plt.close(fig)

# 2. Android per-frame flow
steps = ["CameraX RGBA /\nVideoReplay", "Upright Bitmap\n(rotate)", "YOLO detect\n(TFLite GPU / ORT)",
         "Range from\nsize prior", "SimpleTracker\n(IoU 0.3)", "Lane: CLRNet\n(async, ORT CPU)",
         "Marking type\n(every 3rd lane)", "LaneEventEngine\n(LDW events)", "LeadSelector +\nLeadHold",
         "SafeGapRule +\nTTC estimator", "Overlay +\nRunLogger"]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_xlim(0, 11.4); ax.set_ylim(0, 3.6); ax.axis("off")
pos = []
for i, s in enumerate(steps):
    r, c = divmod(i, 6)
    x = 0.15 + c * 1.9 if r == 0 else 0.15 + (5 - c) * 1.9
    y = 2.3 if r == 0 else 0.4
    fc = "#dbe8fb" if "Lane" in s or "Marking" in s or "LaneEvent" in s else ("#fde3d6" if "YOLO" in s or "Tracker" in s else "#eef1f4")
    box(ax, x, y, 1.6, 0.95, s, fc)
    pos.append((x, y))
for i in range(len(steps) - 1):
    (x1, y1), (x2, y2) = pos[i], pos[i + 1]
    if y1 == y2:
        if x2 > x1: arrow(ax, x1 + 1.6, y1 + 0.47, x2, y2 + 0.47)
        else: arrow(ax, x1, y1 + 0.47, x2 + 1.6, y2 + 0.47)
    else:
        arrow(ax, x1 + 0.8, y1, x2 + 0.8, y2 + 0.95)
ax.text(5.7, 3.45, "ThermalPolicy (thermal status + headroom) caps FPS and sets laneEveryNth", ha="center", fontsize=9, style="italic")
fig.tight_layout(); fig.savefig(f"{OUT}/en_android_flow.png", dpi=200); plt.close(fig)

# 3. Gantt
tasks = [
    ("Planning, data lock, contracts", "2026-09-15", "2026-09-21"),
    ("Environment + baseline screening", "2026-09-18", "2026-09-28"),
    ("Lane Task 2 (6 models, 3 seeds)", "2026-09-21", "2026-10-25"),
    ("Object Task 2 (YOLOv8s/v10s/11s)", "2026-10-02", "2026-10-17"),
    ("Depth / TTC / CARLA (GeoDepth)", "2026-10-02", "2026-10-11"),
    ("A73 data drive + labelling", "2026-10-04", "2026-10-20"),
    ("Prototype v1 + Task 2 review", "2026-10-07", "2026-10-16"),
    ("D4/R1 fine-tune + Review 2", "2026-10-18", "2026-10-28"),
    ("Small-box / W2-W3 / D5 studies", "2026-10-29", "2026-11-02"),
    ("E5 phone models + A73 bench", "2026-10-30", "2026-11-03"),
    ("Lane phone FPS + thermal policy", "2026-10-31", "2026-11-04"),
    ("Repo tidy, release roll-up, reports", "2026-11-01", "2026-11-04"),
    ("Android MVP (planned)", "2026-11-05", "2026-11-15"),
]
fig, ax = plt.subplots(figsize=(11, 4.8))
for i, (n, a, b) in enumerate(tasks):
    a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    ax.barh(i, (b - a).days + 1, left=a, color=GREY if "planned" in n else BLUE, height=0.6)
ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks]); ax.invert_yaxis()
for d, lab in [("2026-10-16", "Task 2 review"), ("2026-11-04", "Release")]:
    ax.axvline(dt.date.fromisoformat(d), color=RED, ls="--", lw=1)
    ax.text(dt.date.fromisoformat(d), -0.9, lab, color=RED, ha="center", fontsize=8)
ax.grid(axis="x", alpha=0.3); fig.autofmt_xdate()
fig.tight_layout(); fig.savefig(f"{OUT}/en_gantt.png", dpi=200); plt.close(fig)

# 4. Lane F1 paper vs ours
models = ["UFLD-R18", "LaneATT-R18", "CLRNet-R18"]
paper = [68.40, 75.09, 79.58]; ours = [69.44, 74.95, 79.14]; err = [0.10, 0.39, 0.23]
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(3)
ax.bar([i - 0.2 for i in x], paper, 0.4, label="Paper (CULane test)", color=GREY)
ax.bar([i + 0.2 for i in x], ours, 0.4, yerr=err, capsize=3, label="Ours, 3 seeds (CULane test)", color=BLUE)
for i in x:
    ax.text(i + 0.2, ours[i] + 0.6, f"{ours[i]:.2f}", ha="center", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(models); ax.set_ylim(60, 84); ax.set_ylabel("F1 @ IoU 0.5 (%)")
ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/en_lane_f1.png", dpi=200); plt.close(fig)

# 5. Thermal policy
pol = ["v1 sync\n(old app)", "v2", "v3", "v4\n(default)", "v5", "v6"]
fps = [1.263, 2.990, 2.925, 3.308, 3.233, 2.970]
lps = [0.117, 0.476, 1.040, 1.162, 0.800, 0.955]
fig, ax = plt.subplots(figsize=(8, 3.6))
x = range(len(pol))
ax.bar([i - 0.2 for i in x], fps, 0.4, label="Pipeline FPS (10 min)", color=BLUE)
ax.bar([i + 0.2 for i in x], lps, 0.4, label="Lane results/s (min 4-10)", color=ORANGE)
for i in x:
    ax.text(i - 0.2, fps[i] + 0.05, f"{fps[i]:.2f}", ha="center", fontsize=8)
    ax.text(i + 0.2, lps[i] + 0.05, f"{lps[i]:.2f}", ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(pol); ax.legend(); ax.grid(axis="y", alpha=0.3)
ax.set_title("Galaxy A73, yolo11n 544x960 GPU + CLRNet-R18 800x320 (one run each)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/en_thermal.png", dpi=200); plt.close(fig)

# 6. Detector comparison
det = ["YOLOv10n", "YOLO11s", "YOLOv10s", "YOLOv8s"]
m = [0.2461, 0.2957, 0.2967, 0.2999]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.barh(det, m, color=[GREY, ORANGE, GREEN, BLUE])
for i, v in enumerate(m): ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=9)
ax.set_xlim(0.2, 0.32); ax.set_xlabel("BDD100K val mAP50-95 (10 classes, 640 px)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/en_detectors.png", dpi=200); plt.close(fig)

# 7. CARLA crash avoidance
sc = ["Rear-end\n<=50 km/h", "Rear-end\n>50 km/h", "CCRs", "All\nscenarios"]
rate = [18 / 22, 3 / 8, 6 / 8, 23 / 34]; lab = ["18/22", "3/8", "6/8", "23/34"]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.bar(sc, rate, color=[BLUE, ORANGE, GREEN, GREY])
for i, v in enumerate(rate): ax.text(i, v + 0.02, f"{lab[i]} ({v:.2f})", ha="center", fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Collisions avoided (rate)")
ax.set_title("CARLA closed loop: TTC < 3.5 s for 2 frames, 1.2 s reaction", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/en_carla.png", dpi=200); plt.close(fig)
print("ok")
