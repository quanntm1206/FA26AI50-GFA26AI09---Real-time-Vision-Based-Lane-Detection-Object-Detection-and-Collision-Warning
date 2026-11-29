"""Training-loss curves of the three CULane models (UFLD-R18, LaneATT-R18, CLRNet-R18), all seeds found.

Sources (read-only): E:/FA26AI71_Quan/artifacts/experiments/<run>/ (UFLD tfevents, LaneATT train.log tqdm postfix,
CLRNet recorder log.txt) and D:/FA26AI71_lane_seeds/ufld_seed*/ (new UFLD seeds, tfevents).
Writes lane_loss_curves.json (epoch-binned mean loss) + lane_loss_curves.png.
Run with a Python that has tensorboard (WSL env adas-lane-baselines):
  python lane_loss_curves.py /mnt/e/FA26AI71_Quan/artifacts/experiments /mnt/d/FA26AI71_lane_seeds
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP, NEW = sys.argv[1], sys.argv[2]
OUT = Path(__file__).resolve().parent


def binned(points, per_epoch):
    """points = [(epoch_float, loss)] -> {epoch_index: mean loss}"""
    acc = defaultdict(list)
    for e, v in points:
        acc[int(e * per_epoch) / per_epoch].append(v)
    # median per bin: LaneATT's tensorboard logs single-batch values with rare large spikes
    return sorted((k, sorted(v)[len(v) // 2]) for k, v in acc.items())


def ufld(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    pts = []
    for ev in sorted(glob.glob(os.path.join(run_dir, "output", "*", "events.out*"))):
        ea = EventAccumulator(ev, size_guidance={"scalars": 0})
        ea.Reload()
        tags = [t for t in ea.Tags()["scalars"] if t.lower().startswith("loss")]
        for t in tags[:1] if "loss/loss" not in tags else ["loss/loss"]:
            pts += [(s.step, s.value) for s in ea.Scalars(t)]
    if not pts:
        return []
    steps_per_epoch = 2778
    best = {}
    for st, v in pts:  # resumed runs log the same steps twice: keep the last
        best[st] = v
    return binned([(st / steps_per_epoch, v) for st, v in sorted(best.items())], 4)


def laneatt(run_dir):
    """LaneATT tensorboard (global step, resumed runs overwrite the same steps); falls back to the tqdm log."""
    evs = sorted(glob.glob(os.path.join(run_dir, "output", "tensorboard", "*", "events.out*")))
    if evs:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        best = {}
        for ev in evs:
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            tags = ea.Tags()["scalars"]
            tag = next((t for t in tags if t.lower().endswith("loss") and "train" in t.lower()),
                       next((t for t in tags if "loss" in t.lower()), None))
            if tag:
                for s in ea.Scalars(tag):
                    best[s.step] = s.value
        if best:
            return binned([(st / 11110, v) for st, v in sorted(best.items())], 4)
    log = os.path.join(run_dir, "output", "train.log")
    if not os.path.isfile(log):
        return []
    rx = re.compile(r"(\d+)/11110 .*?loss=([\d.]+)\]")
    rs = re.compile(r"RESUME .* model_(\d+)\.pt")
    pts, epoch, last = {}, 0, -1
    with open(log, errors="ignore") as f:
        for line in f:
            r = rs.search(line)
            if r:  # resumed from checkpoint of epoch k -> next progress bar is epoch k (0-based)
                epoch, last = int(r.group(1)), -1
                continue
            for m in rx.finditer(line):
                st, v = int(m.group(1)), float(m.group(2))
                if st < last - 100:
                    epoch += 1
                last = st
                pts[(epoch, st)] = v  # a resumed epoch overwrites the interrupted one
    return binned([(e + st / 11110, v) for (e, st), v in sorted(pts.items())], 4)


def clrnet(run_dir):
    # resumed runs write one log.txt per start (directory names sort by time); step is global
    logs = sorted(glob.glob(os.path.join(run_dir, "output", "*", "log.txt")))
    if not logs:
        return []
    rx = re.compile(r"epoch: (\d+)\s+step: (\d+).*?loss: ([\d.]+)")
    per_epoch_steps = 88880 // 16
    pts = {}
    for lg in logs:
        with open(lg, errors="ignore") as f:
            for line in f:
                m = rx.search(line)
                if m:
                    pts[int(m.group(2))] = float(m.group(3))
    return binned([(st / per_epoch_steps, v) for st, v in sorted(pts.items())], 4)


runs = {
    "UFLD-R18": [("17", ufld, f"{EXP}/ufld_screen_seed17")]
    + [(s, ufld, f"{NEW}/ufld_seed{s}") for s in ("29", "43")],
    "LaneATT-R18": [("17", laneatt, f"{EXP}/laneatt_screen_seed17"), ("29", laneatt, f"{EXP}/laneatt_confirm_seed29"),
                    ("43", laneatt, f"{EXP}/laneatt_confirm_seed43")],
    "CLRNet-R18": [(s, clrnet, f"{EXP}/clrnet_confirm_seed{s}") for s in ("17", "29", "43")],
}
data = {}
for model, lst in runs.items():
    for seed, fn, d in lst:
        try:
            c = fn(d) if os.path.isdir(d) else []
        except Exception as exc:  # report, never hide
            print(f"{model} seed {seed}: {exc}")
            c = []
        data.setdefault(model, {})[seed] = c
        print(model, seed, "points", len(c), "last", c[-1] if c else None)

json.dump({"note": "median training loss per quarter epoch; loss scales differ between models (each repo's own loss); "
                   "CLRNet logs cover epochs 0-9 only (epochs 10-14 were resumed runs that wrote no loss lines)",
           "data": data}, open(OUT / "lane_loss_curves.json", "w"), indent=1)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (model, seeds) in zip(axes, data.items()):
    for seed, c in seeds.items():
        if c:
            ax.plot([p[0] for p in c], [p[1] for p in c], label=f"seed {seed}", lw=1.2)
    ax.set_title(model, fontsize=10)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (median per 1/4 epoch, log)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Training loss on CULane train (88,880 images); each model uses its own loss definition", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "lane_loss_curves.png", dpi=150)
print("saved")
