"""GT5 pilot gate (plan N2). Compares agent boxes with reference truths at height >= 25 px, in the WSL venv.
Reference: the pooled true-positive boxes of all 15 models on GT3c (human-reviewed), and the same pool on GT4 as a wider set.
The reference is incomplete, so an agent box matching neither is written to `to_adjudicate` for viewing instead of being called wrong.
Pool labels are post-remap (bicycle reported as motorcycle), so class agreement treats motorcycle and bicycle as one.
Agent rider + motorcycle boxes of one person are matched to pool boxes one to one per IoU, whatever the class.
  python gt5_pilot_score.py --out /mnt/d/FA26AI71_d4/d5/gt5_agent/pilot/pilot_score_v1.json [--pilot-dir <dir>] [--adjudicated <json>]
--adjudicated: {"<tag>#<i>": true|false}, true = real object with a good box."""
import argparse, glob, json, statistics as st, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/mnt/e/wt_research/object_rv2/small_box")
import size_table as T  # noqa: E402

D = Path("/mnt/d/FA26AI71_d4")
P = D / "d5/gt5_agent/pilot"
MIN_H = 25
TWO = {"motorcycle", "bicycle"}


def same(a, b):
    return a == b or {a, b} <= TWO


def pools(frames):
    out = {}
    for g in ("gt3c", "gt4"):
        merged = {}
        for f in "AB":
            docs, _ = T.load(g, f)
            merged.update(T.truth_pool(docs.values()))
        out[g] = {k: [(l, b) for l, b in merged.get(k, []) if l in T.SC.SEVEN] for k in frames}
    return out


def match(agent, ref):
    """greedy on IoU, one to one; returns {agent index: (ref index, iou)}"""
    pairs = sorted(((T.iou(a["xyxy"], r[1]), i, j) for i, a in enumerate(agent) for j, r in enumerate(ref)), reverse=True)
    used_a, used_r, out = set(), set(), {}
    for v, i, j in pairs:
        if v >= 0.5 and i not in used_a and j not in used_r:
            used_a.add(i); used_r.add(j); out[i] = (j, v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-dir", type=Path, default=P)
    ap.add_argument("--adjudicated", type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = {r["tag"]: r["frame_file"] for r in json.loads((a.pilot_dir / "index.json").read_text())}
    labels = {}
    for p in glob.glob(str(a.pilot_dir / "labels_batch*.json")):
        labels.update(json.loads(Path(p).read_text(encoding="utf-8")))
    missing = sorted(set(index) - set(labels))
    if missing:
        raise SystemExit(f"frames without labels: {missing}")
    adj = json.loads(a.adjudicated.read_text()) if a.adjudicated else {}
    ref = pools(list(index.values()))
    c, ious, todo = Counter(), [], []
    for tag, ff in index.items():
        boxes = [b for b in labels[tag]["boxes"] if T.height(b["xyxy"]) >= MIN_H]
        truth = [t for t in ref["gt3c"][ff] if T.height(t[1]) >= MIN_H]
        wide = [t for t in ref["gt4"][ff] if T.height(t[1]) >= MIN_H]
        m = match(boxes, truth)
        c["ref_truths"] += len(truth)
        c["agent_boxes"] += len(boxes)
        c["matched_iou50"] += len(m)
        for i, (j, v) in m.items():
            ious.append(v)
            c["class_ok" if same(boxes[i]["label"], truth[j][0]) else "class_bad"] += 1
        rest = [i for i in range(len(boxes)) if i not in m]
        other = match([boxes[i] for i in rest], wide)
        c["matched_only_gt4"] += len(other)
        for k, i in enumerate(rest):
            if k in other:
                continue
            key = f"{tag}#{i}"
            if key in adj:
                c["adjudicated_real" if adj[key] else "adjudicated_wrong"] += 1
            else:
                todo.append({"key": key, "frame_file": ff, **boxes[i]})
        unmatched_truth = [t for j, t in enumerate(truth) if j not in {x for x, _ in m.values()}]
        ign = labels[tag].get("ignore") or []
        c["truth_missed_inside_ignore"] += sum(any(T.iou(t[1], r) > 0 or (r[0] <= t[1][0] and r[1] <= t[1][1] and r[2] >= t[1][2] and r[3] >= t[1][3]) for r in ign) for t in unmatched_truth)
    n = c["matched_iou50"]
    good = n + c["matched_only_gt4"] + c["adjudicated_real"]
    res = {"counts": dict(c), "recall": n / c["ref_truths"], "iou_median": st.median(ious), "class_agreement": c["class_ok"] / n,
           "precision_if_unjudged_wrong": good / c["agent_boxes"], "precision_if_unjudged_right": (good + len(todo)) / c["agent_boxes"],
           "to_adjudicate": todo,
           "gate": {"recall>=0.85": n / c["ref_truths"] >= 0.85, "iou_median>=0.70": st.median(ious) >= 0.70, "class>=0.85": c["class_ok"] / n >= 0.85,
                    "precision>=0.85": None if todo else good / c["agent_boxes"] >= 0.85}}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "to_adjudicate"}, indent=0), "\nto adjudicate:", len(todo))


if __name__ == "__main__":
    main()
