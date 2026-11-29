"""Small-box study, measurement 3 (docs/reports/review2/small_box_preregistration.md): replay a lead-box height gate on saved
FCW logs. No inference. Heights are A73-equivalent pixels (h * 1278 / fy), so one cut means one distance on both cameras.
A frame warns only if the lead box height is >= the cut; frames with unknown height are kept. An onset is suppressed when no
frame of its warning run passes, otherwise delayed. Test data needs --locked-c.
  python fcw_gate_replay.py --split dev --out /mnt/d/FA26AI71_d4/small_box/fcw_gate_dev_v1.json
  python fcw_gate_replay.py --split test --locked-c 25 --out /mnt/d/FA26AI71_d4/small_box/fcw_gate_test_v1.json"""
import argparse, glob, hashlib, json, os, re, statistics as st, subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

A73_FY = 1278.0
CARLA_FY = 640.0  # 1280 px wide, fov 90 (crash_dev_highway_v1.json)
CAR_H_M = 1.5
CLASS_H_M = {"car": 1.5, "truck": 3.2, "bus": 3.2, "train": 3.2, "motorcycle": 1.6, "rider": 1.6, "bicycle": 1.6, "pedestrian": 1.6}
CLASS_NORM = False
CUTS = [16, 20, 25, 32, 48]
LOGS = Path(os.path.expanduser("~/crash_outputs"))
A73_LABELS = Path("/mnt/e/FA26AI71_Quan/artifacts/fcw_a73_fa_20261016")
SPLITS = {"dev": {"a73": os.path.expanduser("~/fcwa73v2_outputs/*"), "a73_labels": A73_LABELS / "labels_v2.json",
                  "carla": ["dev_highway", "dev_ped"]},
          "test": {"a73": str(LOGS / "test_a73/*"), "a73_labels": A73_LABELS / "labels_test_a73.json",
                   "carla": ["test_highway", "test_ped", "test_fa"]}}


def required_range_m(kmh):
    v = kmh / 3.6
    return v * (0.5 + 1.5) + v * v / (2 * 6)


def h_equiv(h_px, fy):
    return h_px * A73_FY / fy


def h_norm(h_px, fy, label):
    """height of an equally distant 1.5 m car, so a cut C means the range 1278 * 1.5 / C for every class"""
    return h_equiv(h_px, fy) * CAR_H_M / CLASS_H_M.get(label, CAR_H_M)


def h_min_for_speed(kmh):
    return A73_FY * CAR_H_M / required_range_m(kmh)


def warning_runs(rows):
    runs, cur = [], []
    for r in rows:
        if r["warning"]:
            cur.append(r)
        elif cur:
            runs.append(cur); cur = []
    return runs + [cur] if cur else runs


def gate_run(run, cut):
    h0 = run[0]["h"]
    i = next((k for k, r in enumerate(run) if r["h"] is None or r["h"] >= cut), None)
    if i is None:
        return {"suppressed": True, "delay_frames": None, "delay_s": None, "h_at_onset": h0}
    return {"suppressed": False, "delay_frames": i, "delay_s": (run[i]["timestamp_ns"] - run[0]["timestamp_ns"]) / 1e9, "h_at_onset": h0}


def lead_heights(track_path, want):
    """{(frame_id, track_id): height px} for the wanted pairs; reads the mask-heavy file line by line."""
    frames = {f for f, _ in want}
    out = {}
    with open(track_path, encoding="utf-8") as fh:
        for line in fh:
            m = re.search(r'"frame_id": "([^"]+)"', line[:200])
            if not m or m.group(1) not in frames:
                continue
            for det in json.loads(line).get("detections") or []:
                key = (m.group(1), str(det.get("track_id")))
                if key in want:
                    b = det["bbox_xyxy_px"]
                    out[key] = (b[3] - b[1], det.get("label"))
    return out


def load_run(d, fy):
    p = Path(d) / "runtime/parallel"
    rows = [json.loads(l) for l in open(p / "fcw_frames.jsonl", encoding="utf-8")]
    want = {(r["frame_id"], str(r["lead_track_id"])) for r in rows if r["warning"] and r["lead_track_id"] is not None}
    hs = lead_heights(p / "track_frames.jsonl", want) if want else {}
    for r in rows:
        hit = hs.get((r["frame_id"], str(r["lead_track_id"])))
        r["h"] = None if hit is None else h_norm(hit[0], fy, hit[1]) if CLASS_NORM else h_equiv(hit[0], fy)
    return rows


def spread(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
    return {"n": len(xs), "min": xs[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": xs[-1]}


def a73(split):
    labels = {o["frame_id"]: o for o in json.loads(split["a73_labels"].read_text(encoding="utf-8"))["onsets"]}
    onsets, minutes = [], 0.0
    for d in sorted(glob.glob(split["a73"])):
        rows = load_run(d, A73_FY)
        minutes += len(rows) / 600
        for run in warning_runs(rows):
            lab = labels.get(run[0]["frame_id"])
            onsets.append({"frame_id": run[0]["frame_id"], "label": lab and lab["label"],
                           "category": lab and (lab.get("category") or lab["label"]), "run": run})
    cat = Counter(o["category"] for o in onsets)
    res = {"minutes": minutes, "onsets": len(onsets), "unlabelled": [o["frame_id"] for o in onsets if o["label"] is None],
           "by_category": {str(k): v for k, v in cat.items()},
           "unknown_height_frames": sum(r["h"] is None for o in onsets for r in o["run"]),
           "warning_frames": sum(len(o["run"]) for o in onsets),
           "h_at_onset": {str(c): spread([o["run"][0]["h"] for o in onsets if o["category"] == c]) for c in cat}, "cuts": {}}
    n_false = sum(o["label"] == "FALSE" for o in onsets)
    for c in CUTS:
        g = [(o, gate_run(o["run"], c)) for o in onsets]
        sup = Counter(str(o["category"]) for o, x in g if x["suppressed"])
        res["cuts"][str(c)] = {"suppressed": dict(sup), "FAR_reduction": sup["FAR"] / cat["FAR"] if cat["FAR"] else None,
                               "false_per_10min_before": 10 * n_false / minutes,
                               "false_per_10min_after": 10 * sum(o["label"] == "FALSE" and not x["suppressed"] for o, x in g) / minutes,
                               "delayed": sum(not x["suppressed"] and x["delay_frames"] > 0 for _, x in g)}
    return res


def speed_of(name):
    m = re.search(r"_(\d+)kmh", name)
    return float(m.group(1)) if m else None


def family_of(name):
    m = re.search(r"_ep\d+_([A-Za-z_]+?)_(?:Clear|Wet|Cloud|Hard|Soft|Mid)", name)
    return m.group(1) if m else "other"


def carla(split):
    fam = defaultdict(list)
    for s in split["carla"]:
        for d in sorted(glob.glob(str(LOGS / s / "*"))):
            rows = load_run(d, CARLA_FY)
            name = os.path.basename(d)
            fam[f"{s}/{family_of(name)}"].append({"name": name, "kmh": speed_of(name), "runs": warning_runs(rows),
                                                  "rule": rows[0]["rule"] if rows else None})
    res = {"rules": sorted({json.dumps(e["rule"], sort_keys=True) for v in fam.values() for e in v}), "families": {}}
    for f, eps in sorted(fam.items()):
        row = {"episodes": len(eps), "warned_before": sum(bool(e["runs"]) for e in eps),
               "h_first_warning": spread([e["runs"][0][0]["h"] for e in eps if e["runs"]]), "gates": {}}
        for key in [str(c) for c in CUTS] + ["speed"]:
            lost, delays = [], []
            for e in eps:
                if not e["runs"]:
                    continue
                cut = (h_min_for_speed(e["kmh"]) if e["kmh"] else 0) if key == "speed" else float(key)
                g = [gate_run(r, cut) for r in e["runs"]]
                first = next((i for i, x in enumerate(g) if not x["suppressed"]), None)
                if first is None:
                    lost.append(e["name"]); continue
                delays.append((e["runs"][first][0]["timestamp_ns"] - e["runs"][0][0]["timestamp_ns"]) / 1e9 + g[first]["delay_s"])
            row["gates"][key] = {"warned_after": row["warned_before"] - len(lost), "lost": lost,
                                 "delay_median_s": st.median(delays) if delays else None, "delay_max_s": max(delays) if delays else None}
        res["families"][f] = row
    return res


def main():
    global CUTS, CLASS_NORM
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--locked-c", type=float)
    ap.add_argument("--class-norm", action="store_true", help="gate on class-normalised height, i.e. on estimated range (addendum)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    CLASS_NORM = a.class_norm
    if a.class_norm and a.locked_c is None:
        CUTS = [round(A73_FY * CAR_H_M / d, 1) for d in (96, 77, 56, 40)]
    if a.split == "test" and a.locked_c is None:
        raise SystemExit("--split test needs --locked-c: C is chosen on dev first")
    if a.locked_c is not None:
        CUTS = [a.locked_c]
    s = SPLITS[a.split]
    doc = {"note": __doc__, "split": a.split, "class_norm": CLASS_NORM, "cuts": CUTS, "a73": a73(s), "carla": carla(s),
           "labels_sha256": hashlib.sha256(s["a73_labels"].read_bytes()).hexdigest(),
           "git": subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "utc": datetime.now(timezone.utc).isoformat()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({"onsets": doc["a73"]["onsets"], "by_category": doc["a73"]["by_category"], "unlabelled": len(doc["a73"]["unlabelled"])}))


if __name__ == "__main__":
    main()
