"""Score A73 lane-change events against Claude-reviewed silver labels (protocol lane_events_protocol_v1, gates G1-G4).

Usage:
  python scripts/validation/lane_events_score.py --run <test run dir> --review <review_test dir> --out <dir> [--disagreements]

Inputs: <run>/<session>/events.json (detector), <review>/candidates.json, <review>/silver_labels.json,
optional <review>/user_spotcheck.json. Match = same session, same direction, |dt| <= 1.5 s, greedy one-to-one by |dt|.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LANE_CHANGE_PREFIXES = ("LANE_CHANGE_", "VIOLATION_SOLID_", "CROSSING_UNKNOWN_MARKING_")
MATCH_S = 1.5
WINDOW_HALF_S = 3.0
GATES = {"G1_recall": 0.80, "G2_precision": 0.80, "G3_direction": 0.95, "G4_crossed_marking": 0.85}


def load_detector(run: Path) -> list[dict]:
    out = []
    for sdir in sorted(p for p in run.iterdir() if p.is_dir()):
        ep = sdir / "events.json"
        if not ep.is_file():
            continue
        for e in json.loads(ep.read_text(encoding="utf-8")):
            # every centreline crossing of an ego boundary is a lane change; the type prefix only carries the
            # severity of the crossed marking (lane_events.py: LANE_CHANGE_* / VIOLATION_SOLID_* / CROSSING_UNKNOWN_MARKING_*)
            if not str(e.get("type", "")).startswith(LANE_CHANGE_PREFIXES):
                continue
            out.append({
                "session": sdir.name,
                "t": e["timestamp_ns"] / 1e9,
                "dir": "left" if e["type"].endswith("LEFT") else "right",
                "marking": {"VIOLATION_SOLID": "solid", "LANE_CHANGE": "broken"}.get(e.get("severity"), "unknown"),
                "severity": e.get("severity"),
            })
    return out


def silver_events(windows: list[dict], labels: dict) -> tuple[list[dict], list[dict]]:
    """Lane changes from silver labels (deduplicated across overlapping windows) and the excluded 'unsure' windows."""
    events, unsure = [], []
    for w in windows:
        lab = labels[w["window_id"]]
        if lab["lane_change"] == "unsure":
            unsure.append(w)
            continue
        if lab["lane_change"] not in ("left", "right"):
            continue
        ev = {"session": w["session_id"], "t": lab["t_ms"] / 1000.0, "dir": lab["lane_change"],
              "marking": lab["crossed_marking"], "window_id": w["window_id"]}
        if any(e["session"] == ev["session"] and e["dir"] == ev["dir"] and abs(e["t"] - ev["t"]) <= MATCH_S for e in events):
            continue
        events.append(ev)
    return events, unsure


def in_window(ev: dict, w: dict) -> bool:
    return ev["session"] == w["session_id"] and abs(ev["t"] - w["t_center_s"]) <= WINDOW_HALF_S


def greedy_match(a: list[dict], b: list[dict], same_dir: bool) -> list[tuple[int, int]]:
    pairs = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if x["session"] != y["session"] or (same_dir and x["dir"] != y["dir"]):
                continue
            dt = abs(x["t"] - y["t"])
            if dt <= MATCH_S:
                pairs.append((dt, i, j))
    used_a, used_b, out = set(), set(), []
    for _, i, j in sorted(pairs):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j))
    return out


def ratio(n: int, d: int) -> float:
    return n / d if d else float("nan")


def score(run: Path, review: Path) -> dict:
    cands = json.loads((review / "candidates.json").read_text(encoding="utf-8"))
    windows = cands["windows"]
    labels = json.loads((review / "silver_labels.json").read_text(encoding="utf-8"))
    missing = [w["window_id"] for w in windows if w["window_id"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} windows without a silver label, e.g. {missing[:3]}")

    det_all = load_detector(run)
    silver, unsure = silver_events(windows, labels)
    # Detector events inside an 'unsure' window are excluded from precision (protocol: unsure windows excluded).
    det = [e for e in det_all if not any(in_window(e, w) for w in unsure)]
    sil = [e for e in silver if not any(in_window(e, w) for w in unsure)]

    m = greedy_match(sil, det, same_dir=True)
    recall = ratio(len(m), len(sil))
    precision = ratio(len(m), len(det))

    mt = greedy_match(sil, det, same_dir=False)
    dir_ok = sum(1 for i, j in mt if sil[i]["dir"] == det[j]["dir"])
    direction_accuracy = ratio(dir_ok, len(mt))

    vis = [(i, j) for i, j in m if sil[i]["marking"] in ("solid", "broken", "double")]
    def norm(x: str) -> str:
        return "solid_or_double" if x in ("solid", "double") else x
    mk_ok = sum(1 for i, j in vis if norm(det[j]["marking"]) == norm(sil[i]["marking"]))
    mk_unknown = sum(1 for i, j in vis if det[j]["marking"] == "unknown")
    crossed_marking_accuracy = ratio(mk_ok, len(vis))

    rand_none = [w for w in windows if "random" in w["sources"] and labels[w["window_id"]]["lane_change"] == "none"]
    fa = [e for e in det_all if any(in_window(e, w) for w in rand_none)]
    rand_hours = len(rand_none) * 2 * WINDOW_HALF_S / 3600.0

    matched_det = {j for _, j in m}
    matched_sil = {i for i, _ in m}
    per_session: dict[str, dict] = {}
    for e in det_all:
        per_session.setdefault(e["session"], {"detector": 0, "silver": 0})["detector"] += 1
    for e in silver:
        per_session.setdefault(e["session"], {"detector": 0, "silver": 0})["silver"] += 1

    lab_counts: dict[str, int] = {}
    for w in windows:
        k = labels[w["window_id"]]["lane_change"]
        lab_counts[k] = lab_counts.get(k, 0) + 1

    metrics = {
        "recall": recall, "precision": precision, "direction_accuracy": direction_accuracy,
        "crossed_marking_accuracy": crossed_marking_accuracy,
        "n_silver_lane_changes": len(sil), "n_detector_lane_changes": len(det),
        "n_detector_lane_changes_all": len(det_all), "n_matched": len(m),
        "n_time_matched_any_direction": len(mt), "n_direction_correct": dir_ok,
        "n_marking_scored": len(vis), "n_marking_correct": mk_ok, "n_marking_detector_unknown": mk_unknown,
        "random_windows_none": len(rand_none), "random_hours": rand_hours,
        "random_false_alarms": len(fa), "random_false_alarms_per_hour": ratio(len(fa), 1) / rand_hours if rand_hours else float("nan"),
        "window_label_counts": lab_counts, "n_unsure_windows": len(unsure), "per_session": per_session,
        "missed_silver": [sil[i] for i in range(len(sil)) if i not in matched_sil],
        "unmatched_detector": [det[j] for j in range(len(det)) if j not in matched_det],
        "direction_disagreements": [{"silver": sil[i], "detector": det[j]} for i, j in mt if sil[i]["dir"] != det[j]["dir"]],
    }
    metrics["gates"] = {g: (not math.isnan(v)) and v >= GATES[g] for g, v in (
        ("G1_recall", recall), ("G2_precision", precision), ("G3_direction", direction_accuracy),
        ("G4_crossed_marking", crossed_marking_accuracy))}
    spot = review / "user_spotcheck.json"
    if spot.is_file():
        metrics["user_spotcheck"] = {k: v for k, v in json.loads(spot.read_text(encoding="utf-8")).items() if k != "answers"}
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--review", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    metrics = score(args.run, args.review)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    keys = ("recall", "precision", "direction_accuracy", "crossed_marking_accuracy", "n_silver_lane_changes",
            "n_detector_lane_changes", "n_matched", "n_time_matched_any_direction", "n_direction_correct",
            "n_marking_scored", "n_marking_correct", "n_marking_detector_unknown", "random_windows_none",
            "random_false_alarms", "random_false_alarms_per_hour", "window_label_counts", "n_unsure_windows", "gates")
    print(json.dumps({k: metrics[k] for k in keys}, indent=1))
    print("missed_silver", len(metrics["missed_silver"]), "unmatched_detector", len(metrics["unmatched_detector"]),
          "direction_disagreements", len(metrics["direction_disagreements"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
