"""Final report of phone_vs_teacher_v1: gathers every eval json and writes one json, one markdown and one chart.

Registered protocol: docs/reports/app/phone_vs_teacher_v1.json (never edited here). Inputs (all read, none is produced here):
  <eval-root>/bdd_layer_a/{teacher_vs_gt,phone_vs_gt,phone_vs_teacher}.json   object, BDD val, layer A
  <eval-root>/kitti_layer_a.json                                              range, KITTI Tracking replay, layer A
  <eval-root>/lane_layer_a.json                                               lane, CULane VAL student vs teacher, layer A
  <eval-root>/a73/<run>/{object,range_app,range_v2m,g3_frame}.json            layer B, one folder per run (main<variant>_r<round>)
  docs/reports/app/{app_fps_v1,app_test_v1,group_d_v1,depth_ttc_parity_v1}.json   existing parity numbers (quantization + runtime)
  <runs-root>/<run>/run.json                                                  settings.model_sha256.detector of every a73 run
  <eval-root>/bdd_layer_a/{phone_images,bdd_val_gt,teacher_pseudo_gt_c05}.json   per-image boxes, read only for the Spearman check
  --kitti-replay-json, --kitti-runs, --dtt                                    per-object KITTI rows, read only for the Spearman check
The other big files (teacher.json, range_ref.json, teacher_images.json, g3_ref_cache.json) are never opened.
A missing, unreadable or null input makes its cell "not measured" with the reason. No number is estimated or filled in.

Output: the report json (indent 1, "params" block, every number a cell with its source json path), the markdown report and one chart
(fidelity vs accuracy per part, 95% CI error bars). Sections: protocol and teachers, layer A, layer B (per run and mean per variant),
fidelity validity (Spearman), gates (PASS / FAIL / not evaluable), error split with the protocol's fine_tune_rule.

Object gate on A73: the candidates are the variants whose detector sha256 (run.json settings.model_sha256.detector) differs from the
app default's. Variants that share the default's detector differ only in the detector schedule: their object fidelity is listed as
descriptive and is not gated. When there is no candidate the gate reads "not evaluable: no detector candidate on A73 yet (all runs use D-b)".

Spearman check of fidelity vs accuracy, one pair of numbers per unit (rho, number of units and verdict are written; rho < 0.5 means the
fidelity is descriptive only and the gates of that part are not evaluable):
  object  unit = 200 consecutive images of BDD val (order of bdd_val_gt.json): mAP50 of the phone replica vs the teacher pseudo-GT
          (fidelity) and vs the GT (accuracy), computed here from the per-image outputs;
  lane    unit = 200 consecutive CULane VAL images: needs per-image agree and per-image student F1; lane_layer_a.json holds neither, so
          the part says why it is not computable;
  range   unit = one KITTI Tracking sequence: AbsRel of range=app vs FUc (fidelity) and vs GT (accuracy), recomputed from the per-object
          rows with the functions of kitti_layer_a.py (needs pandas and the dtt checkout; otherwise the reason is written).
Fallback for a part without computed units: a "per_segment" object {id: value} next to the set-level numbers of the labeled-set json.

Run from any folder with the Windows venv that has numpy + matplotlib (matplotlib 3.11 is installed there; if it is ever missing use
<lane phone venv> instead; `--no-png` skips the chart and needs numpy only). The KITTI per-sequence part also needs pandas
and the dtt checkout, so run it where kitti_layer_a.py ran:

  <dtt venv>\\python.exe scripts/eval/phone_vs_teacher_report.py --eval-root <ADAS_EVAL_ROOT> \\
      --runs-root <ADAS_TEST_DATA>/runs/main/P --kitti-runs <ADAS_TEST_DATA>/runs/B --dtt "<ADAS_PROJECT_ROOT>/Distance_TTC_v2" \\
      --out-json docs/reports/app/phone_vs_teacher_v1_report.json --out-md docs/reports/app/phone_vs_teacher_v1.md \\
      --out-png docs/reports/app/phone_vs_teacher_v1.png

Exit codes: 0 done; 2 the protocol json is missing or unreadable. A one-line JSON summary is printed.
Pure functions (numpy only, tested in tests/eval/test_phone_vs_teacher_report.py): gate_min_margin, gate_max_ratio, combine_verdicts,
apply_validity, largest_gap, worst_cell_gap, signed_loss, spearman, segment_bootstrap_ci, mean_cell, g3_cell,
select_detector_candidates, object_chunk_values, per_unit_abs_rel, validity_from_maps and the build_* functions.
"""

import os
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_vs_teacher_object as po  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle")
HEIGHT_BINS = ("<32", "32-96", ">96")
RANGE_BINS = ("0-15", "15-30", "30-50", ">50")
BOOT_N = 2000
BOOT_SEED = 17
SEG_MS = 60000
RHO_MIN = 0.5
OBJECT_MARGIN = 0.02
LANE_MARGIN = 0.05
RANGE_RATIO = 1.10
MIN_CELL_N = 30
BDD_CHUNK = 200
DEFAULT_DETECTOR_NAME = "D-b"
DEFAULT_RUNS_ROOT = os.path.join(os.environ.get("ADAS_TEST_DATA", "local_data/adastest_data"), "runs/main/P")
DEFAULT_KITTI_RUNS = os.path.join(os.environ.get("ADAS_TEST_DATA", "local_data/adastest_data"), "runs/B")
DEFAULT_DTT = os.path.join(os.environ.get("ADAS_PROJECT_ROOT", "local_data/project"), "Distance_TTC_v2")
EPS = 1e-9
DEFAULT_VARIANT = "F0L"
STUDENT_VARIANT = "F12L"
PASS, FAIL, NA = "PASS", "FAIL", "not evaluable"
NOT_MEASURED = "not measured"
RUN_RE = re.compile(r"^main(?P<variant>[A-Za-z0-9]+)_r(?P<round>\d+)$")
COMPONENTS = ("capacity", "quantization_runtime", "a73_domain", "class_distance")
ACTIONS = {
    "capacity": "distill / larger model",
    "quantization_runtime": "fp16 / QAT",
    "a73_domain": "fine-tune on A73 with teacher pseudo-labels plus a small hand-reviewed set",
    "class_distance": "oversampling",
}
GATE_FALLBACK = {
    "object": "fidelity mAP50 vs teacher of a candidate >= that of the app default - 0.02 (A73 and BDD val)",
    "lane": "amendment_3 of app_fps_protocol_v1 (G3_frame vs F0L - 0.05)",
    "range": "AbsRel vs teacher of a candidate <= that of the app default x 1.10",
}
PARTS = ("object", "lane", "range")
PART_METRIC = {"object": "mAP50 (higher is better)", "lane": "G3_frame agree rate (higher is better)",
               "range": "AbsRel (lower is better)"}
HIGHER_IS_BETTER = {"object": True, "lane": True, "range": False}


# ---------------------------------------------------------------- small helpers

def num(x):
    """float or None (bool, strings, NaN, inf and None give None)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def dig(obj, *keys):
    """obj[k1][k2]... or None when a key is absent or a level is not a dict."""
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
        else:
            return None
    return obj


def ci_pair(x):
    if isinstance(x, (list, tuple)) and len(x) == 2:
        lo, hi = num(x[0]), num(x[1])
        if lo is not None and hi is not None:
            return [lo, hi]
    return None


def find_key(obj, key):
    """First value stored under `key` anywhere in a nested dict / list (depth first), else None."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def display_path(p):
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return p.as_posix()


def load_json(path):
    """{"path", "data", "reason"}: data is the parsed json, or None with the reason."""
    p = Path(path)
    out = {"path": display_path(p), "data": None, "reason": None}
    if not p.is_file():
        out["reason"] = "file not found: " + out["path"]
        return out
    try:
        out["data"] = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        out["reason"] = "unreadable json (" + type(e).__name__ + "): " + out["path"]
    return out


# ---------------------------------------------------------------- cells

def missing(reason, sources=None):
    return {"value": None, "ci95": None, "status": NOT_MEASURED, "reason": reason, "sources": list(sources or [])}


def cell(value, sources, ci=None, **extra):
    v = num(value)
    if v is None:
        return missing("value absent or null", sources)
    c = {"value": v, "ci95": ci_pair(ci), "status": "measured", "reason": None, "sources": list(sources)}
    c.update(extra)
    return c


def src_cell(src, *keys, ci_keys=None):
    """Cell for src["data"][keys...] with the CI read from ci_keys; "not measured" + reason when the file or the key is absent."""
    if src["data"] is None:
        return missing(src["reason"], [src["path"]])
    v = num(dig(src["data"], *keys))
    if v is None:
        return missing("key " + "/".join(str(k) for k in keys) + " is absent or null", [src["path"]])
    ci = dig(src["data"], *ci_keys) if ci_keys else None
    return cell(v, [src["path"]], ci=ci)


def range_cell(src):
    """AbsRel cell of an A73 range json; the reason names the cause when no matched box has a valid range."""
    c = src_cell(src, "abs_rel", ci_keys=("abs_rel_ci95",))
    d = src["data"]
    if c["value"] is None and isinstance(d, dict):
        m, b = num(d.get("matched_without_valid_range")), num(d.get("boxes_matched"))
        if m is not None and b is not None and b > 0 and m == b:
            c["reason"] = ("no matched box has a valid range in the phone column (matched_without_valid_range = %d of boxes_matched = %d)"
                           % (int(m), int(b)))
    return c


def mean_cell(cells):
    """Mean of the measured cells. CI = mean of the per-run CI95 bounds (not a pooled CI). Nothing measured -> not measured."""
    sources = []
    for c in cells:
        for p in c.get("sources") or []:
            if p not in sources:
                sources.append(p)
    ok = [c for c in cells if c.get("value") is not None]
    if not ok:
        reasons = []
        for c in cells:
            r = c.get("reason")
            if r and r not in reasons:
                reasons.append(r)
        out = missing("; ".join(reasons[:2]) or "no runs", sources)
        out.update({"n": 0, "n_total": len(cells)})
        return out
    cis = [c["ci95"] for c in ok if c.get("ci95")]
    ci = [float(np.mean([x[0] for x in cis])), float(np.mean([x[1] for x in cis]))] if len(cis) == len(ok) else None
    return {"value": float(np.mean([c["value"] for c in ok])), "ci95": ci, "status": "measured", "reason": None, "sources": sources,
            "n": len(ok), "n_total": len(cells), "ci_note": "mean of per-run CI95 bounds, not a pooled CI"}


def fmt(c, digits=4):
    if c is None or c.get("value") is None:
        return "not measured (%s)" % ((c or {}).get("reason") or "input missing")
    s = "%.*f" % (digits, c["value"])
    ci = c.get("ci95")
    if ci:
        s += " [%.*f, %.*f]" % (digits, ci[0], digits, ci[1])
    return s


def fmt_num(v, digits=4):
    return "n/a" if v is None else "%.*f" % (digits, v)


def short_sources(cells):
    paths = []
    for c in cells:
        for p in (c or {}).get("sources") or []:
            if p not in paths:
                paths.append(p)
    groups = {}
    for p in paths:
        d, _, n = p.rpartition("/")
        groups.setdefault(d, []).append(n)
    parts = []
    for d, names in groups.items():
        pre = d + "/" if d else ""
        parts.append(pre + names[0] if len(names) == 1 else pre + "{" + ",".join(names) + "}")
    return "; ".join(parts) if parts else "n/a"


def union_sources(*cells):
    out = []
    for c in cells:
        for p in (c or {}).get("sources") or []:
            if p not in out:
                out.append(p)
    return out


# ---------------------------------------------------------------- statistics

def segment_bootstrap_ci(seg_ids, flags, n_boot=BOOT_N, seed=BOOT_SEED):
    """95% percentile CI of pooled mean(flags) resampling whole segments (2000, seed 17). None when there is no flag."""
    flags = np.asarray(flags, dtype=float)
    if flags.size == 0:
        return None
    uniq, inv = np.unique(np.asarray(seg_ids), return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    k = len(uniq)
    s = np.bincount(inv, weights=flags, minlength=k)
    c = np.bincount(inv, minlength=k).astype(float)
    idx = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    ratios = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [float(lo), float(hi)]


def rankdata(a):
    """Ranks starting at 1, ties get the average rank."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rho, None for fewer than 3 pairs or a constant series."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def validity_status(rho, threshold=RHO_MIN):
    """valid (rho >= threshold) / descriptive only (rho < threshold) / not computable."""
    if rho is None:
        return "not computable"
    return "valid" if rho >= threshold else "descriptive only"


def paired_values(fid_map, acc_map):
    """(ids, fidelity values, accuracy values) over the ids present with a finite number in both maps, sorted by id."""
    ids, xs, ys = [], [], []
    for k in sorted(set(fid_map) & set(acc_map), key=str):
        a, b = num(fid_map[k]), num(acc_map[k])
        if a is not None and b is not None:
            ids.append(k)
            xs.append(a)
            ys.append(b)
    return ids, xs, ys


def object_chunk_values(order, pred_by_path, fid_gt_by_path, acc_gt_by_path, size=BDD_CHUNK):
    """({chunk id: fidelity mAP50}, {chunk id: accuracy mAP50}) over consecutive chunks of `size` images of `order`.

    Boxes are dicts {cls, conf, x1, y1, x2, y2} already mapped to the 7 classes. Fidelity scores the prediction against the teacher
    pseudo-GT, accuracy against the GT, with the summarize() of phone_vs_teacher_object.py (a chunk's mAP50 averages the classes that
    have ground truth in that chunk; None when it has none). The last chunk may hold fewer than `size` images. Chunk ids are "0000", ...
    """
    if size < 1:
        raise ValueError("size must be >= 1")
    fid, acc = {}, {}
    for k in range(0, len(order), size):
        paths = order[k:k + size]
        pred = [pred_by_path[p] for p in paths]
        cid = "%04d" % (k // size)
        fid[cid] = po.summarize(pred, [fid_gt_by_path[p] for p in paths], po.CLASSES, po.CONF_OP)["mAP50"]
        acc[cid] = po.summarize(pred, [acc_gt_by_path[p] for p in paths], po.CLASSES, po.CONF_OP)["mAP50"]
    return fid, acc


def per_unit_abs_rel(pairs, units):
    """{unit: mean |p - r| / r} of (phone range, reference range) pairs; units[i] is the unit (KITTI sequence) of pairs[i]."""
    pairs, units = list(pairs), list(units)
    if len(pairs) != len(units):
        raise ValueError("%d pairs vs %d unit ids" % (len(pairs), len(units)))
    acc = {}
    for (p, r), u in zip(pairs, units):
        if r > 0:
            acc.setdefault(u, []).append(abs(p - r) / r)
    return {u: float(np.mean(v)) for u, v in sorted(acc.items(), key=lambda kv: str(kv[0]))}


def select_detector_candidates(shas, default_variant, default_name=DEFAULT_DETECTOR_NAME):
    """(candidates, reason): the variants whose detector sha256 differs from the app default's.

    shas = {variant: sha256 or None} (None = unknown: no run.json, no key, or the runs of the variant disagree). A variant with an unknown
    sha256 is never a candidate. reason is None when there is at least one candidate, else the wording of the "not evaluable" gate.
    """
    d = shas.get(default_variant)
    if d is None:
        return [], ("not evaluable: the detector sha256 of the app default %s is unknown, so no detector candidate can be named"
                    % default_variant)
    cands = [v for v, s in shas.items() if v != default_variant and s is not None and s != d]
    if cands:
        return sorted(cands), None
    unknown = sorted(v for v, s in shas.items() if s is None and v != default_variant)
    reason = "not evaluable: no detector candidate on A73 yet (all runs use %s)" % default_name
    if unknown:
        reason = ("not evaluable: no detector candidate on A73 yet (all runs with a known detector sha256 use %s; "
                  "sha256 unknown for %s)" % (default_name, ", ".join(unknown)))
    return [], reason


# ---------------------------------------------------------------- gates and gaps (pure)

def gate_min_margin(candidate, default, margin):
    """candidate >= default - margin (higher is better). Missing value -> not evaluable."""
    if candidate is None or default is None:
        return NA
    return PASS if candidate >= default - margin - EPS else FAIL


def gate_max_ratio(candidate, default, ratio):
    """candidate <= default * ratio (lower is better). Missing value -> not evaluable."""
    if candidate is None or default is None:
        return NA
    return PASS if candidate <= default * ratio + EPS else FAIL


def combine_verdicts(verdicts):
    """FAIL if any FAIL, else not evaluable if any (or none), else PASS."""
    verdicts = list(verdicts)
    if FAIL in verdicts:
        return FAIL
    if not verdicts or NA in verdicts:
        return NA
    return PASS


def apply_validity(verdict, status):
    """Protocol: rho < 0.5 -> fidelity is descriptive only, no gate."""
    return NA if status == "descriptive only" else verdict


def signed_loss(labeled, a73, higher_is_better):
    """Loss from the labeled set to A73 in the metric's own units (positive = worse on A73). None when a value is missing."""
    if labeled is None or a73 is None:
        return None
    return labeled - a73 if higher_is_better else a73 - labeled


def worst_cell_gap(values, ns, overall, higher_is_better, min_n=MIN_CELL_N):
    """(name, gap) of the worst cell (class or distance bin) against the overall value; cells with n < min_n or no value are skipped."""
    if overall is None:
        return None, None
    best = (None, None)
    for name, v in values.items():
        n = ns.get(name)
        if v is None or n is None or n < min_n:
            continue
        g = overall - v if higher_is_better else v - overall
        if best[1] is None or g > best[1]:
            best = (name, g)
    return best


def largest_gap(gaps):
    """Protocol fine_tune_rule: the largest positive gap names the action. Missing or non-positive gaps are skipped; ties keep the first."""
    best = None
    for name, v in gaps.items():
        v = num(v)
        if v is None or v <= 0:
            continue
        if best is None or v > best[1]:
            best = (name, v)
    if best is None:
        return {"name": None, "value": None, "action": None}
    return {"name": best[0], "value": best[1], "action": ACTIONS.get(best[0])}


def order_variants(names, default):
    return sorted(set(names), key=lambda v: (v != default, v))


# ---------------------------------------------------------------- gather

def gather(eval_root, protocol, app_fps, app_test, group_d, depth_parity, runs_root=None):
    root = Path(eval_root)
    raw = {
        "protocol": load_json(protocol),
        "bdd": {k: load_json(root / "bdd_layer_a" / (k + ".json")) for k in ("teacher_vs_gt", "phone_vs_gt", "phone_vs_teacher")},
        "kitti": load_json(root / "kitti_layer_a.json"),
        "lane": load_json(root / "lane_layer_a.json"),
        "parity": {"app_fps": load_json(app_fps), "app_test": load_json(app_test), "group_d": load_json(group_d),
                   "depth": load_json(depth_parity)},
        "a73": [],
        "units": {},
    }
    a73 = root / "a73"
    if a73.is_dir():
        for d in sorted(a73.iterdir()):
            m = RUN_RE.match(d.name)
            if not d.is_dir() or not m:
                continue
            raw["a73"].append({
                "name": d.name, "variant": m.group("variant"), "round": int(m.group("round")), "dir": display_path(d),
                "object": load_json(d / "object.json"), "range_app": load_json(d / "range_app.json"),
                "range_v2m": load_json(d / "range_v2m.json"), "g3": load_json(d / "g3_frame.json"),
                "run_json": (load_json(Path(runs_root) / d.name / "run.json") if runs_root else
                             {"path": d.name + "/run.json", "data": None, "reason": "no --runs-root given"}),
            })
    raw["a73"].sort(key=lambda r: (r["variant"], r["round"]))
    return raw


# ---------------------------------------------------------------- gather: per-unit values for the Spearman check

def _unit_result(fid, acc, unit, reason, sources):
    return {"fid": fid, "acc": acc, "unit": unit, "reason": reason, "sources": list(sources)}


def read_images_by_path(path):
    """({path: mapped boxes}, [paths in file order]) of a teacher_cache.py images json; classes outside the 7 are dropped."""
    data = po.load_json(path)
    unmapped = Counter()
    by_path, order = {}, []
    for im in data["images"]:
        by_path[im["path"]] = po.map_boxes(im["boxes"], unmapped)
        order.append(im["path"])
    return by_path, order


def gather_object_units(eval_root, size=BDD_CHUNK):
    """Per 200-image chunk of BDD val: phone replica mAP50 vs teacher pseudo-GT (fidelity) and vs GT (accuracy)."""
    unit = "%d-image chunk of BDD val (order of bdd_val_gt.json)" % size
    d = Path(eval_root) / "bdd_layer_a"
    files = {"phone": d / "phone_images.json", "gt": d / "bdd_val_gt.json", "pseudo": d / "teacher_pseudo_gt_c05.json"}
    sources = [display_path(p) for p in files.values()]
    absent = [display_path(p) for p in files.values() if not p.is_file()]
    if absent:
        return _unit_result(None, None, unit, "per-image file not found: " + ", ".join(absent), sources)
    try:
        phone, _ = read_images_by_path(files["phone"])
        gt, order = read_images_by_path(files["gt"])
        pseudo, _ = read_images_by_path(files["pseudo"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return _unit_result(None, None, unit, "per-image file unreadable (%s: %s)" % (type(e).__name__, e), sources)
    lacking = [p for p in order if p not in phone or p not in pseudo]
    if lacking:
        return _unit_result(None, None, unit, "%d GT images have no entry in phone_images.json or teacher_pseudo_gt_c05.json, e.g. %s"
                            % (len(lacking), lacking[:2]), sources)
    fid, acc = object_chunk_values(order, phone, pseudo, gt, size)
    return _unit_result(fid, acc, unit, None, sources)


def gather_lane_units(lane_src):
    """The lane part of the Spearman check needs per-image agree and per-image student F1 on CULane VAL; neither is in the inputs."""
    unit = "200-image chunk of CULane VAL"
    why = []
    if lane_src["data"] is None:
        why.append("agree: %s (lane_layer_a.json is not measured yet)" % lane_src["reason"])
    else:
        why.append("agree: %s holds set-level numbers only (scripts/eval/lane_layer_a.py writes no per-image rows)" % lane_src["path"])
    why.append("accuracy: no per-image student F1 vs GT of CULane VAL is among the gathered inputs, so no chunk has both numbers")
    return _unit_result(None, None, unit, "per 200-image chunk is not computable. " + "; ".join(why), [lane_src["path"]])


def gather_range_units(replay_json, runs_dir, dtt_root):
    """Per KITTI sequence: AbsRel of range=app vs FUc (fidelity) and vs GT (accuracy), from the per-object rows of kitti_layer_a.py."""
    unit = "KITTI Tracking sequence"
    srcs = [display_path(replay_json), Path(runs_dir).as_posix()]
    try:
        import kitti_layer_a as kla  # needs numpy only; load_rows below needs pandas and dtt
        replay = kla.load_json(replay_json)
        found = kla.find_runs(kla.range_runs(replay), runs_dir)
        sel = {r: found[r] for r in ("app", "fuc")}
        bad = ["%s: %s" % (r, ("no tracks.csv found under %s" % runs_dir) if not i["runs"] else "missing " + ", ".join(i["missing"]))
               for r, i in sel.items() if not i["runs"] or i["missing"]]
        if bad:
            return _unit_result(None, None, unit, "per-sequence AbsRel needs the range=app and range=fuc KITTI runs; " + "; ".join(bad), srcs)
        rows = kla.load_rows(sel, replay, dtt_root)
        gt_pairs, gt_seq = kla.gt_pairs(rows["app"])
        fuc_pairs, fuc_seq = kla.fuc_pairs(rows["app"], rows["fuc"])
    except Exception as e:  # noqa: BLE001  pandas / dtt / a missing file: any failure of the heavy loaders becomes the reason
        return _unit_result(None, None, unit, "per-sequence AbsRel not computed (%s: %s)" % (type(e).__name__, e), srcs)
    return _unit_result(per_unit_abs_rel(fuc_pairs, fuc_seq), per_unit_abs_rel(gt_pairs, gt_seq), unit, None, srcs)


def gather_units(raw, eval_root, chunk, kitti_replay, kitti_runs, dtt):
    return {"object": gather_object_units(eval_root, chunk), "lane": gather_lane_units(raw["lane"]),
            "range": gather_range_units(kitti_replay, kitti_runs, dtt)}


# ---------------------------------------------------------------- build: layer A

def g3_cell(src):
    """Agree-rate cell of one a73/<run>/g3_frame.json; CI = 60 s segment bootstrap of the per-frame rows (video_ms // 60000)."""
    if src["data"] is None:
        return missing(src["reason"], [src["path"]])
    d = src["data"]
    rate = num(d.get("agree_rate")) if isinstance(d, dict) else None
    rows = d.get("rows") if isinstance(d, dict) else None
    seg, flags = [], []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or "left" not in r or "right" not in r:
            continue
        t = num(r.get("video_ms"))
        if t is None:
            continue
        seg.append(int(t // SEG_MS))
        flags.append(1.0 if (r["left"] and r["right"]) else 0.0)
    ci = segment_bootstrap_ci(seg, flags) if flags else None
    if rate is None and flags:
        rate = float(np.mean(flags))
    if rate is None:
        return missing("key agree_rate is absent or null and no usable rows", [src["path"]])
    return cell(rate, [src["path"]], ci=ci, n=num(d.get("n")) if isinstance(d, dict) else None)


def build_layer_a(raw):
    obj = {}
    labels = {"teacher_vs_gt": "teacher vs GT (accuracy)", "phone_vs_gt": "phone replica vs GT (accuracy)",
              "phone_vs_teacher": "phone replica vs teacher pseudo-GT, conf >= 0.5 (fidelity)"}
    for key, label in labels.items():
        s = raw["bdd"][key]
        obj[key] = {
            "label": label,
            "mAP50": src_cell(s, "summary", "mAP50", ci_keys=("mAP50_ci95",)),
            "P_all": src_cell(s, "summary", "P_all"), "R_all": src_cell(s, "summary", "R_all"),
            "images_used": src_cell(s, "images_used"),
            "AP50": {c: src_cell(s, "summary", "AP50", c) for c in CLASSES},
            "n_gt": {c: src_cell(s, "summary", "n_gt", c) for c in CLASSES},
            "height_recall": {b: src_cell(s, "summary", "height_bins", b, "recall") for b in HEIGHT_BINS},
            "height_n_gt": {b: src_cell(s, "summary", "height_bins", b, "n_gt") for b in HEIGHT_BINS},
        }
    ls = raw["lane"]
    lane = {"student_vs_teacher": {
        "agree_rate": src_cell(ls, "agree_rate", ci_keys=("ci95", "agree_rate")),
        "left_rate": src_cell(ls, "left_rate", ci_keys=("ci95", "left_rate")),
        "right_rate": src_cell(ls, "right_rate", ci_keys=("ci95", "right_rate")),
        "n": src_cell(ls, "n")}}
    ks = raw["kitti"]
    rng = {}
    for r in ("app", "v2m", "fuc"):
        entry = {}
        for ref in ("vs_gt", "vs_fuc"):
            entry[ref] = {
                "abs_rel": src_cell(ks, "ranges", r, ref, "abs_rel", ci_keys=("ranges", r, ref, "abs_rel_ci95")),
                "n": src_cell(ks, "ranges", r, ref, "n"),
                "bins": {b: src_cell(ks, "ranges", r, ref, "bins", b, "abs_rel") for b in RANGE_BINS},
                "bin_n": {b: src_cell(ks, "ranges", r, ref, "bins", b, "n") for b in RANGE_BINS},
            }
        rng[r] = entry
    return {"object": obj, "lane": lane, "range": rng}


# ---------------------------------------------------------------- build: layer B

def run_detector_sha(run):
    """(sha256 or None, reason or None) of the detector of one a73 run, from its run.json settings.model_sha256.detector."""
    src = run.get("run_json")
    if not src:
        return None, "run.json not gathered"
    if src["data"] is None:
        return None, src["reason"]
    sha = dig(src["data"], "settings", "model_sha256", "detector")
    if not isinstance(sha, str) or not sha:
        return None, "key settings/model_sha256/detector is absent or null in " + src["path"]
    return sha.lower(), None


def variant_detectors(raw_runs, variants):
    """{variant: {"sha256": sha or None, "shas": [distinct shas], "reason": why unknown or None, "sources": [run.json paths]}}.

    A variant whose runs disagree on the sha256, or any of whose runs has none, has sha256 None.
    """
    out = {}
    for v in variants:
        rs = [r for r in raw_runs if r["variant"] == v]
        shas, reasons, sources = [], [], []
        for r in rs:
            s, why = run_detector_sha(r)
            if (r.get("run_json") or {}).get("path"):
                sources.append(r["run_json"]["path"])
            if s is None:
                reasons.append(why)
            elif s not in shas:
                shas.append(s)
        sha, reason = None, None
        if reasons:
            reason = "; ".join(sorted(set(x for x in reasons if x))[:2]) or "unknown"
        elif len(shas) > 1:
            reason = "the runs of the variant use different detectors: " + ", ".join(x[:12] for x in shas)
        elif shas:
            sha = shas[0]
        out[v] = {"sha256": sha, "shas": shas, "reason": reason, "sources": sources}
    return out


def build_layer_b(raw_runs, default_variant):
    runs = []
    for r in raw_runs:
        runs.append({
            "name": r["name"], "variant": r["variant"], "round": r["round"], "dir": r["dir"],
            "object_map50": src_cell(r["object"], "summary", "mAP50", ci_keys=("mAP50_ci95",)),
            "object_P": src_cell(r["object"], "summary", "P_all"), "object_R": src_cell(r["object"], "summary", "R_all"),
            "lane_agree": g3_cell(r["g3"]),
            "range_app": range_cell(r["range_app"]), "range_v2m": range_cell(r["range_v2m"]),
        })
    keys = ("object_map50", "object_P", "object_R", "lane_agree", "range_app", "range_v2m")
    variants = {}
    for v in order_variants([x["variant"] for x in runs], default_variant):
        rs = [x for x in runs if x["variant"] == v]
        variants[v] = {"n_runs": len(rs), "runs": [x["name"] for x in rs]}
        for k in keys:
            variants[v][k] = mean_cell([x[k] for x in rs])
    return {"runs": runs, "variants": variants, "all_runs": {k: mean_cell([x[k] for x in runs]) for k in keys},
            "detectors": variant_detectors(raw_runs, list(variants))}


def vcell(layer_b, variant, key):
    v = layer_b["variants"].get(variant)
    return v[key] if v else missing("no run of variant %s under a73/" % variant)


def build_breakdown(raw_runs, variant):
    """A73 per class / height bin / distance bin, mean over the runs of one variant (the app default)."""
    rs = [r for r in raw_runs if r["variant"] == variant]
    cls = {c: {"AP50": mean_cell([src_cell(r["object"], "summary", "AP50", c) for r in rs]),
               "n_gt": mean_cell([src_cell(r["object"], "summary", "n_gt", c) for r in rs])} for c in CLASSES}
    hb = {b: {"recall": mean_cell([src_cell(r["object"], "summary", "height_bins", b, "recall") for r in rs]),
              "n_gt": mean_cell([src_cell(r["object"], "summary", "height_bins", b, "n_gt") for r in rs])} for b in HEIGHT_BINS}
    rb = {b: {"app": mean_cell([src_cell(r["range_app"], "bins", b, "abs_rel") for r in rs]),
              "v2m": mean_cell([src_cell(r["range_v2m"], "bins", b, "abs_rel") for r in rs]),
              "n": mean_cell([src_cell(r["range_app"], "bins", b, "n") for r in rs])} for b in RANGE_BINS}
    return {"variant": variant, "n_runs": len(rs), "object_class": cls, "object_height": hb, "range_bin": rb}


# ---------------------------------------------------------------- build: fidelity validity

def validity_from_maps(fid_map, acc_map, unit, sources):
    """Spearman entry from two {unit id: value} maps: status, rho, n_segments (units with both values), the unit and the reason."""
    entry = {"status": "not computable", "rho": None, "n_segments": 0, "unit": unit, "reason": None, "verdict": None,
             "sources": list(sources)}
    ids, xs, ys = paired_values(fid_map, acc_map)
    entry["n_segments"] = len(ids)
    rho = spearman(xs, ys)
    if len(ids) < 3:
        entry["reason"] = "only %d units (%s) with both values (need 3)" % (len(ids), unit)
    elif rho is None:
        entry["reason"] = "a series is constant, rho undefined"
    else:
        entry["rho"] = rho
        entry["status"] = validity_status(rho)
        entry["reason"] = None if rho >= RHO_MIN else "rho %.3f < %.1f: fidelity is descriptive only, no gate" % (rho, RHO_MIN)
    entry["verdict"] = {"valid": "valid (rho >= %.1f)" % RHO_MIN,
                        "descriptive only": "descriptive only (rho < %.1f)" % RHO_MIN}.get(entry["status"], "not computable")
    return entry


def not_computable(unit, reason, sources):
    return {"status": "not computable", "rho": None, "n_segments": 0, "unit": unit, "reason": reason, "verdict": "not computable",
            "sources": list(sources)}


def validity_entry(fid_src, fid_keys, acc_src, acc_keys, acc_reason=None):
    """Legacy convention: per-segment maps stored under `fid_keys` / `acc_keys` next to the set-level numbers of two labeled-set jsons."""
    sources = [s["path"] for s in (fid_src, acc_src) if s]
    unit = "segment (per_segment key)"
    if fid_src["data"] is None:
        return not_computable(unit, fid_src["reason"], sources)
    if acc_src is None:
        return not_computable(unit, acc_reason, sources)
    if acc_src["data"] is None:
        return not_computable(unit, acc_src["reason"], sources)
    fm, am = dig(fid_src["data"], *fid_keys), dig(acc_src["data"], *acc_keys)
    if not isinstance(fm, dict) or not isinstance(am, dict):
        return not_computable(unit, "no per-segment values: key %s in %s and key %s in %s are absent; the files hold set-level numbers only"
                              % ("/".join(fid_keys), fid_src["path"], "/".join(acc_keys), acc_src["path"]), sources)
    return validity_from_maps(fm, am, unit, sources)


def combined_validity(units, legacy):
    """Computed per-unit values win; when they are absent the legacy per_segment entry is used, and both reasons are kept if neither works."""
    if units and units.get("fid") is not None and units.get("acc") is not None:
        return validity_from_maps(units["fid"], units["acc"], units["unit"], units["sources"])
    if legacy["status"] != "not computable" or not units:
        return legacy
    out = dict(legacy)
    out["unit"] = units["unit"]
    out["reason"] = "; ".join(x for x in (units.get("reason"), legacy.get("reason")) if x)
    out["sources"] = list(units.get("sources") or []) + [s for s in legacy["sources"] if s not in (units.get("sources") or [])]
    return out


def build_validity(raw):
    b, k, ln = raw["bdd"], raw["kitti"], raw["lane"]
    u = raw.get("units") or {}
    legacy = {
        "object": validity_entry(b["phone_vs_teacher"], ("per_segment",), b["phone_vs_gt"], ("per_segment",)),
        "lane": validity_entry(ln, ("per_segment",), None, None,
                               acc_reason="no per-segment student accuracy vs GT (CULane VAL F1) exists in the gathered inputs"),
        "range": validity_entry(k, ("ranges", "app", "vs_fuc", "per_segment"), k, ("ranges", "app", "vs_gt", "per_segment")),
    }
    return {p: combined_validity(u.get(p), legacy[p]) for p in PARTS}


# ---------------------------------------------------------------- build: gates

def protocol_text(raw, *keys):
    return dig(raw["protocol"]["data"], *keys)


def _gate_row(part, dataset, candidate, cand, default, threshold, verdict, note):
    return {"part": part, "dataset": dataset, "candidate": candidate,
            "candidate_value": cand["value"], "candidate_ci95": cand.get("ci95"),
            "default_value": default["value"], "default_ci95": default.get("ci95"),
            "threshold": threshold, "verdict": verdict, "note": note, "sources": union_sources(cand, default)}


def _finalize(verdict, status):
    v = apply_validity(verdict, status)
    if status == "descriptive only":
        return v, "fidelity is descriptive only (rho < %.1f): no gate" % RHO_MIN
    if status == "not computable":
        return v, "validity not confirmed: Spearman rho is not computable"
    return v, ""


def build_gates(raw, layer_a, layer_b, validity, default_variant, default_detector=DEFAULT_DETECTOR_NAME):
    gates = {}
    cands = [v for v in layer_b["variants"] if v != default_variant]
    # object: candidates are the variants whose detector sha256 differs from the app default's
    shas = {v: e["sha256"] for v, e in layer_b["detectors"].items()}
    det_cands, no_det_reason = select_detector_candidates(shas, default_variant, default_detector)
    status = validity["object"]["status"]
    rows, overall = [], {}
    d_a73 = vcell(layer_b, default_variant, "object_map50")
    d_bdd = layer_a["object"]["phone_vs_teacher"]["mAP50"]
    no_cand = missing("no candidate detector has a BDD val fidelity number; only the app default (yolo11n E5 D-b) was measured")
    bdd_v, bdd_note = _finalize(gate_min_margin(None, d_bdd["value"], OBJECT_MARGIN), status)
    rows.append(_gate_row("object", "BDD val", "any candidate detector", no_cand, d_bdd,
                          None if d_bdd["value"] is None else d_bdd["value"] - OBJECT_MARGIN, bdd_v,
                          no_cand["reason"] + (". " + bdd_note if bdd_note else "")))
    if no_det_reason:
        none_cell = missing("no variant with a detector other than the app default's")
        rows.append(_gate_row("object", "A73", "none", none_cell, d_a73,
                              None if d_a73["value"] is None else d_a73["value"] - OBJECT_MARGIN, NA, no_det_reason))
    for v in det_cands:
        c = vcell(layer_b, v, "object_map50")
        verdict, note = _finalize(gate_min_margin(c["value"], d_a73["value"], OBJECT_MARGIN), status)
        rows.append(_gate_row("object", "A73", v, c, d_a73, None if d_a73["value"] is None else d_a73["value"] - OBJECT_MARGIN, verdict, note))
        overall[v] = combine_verdicts([verdict, bdd_v])
    gates["object"] = {"rule": protocol_text(raw, "gates", "object") or GATE_FALLBACK["object"], "default_variant": default_variant,
                       "candidates": det_cands, "not_evaluable_reason": no_det_reason, "rows": rows, "overall": overall}
    # lane
    status = validity["lane"]["status"]
    rows, overall = [], {}
    d = vcell(layer_b, default_variant, "lane_agree")
    for v in cands:
        c = vcell(layer_b, v, "lane_agree")
        verdict, note = _finalize(gate_min_margin(c["value"], d["value"], LANE_MARGIN), status)
        note = (note + ". " if note else "") + "G3_frame part of amendment_3 only; T10, L3, R1, det_rate, G5 are not computed here"
        rows.append(_gate_row("lane", "A73", v, c, d, None if d["value"] is None else d["value"] - LANE_MARGIN, verdict, note))
        overall[v] = verdict
    gates["lane"] = {"rule": protocol_text(raw, "gates", "lane") or GATE_FALLBACK["lane"], "default_variant": default_variant,
                     "rows": rows, "overall": overall}
    # range: candidate = V2-M, default = app range, both vs the FUc teacher
    status = validity["range"]["status"]
    rows = []
    k_app = layer_a["range"]["app"]["vs_fuc"]["abs_rel"]
    k_v2m = layer_a["range"]["v2m"]["vs_fuc"]["abs_rel"]
    kv, kn = _finalize(gate_max_ratio(k_v2m["value"], k_app["value"], RANGE_RATIO), status)
    rows.append(_gate_row("range", "KITTI Tracking", "v2m", k_v2m, k_app,
                          None if k_app["value"] is None else k_app["value"] * RANGE_RATIO, kv, kn))
    a_app, a_v2m = layer_b["all_runs"]["range_app"], layer_b["all_runs"]["range_v2m"]
    av, an = _finalize(gate_max_ratio(a_v2m["value"], a_app["value"], RANGE_RATIO), status)
    if a_v2m["value"] is None:
        an = (an + ". " if an else "") + (a_v2m.get("reason") or "")
    rows.append(_gate_row("range", "A73 (all runs)", "v2m", a_v2m, a_app,
                          None if a_app["value"] is None else a_app["value"] * RANGE_RATIO, av, an))
    gates["range"] = {"rule": protocol_text(raw, "gates", "range") or GATE_FALLBACK["range"], "default_variant": "app range",
                      "rows": rows, "overall": {"v2m": combine_verdicts([kv, av])}}
    return gates


# ---------------------------------------------------------------- build: error split

def _component(value, how, sources, reason=None, **extra):
    c = {"value": None if value is None else float(value), "status": "measured" if value is not None else NOT_MEASURED,
         "reason": None if value is not None else (reason or "input missing"), "how": how, "sources": list(sources)}
    c.update(extra)
    return c


def _first_reason(*cells):
    for c in cells:
        if c is not None and c.get("value") is None:
            return c.get("reason")
    return None


def _diff_component(minuend, subtrahend, how):
    a, b = minuend.get("value"), subtrahend.get("value")
    v = None if a is None or b is None else a - b
    return _component(v, how, union_sources(minuend, subtrahend), _first_reason(minuend, subtrahend))


def _domain_component(labeled, a73, higher_is_better, how):
    lo, a = labeled.get("value"), a73.get("value")
    loss = signed_loss(lo, a, higher_is_better)
    return _component(loss, how, union_sources(labeled, a73), _first_reason(labeled, a73),
                      signed_a73_minus_labeled=None if lo is None or a is None else a - lo)


def _detector_parity(parity_srcs):
    for s in parity_srcs:
        if s["data"] is None:
            continue
        blk = find_key(s["data"], "detector_parity_dd")
        if isinstance(blk, dict):
            diffs = {d: num(dig(blk, d, "A_map_abs_diff")) for d in ("gpu", "cpu")}
            vals = [x for x in diffs.values() if x is not None]
            if vals:
                return _component(max(vals), "|mAP50 phone - PC replica| on bdd_val330 (parity A), worst of gpu %s / cpu %s delegate"
                                  % (fmt_num(diffs["gpu"]), fmt_num(diffs["cpu"])), [s["path"]])
    return _component(None, "detector parity A (|mAP50 phone - PC replica|)", [s["path"] for s in parity_srcs],
                      "no detector_parity_dd block with A_map_abs_diff in " + ", ".join(s["path"] for s in parity_srcs))


def _lane_parity_text(parity_srcs):
    for s in parity_srcs:
        if s["data"] is None:
            continue
        blk = find_key(s["data"], "lane_parity")
        if isinstance(blk, dict):
            rfs, stu = num(dig(blk, "rfs", "all_lanes_match_rate")), num(dig(blk, "student", "all_lanes_match_rate"))
            if rfs is not None or stu is not None:
                return ("lane G1 parity (CULane val330, strict all_lanes_match_rate): clrnet800_rfs %s, student %s (%s)"
                        % (fmt_num(rfs), fmt_num(stu), s["path"]))
    return "lane G1 parity: no lane_parity block in the parity sources"


def _depth_parity(src):
    if src["data"] is None:
        return _component(None, "range parity phone vs PC replica", [src["path"]], src["reason"])
    worst = [num(dig(r, "worst", "range")) for r in (src["data"].get("runs") or []) if isinstance(r, dict)]
    worst = [w for w in worst if w is not None]
    if not worst:
        return _component(None, "range parity phone vs PC replica", [src["path"]], "no runs[].worst.range in the file")
    tol = num(src["data"].get("tolerance", {}).get("range_rel")) if isinstance(src["data"].get("tolerance"), dict) else None
    return _component(max(worst), "largest relative range difference phone vs PC replica over %d parity runs (range v2m, tolerance %s)"
                      % (len(worst), fmt_num(tol, 3)), [src["path"]])


def _class_distance_component(values, ns, overall, higher_is_better, what, sources):
    name, g = worst_cell_gap(values, ns, overall, higher_is_better)
    if name is None:
        return _component(None, "worst %s vs the overall value" % what, sources,
                          "no %s with n >= %d and a value, or the overall value is missing" % (what, MIN_CELL_N))
    return _component(g, "overall %.4f vs worst %s '%s' (%.4f, n >= %d)" % (overall, what, name, values[name], MIN_CELL_N), sources,
                      worst_cell=name)


def build_error_split(raw, layer_a, layer_b, params):
    dv, sv = params["default_variant"], params["student_variant"]
    ps = [raw["parity"]["app_fps"], raw["parity"]["app_test"], raw["parity"]["group_d"]]
    split = {}
    # object (mAP50)
    lo = layer_a["object"]
    pt = lo["phone_vs_teacher"]
    comp = {
        "capacity": _diff_component(lo["teacher_vs_gt"]["mAP50"], lo["phone_vs_gt"]["mAP50"],
                                    "teacher mAP50 vs GT minus phone replica mAP50 vs GT, BDD val"),
        "quantization_runtime": _detector_parity(ps),
        "a73_domain": _domain_component(pt["mAP50"], vcell(layer_b, dv, "object_map50"), True,
                                        "fidelity mAP50 on BDD val minus fidelity mAP50 on A73 (mean of %s runs); signed A73 - labeled is stored" % dv),
        "class_distance": _class_distance_component({c: pt["AP50"][c]["value"] for c in CLASSES},
                                                    {c: pt["n_gt"][c]["value"] for c in CLASSES}, pt["mAP50"]["value"], True, "class",
                                                    union_sources(pt["mAP50"], *pt["AP50"].values())),
    }
    split["object"] = comp
    # lane (G3_frame agree rate)
    f0 = vcell(layer_b, dv, "lane_agree")
    la = layer_a["lane"]["student_vs_teacher"]["agree_rate"]
    comp = {
        "capacity": _component(None, "student and teacher both vs GT on CULane VAL", [], "student and teacher F1 vs GT on CULane VAL are not in any gathered json"),
        "quantization_runtime": _component(None if f0["value"] is None else 1.0 - f0["value"],
                                           "1 - mean G3_frame agree of %s (CLRNet through the app vs CLRNet on the PC, A73): shortfall from a perfect match, "
                                           "the ceiling for any lane model through the app. %s" % (dv, _lane_parity_text(ps)),
                                           f0["sources"], f0.get("reason")),
        "a73_domain": _domain_component(la, vcell(layer_b, sv, "lane_agree"), True,
                                        "G3_frame agree of the student vs teacher on CULane VAL minus mean agree of %s on A73" % sv),
        "class_distance": _component(None, "per class / distance", [], "no class or distance breakdown exists for the lane part"),
    }
    split["lane"] = comp
    # range (AbsRel vs FUc teacher)
    ra = layer_a["range"]
    comp = {
        "capacity": _diff_component(ra["app"]["vs_gt"]["abs_rel"], ra["fuc"]["vs_gt"]["abs_rel"],
                                    "AbsRel vs GT of range=app minus AbsRel vs GT of the FUc teacher, KITTI Tracking"),
        "quantization_runtime": _depth_parity(raw["parity"]["depth"]),
        "a73_domain": _domain_component(ra["app"]["vs_fuc"]["abs_rel"], vcell(layer_b, dv, "range_app"), False,
                                        "AbsRel vs FUc of range=app on A73 (mean of %s runs) minus on KITTI Tracking" % dv),
        "class_distance": _class_distance_component({b: ra["app"]["vs_fuc"]["bins"][b]["value"] for b in RANGE_BINS},
                                                    {b: ra["app"]["vs_fuc"]["bin_n"][b]["value"] for b in RANGE_BINS},
                                                    ra["app"]["vs_fuc"]["abs_rel"]["value"], False, "distance bin",
                                                    union_sources(ra["app"]["vs_fuc"]["abs_rel"], *ra["app"]["vs_fuc"]["bins"].values())),
    }
    split["range"] = comp
    rule = protocol_text(raw, "error_split", "fine_tune_rule")
    return {p: {"metric": PART_METRIC[p], "components": split[p],
                "largest": largest_gap({k: split[p][k]["value"] for k in COMPONENTS}),
                "fine_tune_rule": rule} for p in PARTS}


# ---------------------------------------------------------------- build: chart points, missing list, report

def chart_points(layer_a, layer_b, default_variant):
    """{part: [{"label", "kind" (accuracy|fidelity), "value", "lo", "hi", "reason"}]}; missing items keep value None and the reason."""
    pts = {p: [] for p in PARTS}

    def add(part, label, kind, c):
        ci = c.get("ci95")
        pts[part].append({"label": label, "kind": kind, "value": c.get("value"), "lo": ci[0] if ci else None,
                          "hi": ci[1] if ci else None, "reason": c.get("reason")})

    o = layer_a["object"]
    add("object", "BDD val: teacher vs GT", "accuracy", o["teacher_vs_gt"]["mAP50"])
    add("object", "BDD val: phone vs GT", "accuracy", o["phone_vs_gt"]["mAP50"])
    add("object", "BDD val: phone vs teacher", "fidelity", o["phone_vs_teacher"]["mAP50"])
    for v in layer_b["variants"]:
        add("object", "A73 %s: phone vs teacher" % v, "fidelity", layer_b["variants"][v]["object_map50"])
    add("lane", "CULane val: student vs GT (F1)", "accuracy", missing("student F1 vs GT is not in the gathered inputs"))
    add("lane", "CULane val: student vs teacher", "fidelity", layer_a["lane"]["student_vs_teacher"]["agree_rate"])
    for v in layer_b["variants"]:
        add("lane", "A73 %s: vs teacher" % v, "fidelity", layer_b["variants"][v]["lane_agree"])
    r = layer_a["range"]
    add("range", "KITTI: app vs GT", "accuracy", r["app"]["vs_gt"]["abs_rel"])
    add("range", "KITTI: v2m vs GT", "accuracy", r["v2m"]["vs_gt"]["abs_rel"])
    add("range", "KITTI: FUc teacher vs GT", "accuracy", r["fuc"]["vs_gt"]["abs_rel"])
    add("range", "KITTI: app vs FUc", "fidelity", r["app"]["vs_fuc"]["abs_rel"])
    add("range", "KITTI: v2m vs FUc", "fidelity", r["v2m"]["vs_fuc"]["abs_rel"])
    for v in layer_b["variants"]:
        add("range", "A73 %s: app vs FUc" % v, "fidelity", layer_b["variants"][v]["range_app"])
    add("range", "A73 all runs: v2m vs FUc", "fidelity", layer_b["all_runs"]["range_v2m"])
    return pts


def collect_not_measured(node, where="", out=None, seen=None):
    """Unique {where, reason, sources} for every cell with status 'not measured' in a nested report."""
    out = [] if out is None else out
    seen = set() if seen is None else seen
    if isinstance(node, dict):
        if node.get("status") == NOT_MEASURED and "reason" in node:
            key = (node.get("reason"), tuple(node.get("sources") or []))
            if key not in seen:
                seen.add(key)
                out.append({"where": where, "reason": node.get("reason"), "sources": list(node.get("sources") or [])})
        else:
            for k, v in node.items():
                collect_not_measured(v, where + "/" + str(k) if where else str(k), out, seen)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            collect_not_measured(v, where + "[" + str(i) + "]", out, seen)
    return out


def build_report(raw, params):
    layer_a = build_layer_a(raw)
    layer_b = build_layer_b(raw["a73"], params["default_variant"])
    breakdown = build_breakdown(raw["a73"], params["default_variant"])
    validity = build_validity(raw)
    gates = build_gates(raw, layer_a, layer_b, validity, params["default_variant"], params.get("default_detector_name", DEFAULT_DETECTOR_NAME))
    split = build_error_split(raw, layer_a, layer_b, params)
    protocol = raw["protocol"]["data"] or {}
    return {
        "params": params,
        "protocol": {"source": raw["protocol"]["path"], "registered_utc": protocol.get("registered_utc"), "status": protocol.get("status"),
                     "caveat": protocol.get("caveat"), "teachers": protocol.get("teachers"), "phone_models": protocol.get("phone_models"),
                     "statistics": protocol.get("statistics"), "fidelity_validity": protocol.get("fidelity_validity"),
                     "gates": protocol.get("gates"), "error_split": protocol.get("error_split")},
        "layer_a": layer_a, "layer_b": layer_b, "breakdown": breakdown, "fidelity_validity": validity, "gates": gates,
        "error_split": split, "chart_points": chart_points(layer_a, layer_b, params["default_variant"]),
        "not_measured": collect_not_measured({"layer_a": layer_a, "layer_b": layer_b, "breakdown": breakdown, "error_split": split}),
    }


# ---------------------------------------------------------------- markdown

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
    return out


def render_md(rep):
    p, la, lb, bd = rep["protocol"], rep["layer_a"], rep["layer_b"], rep["breakdown"]
    prm = rep["params"]
    L = ["# Phone vs teacher v1: report", "",
         "Generated by `scripts/eval/phone_vs_teacher_report.py` from the jsons named in each table. "
         "A cell that says `not measured` has no input; no number is estimated.", "",
         "## 1. Protocol and teachers", "",
         "Protocol: `%s`, registered %s." % (p["source"], p.get("registered_utc") or "n/a"), ""]
    for part, t in (p.get("teachers") or {}).items():
        if isinstance(t, dict):
            L.append("- %s teacher: %s. Labeled: %s. Source: %s." % (part, t.get("model", "n/a"), t.get("labeled", "n/a"),
                                                                   t.get("source") or t.get("scorer") or p["source"]))
            if t.get("sha256"):
                L.append("  sha256 `%s`." % t["sha256"])
            if t.get("note"):
                L.append("  Note: %s." % t["note"])
    L += ["", "Phone models (%s):" % p["source"]]
    for part, t in (p.get("phone_models") or {}).items():
        L.append("- %s: %s" % (part, t))
    L += ["", "Caveat (protocol): %s." % (p.get("caveat") or "n/a"),
          "Statistics (protocol): %s." % (p.get("statistics") or "n/a"),
          "App default variant for layer B: %s. Student lane variant for the domain gap: %s." % (prm["default_variant"], prm["student_variant"]), ""]

    L += ["## 2. Layer A (labeled sets)", "", "### 2.1 Object, BDD val 10,000 images, 7 classes", ""]
    o = la["object"]
    rows = []
    for k in ("teacher_vs_gt", "phone_vs_gt", "phone_vs_teacher"):
        e = o[k]
        rows.append([e["label"], fmt(e["mAP50"]), fmt(e["P_all"]), fmt(e["R_all"]), short_sources([e["mAP50"], e["P_all"], e["R_all"]])])
    L += md_table(["Set", "mAP50 [95% CI]", "P (conf 0.3)", "R (conf 0.3)", "Source"], rows)
    L += ["", "Per class AP50 and ground-truth count (n_gt of the phone-vs-teacher set is the pseudo-GT count):", ""]
    rows = []
    for c in CLASSES:
        cs = [o[k]["AP50"][c] for k in ("teacher_vs_gt", "phone_vs_gt", "phone_vs_teacher")]
        rows.append([c] + [fmt(x) for x in cs] + [fmt(o["teacher_vs_gt"]["n_gt"][c], 0), fmt(o["phone_vs_teacher"]["n_gt"][c], 0),
                                                  short_sources(cs)])
    L += md_table(["Class", "AP50 teacher vs GT", "AP50 phone vs GT", "AP50 phone vs teacher", "n_gt (GT)", "n_gt (pseudo-GT)", "Source"], rows)
    L += ["", "Recall by box height (conf 0.3):", ""]
    rows = []
    for b in HEIGHT_BINS:
        cs = [o[k]["height_recall"][b] for k in ("teacher_vs_gt", "phone_vs_gt", "phone_vs_teacher")]
        rows.append([b + " px"] + [fmt(x) for x in cs] + [fmt(o["teacher_vs_gt"]["height_n_gt"][b], 0), short_sources(cs)])
    L += md_table(["Height", "Recall teacher vs GT", "Recall phone vs GT", "Recall phone vs teacher", "n_gt (GT)", "Source"], rows)

    L += ["", "### 2.2 Lane, CULane VAL, student vs teacher (G3_frame)", ""]
    ls = la["lane"]["student_vs_teacher"]
    L += md_table(["Metric", "Value [95% CI]", "Source"],
                  [["agree rate", fmt(ls["agree_rate"]), short_sources([ls["agree_rate"]])],
                   ["left rate", fmt(ls["left_rate"]), short_sources([ls["left_rate"]])],
                   ["right rate", fmt(ls["right_rate"]), short_sources([ls["right_rate"]])],
                   ["images", fmt(ls["n"], 0), short_sources([ls["n"]])]])
    L += ["", "Teacher and student F1 vs GT on CULane VAL are not in the gathered jsons. The teacher's CULane test F1 (protocol) is not used.", ""]

    L += ["### 2.3 Range, KITTI Tracking replay, 16 sequences, AbsRel (lower is better)", ""]
    r = la["range"]
    rows = []
    for k in ("app", "v2m", "fuc"):
        rows.append([k, fmt(r[k]["vs_gt"]["abs_rel"]), fmt(r[k]["vs_fuc"]["abs_rel"]), fmt(r[k]["vs_fuc"]["n"], 0),
                     short_sources([r[k]["vs_gt"]["abs_rel"], r[k]["vs_fuc"]["abs_rel"]])])
    L += md_table(["Range", "AbsRel vs GT [CI]", "AbsRel vs FUc [CI]", "n pairs vs FUc", "Source"], rows)
    L += ["", "By distance bin (m):", ""]
    rows = []
    for b in RANGE_BINS:
        cs = [r["app"]["vs_gt"]["bins"][b], r["app"]["vs_fuc"]["bins"][b], r["v2m"]["vs_gt"]["bins"][b], r["v2m"]["vs_fuc"]["bins"][b],
              r["fuc"]["vs_gt"]["bins"][b]]
        rows.append([b] + [fmt(x) for x in cs] + [fmt(r["app"]["vs_fuc"]["bin_n"][b], 0), short_sources(cs)])
    L += md_table(["Bin", "app vs GT", "app vs FUc", "v2m vs GT", "v2m vs FUc", "FUc vs GT", "n (app vs FUc)", "Source"], rows)

    L += ["", "## 3. Layer B (A73 clip, 60 s segments, 20 min)", "",
          "Object: phone boxes vs teacher boxes (conf >= 0.5) as pseudo-GT, mAP50. Lane: G3_frame agree rate vs CLRNet on the PC. "
          "Range: AbsRel of the phone range column vs the FUc range on matched teacher boxes. Run CIs: object and range from the "
          "source json (60 s segment bootstrap); lane from the per-frame rows in g3_frame.json (same bootstrap, seed 17).", "",
          "### 3.1 Per run", ""]
    rows = []
    for x in lb["runs"]:
        cs = [x["object_map50"], x["lane_agree"], x["range_app"], x["range_v2m"]]
        rows.append([x["name"], fmt(x["object_map50"]), fmt(x["lane_agree"]), fmt(x["range_app"]), fmt(x["range_v2m"]), short_sources(cs)])
    if not rows:
        rows = [["no run folder found under a73/", "not measured", "not measured", "not measured", "not measured", "n/a"]]
    L += md_table(["Run", "Object mAP50 [CI]", "Lane agree [CI]", "Range AbsRel (range_m) [CI]", "Range AbsRel (v2m_m) [CI]", "Source"], rows)
    L += ["", "### 3.2 Mean per variant", "",
          "Mean of the measured runs. The CI is the mean of the per-run CI bounds, not a pooled CI.", ""]
    rows = []
    for v, e in lb["variants"].items():
        cs = [e["object_map50"], e["lane_agree"], e["range_app"], e["range_v2m"]]
        rows.append([v, e["n_runs"], fmt(e["object_map50"]), fmt(e["lane_agree"]), fmt(e["range_app"]), fmt(e["range_v2m"]),
                     "mean of runs " + ", ".join(e["runs"]) + " (" + short_sources(cs) + ")"])
    if not rows:
        rows = [["none", 0, "not measured", "not measured", "not measured", "not measured", "n/a"]]
    L += md_table(["Variant", "Runs", "Object mAP50 [CI]", "Lane agree [CI]", "Range AbsRel app [CI]", "Range AbsRel v2m [CI]", "Source"], rows)
    dets = lb.get("detectors") or {}
    L += ["", "Detector sha256 per variant (run.json settings.model_sha256.detector): "
          + "; ".join("%s %s" % (v, (e["sha256"] or "unknown (%s)" % e["reason"])[:64]) for v, e in dets.items()) + ".", ""]
    distinct = {e["sha256"] for e in dets.values() if e["sha256"]}
    if len(distinct) == 1 and all(e["sha256"] for e in dets.values()):
        L += ["The object column above is descriptive only. All variants use the same detector (%s, one sha256), so they differ only in the "
              "detector schedule and the column shows the effect of the schedule on fidelity, not a detector candidate. It is not gated." %
              prm.get("default_detector_name", DEFAULT_DETECTOR_NAME), ""]
    else:
        L += ["The object column is descriptive. Only a variant whose detector sha256 differs from the app default's is a detector "
              "candidate for the object gate (section 5.1); variants with the same detector differ only in the detector schedule.", ""]

    L += ["## 4. Fidelity validity", "",
          "Protocol: %s." % (p.get("fidelity_validity") or "n/a"), "",
          "Spearman rho between the fidelity and the accuracy of the same unit. Object: 200-image chunks of BDD val (phone replica mAP50 vs "
          "teacher pseudo-GT and vs GT). Lane: 200-image chunks of CULane VAL. Range: KITTI Tracking sequences (AbsRel of range=app vs FUc "
          "and vs GT). rho < 0.5 means the fidelity is descriptive only and the gates of that part are not evaluable.", ""]
    rows = []
    for part in PARTS:
        v = rep["fidelity_validity"][part]
        rows.append([part, v.get("unit", "n/a"), v["status"], fmt_num(v["rho"], 3), v["n_segments"], v.get("verdict") or "n/a",
                     v["reason"] or "", "; ".join(v["sources"]) or "n/a"])
    L += md_table(["Part", "Unit", "Status", "Spearman rho", "Units (n)", "Verdict", "Reason", "Source"], rows)

    L += ["", "## 5. Gates", "",
          "Verdicts are PASS, FAIL or not evaluable. A gate whose fidelity is descriptive only (rho < 0.5) is not evaluable. "
          "Candidates are the variants other than the app default (object: only variants whose detector sha256 differs from the app "
          "default's; lane: all other variants); for range the candidate is V2-M and the default is range=app.", ""]
    for part in PARTS:
        g = rep["gates"][part]
        L += ["### 5.%d %s" % (PARTS.index(part) + 1, part), "", "Protocol wording: \"%s\"" % g["rule"], ""]
        rows = []
        for x in g["rows"]:
            cv = fmt_num(x["candidate_value"])
            if x["candidate_ci95"]:
                cv += " [%s, %s]" % (fmt_num(x["candidate_ci95"][0]), fmt_num(x["candidate_ci95"][1]))
            rows.append([x["dataset"], x["candidate"], cv, fmt_num(x["default_value"]), fmt_num(x["threshold"]), x["verdict"],
                         x["note"], "; ".join(x["sources"]) or "n/a"])
        if not rows:
            rows = [["n/a", "no candidate variant under a73/", "n/a", "n/a", "n/a", NA, "", "n/a"]]
        L += md_table(["Dataset", "Candidate", "Candidate value", "Default value", "Threshold", "Verdict", "Note", "Source"], rows)
        L += ["", "Overall per candidate: " + (", ".join("%s %s" % (k, v) for k, v in g["overall"].items()) or "none"), ""]
        if g.get("not_evaluable_reason"):
            L += ["Object gate on A73: %s." % g["not_evaluable_reason"],
                  "The per-variant object fidelity in section 3.2 is descriptive: variants with the same detector differ only in the "
                  "detector schedule.", ""]

    rule = (p.get("error_split") or {}).get("fine_tune_rule", "n/a") if isinstance(p.get("error_split"), dict) else "n/a"
    L += ["## 6. Error split", "",
          "Each gap is in the metric of its part; positive means loss. The components are not measured on the same quantity "
          "(capacity compares accuracy vs GT, the others compare fidelity), as the protocol defines them.",
          "Protocol fine_tune_rule: \"%s\"" % rule, ""]
    for part in PARTS:
        e = rep["error_split"][part]
        L += ["### 6.%d %s, %s" % (PARTS.index(part) + 1, part, e["metric"]), ""]
        rows = []
        for k in COMPONENTS:
            c = e["components"][k]
            val = fmt_num(c["value"]) if c["value"] is not None else "not measured (%s)" % c["reason"]
            rows.append([k, val, c["how"], "; ".join(c["sources"]) or "n/a"])
        L += md_table(["Component", "Gap", "How computed", "Source"], rows)
        lg = e["largest"]
        if lg["name"]:
            L += ["", "Largest measured gap: **%s** (%.4f). Action: %s." % (lg["name"], lg["value"], lg["action"]), ""]
        else:
            L += ["", "Largest measured gap: none (no measured positive gap).", ""]
        unm = [k for k in COMPONENTS if e["components"][k]["value"] is None]
        if unm:
            L += ["Not measured, so not in the comparison: " + ", ".join(unm) + ".", ""]

    L += ["### 6.4 Per class and distance breakdown", "",
          "Object per class, AP50 of the phone vs teacher pseudo-GT (BDD val) and on A73 (mean of %s runs, %d runs):" % (bd["variant"], bd["n_runs"]), ""]
    rows = []
    for c in CLASSES:
        a = bd["object_class"][c]
        cs = [o["phone_vs_teacher"]["AP50"][c], a["AP50"]]
        rows.append([c, fmt(o["phone_vs_teacher"]["AP50"][c]), fmt(o["phone_vs_teacher"]["n_gt"][c], 0), fmt(a["AP50"]), fmt(a["n_gt"], 1),
                     short_sources(cs)])
    L += md_table(["Class", "BDD AP50", "BDD n_gt", "A73 AP50", "A73 n_gt (mean per run)", "Source"], rows)
    L += ["", "Object recall by box height (conf 0.3):", ""]
    rows = []
    for b in HEIGHT_BINS:
        a = bd["object_height"][b]
        cs = [o["phone_vs_teacher"]["height_recall"][b], a["recall"]]
        rows.append([b + " px", fmt(o["phone_vs_teacher"]["height_recall"][b]), fmt(a["recall"]), fmt(a["n_gt"], 1), short_sources(cs)])
    L += md_table(["Height", "BDD recall", "A73 recall", "A73 n_gt (mean per run)", "Source"], rows)
    L += ["", "Range AbsRel vs FUc by distance bin (m):", ""]
    rows = []
    for b in RANGE_BINS:
        a = bd["range_bin"][b]
        cs = [r["app"]["vs_fuc"]["bins"][b], r["v2m"]["vs_fuc"]["bins"][b], a["app"], a["v2m"]]
        rows.append([b, fmt(cs[0]), fmt(cs[1]), fmt(cs[2]), fmt(cs[3]), fmt(a["n"], 1), short_sources(cs)])
    L += md_table(["Bin", "KITTI app", "KITTI v2m", "A73 app", "A73 v2m", "A73 n (mean per run)", "Source"], rows)

    L += ["", "## 7. Not measured", "", "Inputs that were absent, unreadable or null (each reason once):", ""]
    if rep["not_measured"]:
        for m in rep["not_measured"]:
            L.append("- %s: %s (%s)" % (m["where"], m["reason"], "; ".join(m["sources"]) or "no source file"))
    else:
        L.append("- none")
    L += ["", "Chart: `%s` (fidelity vs accuracy per part, 95%% CI error bars)." % prm.get("out_png_name", "phone_vs_teacher_v1.png"), ""]
    return "\n".join(L)


# ---------------------------------------------------------------- chart

def draw_chart(points, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"accuracy": "tab:blue", "fidelity": "tab:orange"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, part in zip(axes, PARTS):
        pts = points[part]
        for y, pt in enumerate(pts):
            if pt["value"] is None:
                ax.text(0.02, y, "not measured: " + str(pt["reason"] or "")[:60], transform=ax.get_yaxis_transform(), va="center",
                        fontsize=6.5, color="gray")
                continue
            xerr = None
            if pt["lo"] is not None and pt["hi"] is not None:
                xerr = [[max(pt["value"] - pt["lo"], 0.0)], [max(pt["hi"] - pt["value"], 0.0)]]
            ax.errorbar(pt["value"], y, xerr=xerr, fmt="o", color=colors[pt["kind"]], capsize=3)
        ax.set_yticks(list(range(len(pts))))
        ax.set_yticklabels([pt["label"] for pt in pts], fontsize=7)
        ax.set_ylim(len(pts) - 0.5, -0.5)
        ax.set_title(part)
        ax.set_xlabel(PART_METRIC[part])
        ax.grid(axis="x", alpha=0.3)
    handles = [Line2D([0], [0], marker="o", color=colors["accuracy"], label="accuracy vs GT"),
               Line2D([0], [0], marker="o", color=colors["fidelity"], label="fidelity vs teacher")]
    fig.legend(handles=handles, loc="lower center", ncol=2)
    fig.suptitle("Phone vs teacher v1: fidelity and accuracy per part (bars = 95% CI)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    app = ROOT / "docs" / "reports" / "app"
    ap.add_argument("--eval-root", default=os.environ.get("ADAS_EVAL_ROOT", "local_data/week_runs/eval"), help="folder with bdd_layer_a/, kitti_layer_a.json, lane_layer_a.json, a73/")
    ap.add_argument("--protocol", default=str(app / "phone_vs_teacher_v1.json"))
    ap.add_argument("--app-fps", default=str(app / "app_fps_v1.json"))
    ap.add_argument("--app-test", default=str(app / "app_test_v1.json"))
    ap.add_argument("--group-d", default=str(app / "group_d_v1.json"), help="detector / lane parity numbers (app_fps_v1 and app_test_v1 hold none)")
    ap.add_argument("--depth-parity", default=str(app / "depth_ttc_parity_v1.json"))
    ap.add_argument("--default-variant", default=DEFAULT_VARIANT, help="a73 variant that is the app default (F0 + lane_log)")
    ap.add_argument("--student-variant", default=STUDENT_VARIANT, help="a73 variant used for the lane domain gap")
    ap.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT, help="folder with the phone run folders (<run>/run.json holds the detector sha256)")
    ap.add_argument("--default-detector-name", default=DEFAULT_DETECTOR_NAME, help="name of the app default's detector, used in the wording")
    ap.add_argument("--bdd-chunk", type=int, default=BDD_CHUNK, help="images per chunk of the object Spearman check")
    ap.add_argument("--kitti-replay-json", default=str(app / "kitti_replay_v1.json"), help="replay json of kitti_layer_a.py")
    ap.add_argument("--kitti-runs", default=DEFAULT_KITTI_RUNS, help="folder with the KITTI phone run dirs (R0_*, R2_*)")
    ap.add_argument("--dtt", default=DEFAULT_DTT, help="Distance_TTC_v2 checkout (needed with pandas for the per-sequence KITTI rows)")
    ap.add_argument("--out-json", default=str(app / "phone_vs_teacher_v1_report.json"))
    ap.add_argument("--out-md", default=str(app / "phone_vs_teacher_v1.md"))
    ap.add_argument("--out-png", default=str(app / "phone_vs_teacher_v1.png"))
    ap.add_argument("--no-png", action="store_true", help="skip the chart (numpy only)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    raw = gather(a.eval_root, a.protocol, a.app_fps, a.app_test, a.group_d, a.depth_parity, a.runs_root)
    if raw["protocol"]["data"] is None:
        print(raw["protocol"]["reason"], file=sys.stderr)
        return 2
    raw["units"] = gather_units(raw, a.eval_root, a.bdd_chunk, a.kitti_replay_json, a.kitti_runs, a.dtt)
    params = {"eval_root": Path(a.eval_root).as_posix(), "protocol": raw["protocol"]["path"], "default_variant": a.default_variant,
              "student_variant": a.student_variant, "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED, "segment_ms": SEG_MS,
              "rho_min": RHO_MIN, "object_margin": OBJECT_MARGIN, "lane_margin": LANE_MARGIN, "range_ratio": RANGE_RATIO,
              "min_cell_n": MIN_CELL_N, "parity_sources": [raw["parity"][k]["path"] for k in ("app_fps", "app_test", "group_d", "depth")],
              "runs_root": Path(a.runs_root).as_posix(), "default_detector_name": a.default_detector_name, "bdd_chunk": a.bdd_chunk,
              "kitti_replay_json": display_path(a.kitti_replay_json), "kitti_runs": Path(a.kitti_runs).as_posix(),
              "out_png_name": Path(a.out_png).name, "png": not a.no_png}
    rep = build_report(raw, params)
    rep["fidelity_validity_units"] = {p: {"unit": u["unit"], "n_fidelity": None if u["fid"] is None else len(u["fid"]),
                                          "n_accuracy": None if u["acc"] is None else len(u["acc"]), "reason": u["reason"],
                                          "fidelity": u["fid"], "accuracy": u["acc"]} for p, u in raw["units"].items()}
    for out in (a.out_json, a.out_md):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    Path(a.out_md).write_text(render_md(rep) + "\n", encoding="utf-8")
    if not a.no_png:
        draw_chart(rep["chart_points"], a.out_png)
    verdicts = {p: (rep["gates"][p]["overall"] or rep["gates"][p].get("not_evaluable_reason") or {}) for p in PARTS}
    print(json.dumps({"out_json": a.out_json, "out_md": a.out_md, "out_png": None if a.no_png else a.out_png,
                      "n_runs": len(raw["a73"]), "not_measured": len(rep["not_measured"]), "gates": verdicts,
                      "largest_gap": {p: rep["error_split"][p]["largest"]["name"] for p in PARTS}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
