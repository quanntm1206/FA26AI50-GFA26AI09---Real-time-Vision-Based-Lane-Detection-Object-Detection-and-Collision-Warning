"""Model card: what the phone (~14 FPS on the A73) gives up against the best PC models, per part (object, lane, range).

Reads a hand-written registry (scripts/eval/models_registry.json, one row per model with its source) and fills it with:
  size and sha256 of every file; parameters and GFLOPs (ultralytics .pt: YOLO(pt).info(detailed=False), GFLOPs are reported at 640x640 and
  scaled by pixel count to the model input; .onnx: element count of the graph initializers, GFLOPs "not measured");
  PC latency (--measure-pc only: random input of the model input_hw, batch 1, 50 warm-up + 300 timed runs, CUDA sync, p50 / p95 of the
  network forward, no pre/post-processing, no NMS);
  phone latency (det_ms and lane_infer_ms of the F13 runs' metrics.csv, rows > 0) and system numbers (app_fps_v1.json);
  accuracy (<ADAS_EVAL_ROOT>/bdd_layer_a/*.json, lane_layer_a.json, kitti_layer_a.json, a73/<run>/*.json). A missing input is
  "not measured" with the reason. No number is typed in here or estimated.
Deltas (phone minus PC) carry a 95% CI built from the two source CIs (square root of the sum of the squared half-widths: conservative, the
true paired CI is narrower). A delta whose CI contains 0 is written "no clear difference".
Lane: the PC teacher agrees with itself at 1.0 by definition, so two lane deltas are written. On CULane VAL: agree (lane_layer_a.json) - 1.0,
"not measured" with the reason while that file does not exist. On the A73 clip: mean agree of the F13 runs (a73/<run>/g3_frame.json) - 1.0
with the F13 CI (60 s segment bootstrap of the per-frame rows, mean of the per-run bounds), labelled "fidelity to the PC teacher on A73".

Output: phone_vs_pc_models.json (indent 1, "params" block), phone_vs_pc_models.md (one table per part, then a 5-line summary) and
phone_vs_pc_models.png (accuracy vs latency per part, marker size = parameters). A one-line JSON summary is printed.

Run (WSL, GPU python, needed for --measure-pc and for ultralytics / onnx parameter counts):

  ~/adas_object_work/.venv/bin/python scripts/eval/model_card.py --registry scripts/eval/models_registry.json \\
      --out-dir docs/reports/app --measure-pc

Without --measure-pc (any python with numpy; ultralytics / onnx / matplotlib only for the parts that need them):

  python scripts/eval/model_card.py --registry scripts/eval/models_registry.json --out-dir docs/reports/app

Exit codes: 0 done; 2 the registry is missing, unreadable or invalid.
Pure functions (standard library only, except segment_ci which imports phone_vs_teacher_report and so numpy; tested in tests/eval/test_model_card.py): num, dig, ci_pair, resolve_path, percentile, latency_stats,
count_initializer_elements, scale_gflops, parse_ultralytics_info, ratio, ratio_cell, delta_with_ci, describe_delta, time_loop,
read_positive_column, validate_registry, collect_not_measured, build_comparisons, delta_lines, g3_segments_flags, lane_a73_cell, summary_lines.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("object", "lane", "range")
ROLES = ("pc_best", "phone_default", "phone_other")
NOT_MEASURED = "not measured"
WARMUP = 50
RUNS = 300
SEED = 17
G3_SEG_MS = 60000
DEFAULT_REGISTRY = ROOT / "scripts" / "eval" / "models_registry.json"
DEFAULT_OUT_DIR = ROOT / "docs" / "reports" / "app"
DEFAULT_EVAL_ROOT = os.environ.get("ADAS_EVAL_ROOT", "local_data/week_runs/eval")
DEFAULT_RUNS_ROOT = os.path.join(os.environ.get("ADAS_TEST_DATA", "local_data/adastest_data"), "runs/main/P")
DEFAULT_APP_FPS = os.path.join(os.environ.get("ADAS_APP_TEST_REPO", "."), "docs/reports/app/app_fps_v1.json")
DEFAULT_PHONE_RUNS = "mainF13_r1,mainF13_r2,mainF13_r3"
DEFAULT_VARIANT = "F13"
OUT_STEM = "phone_vs_pc_models"
REQUIRED_ROW_KEYS = ("id", "part", "role", "arch", "input_hw", "precision", "backend", "path")
ACC_META = {
    "object": {"metric": "mAP50 vs GT, BDD100K val 10,000 images, 7 classes, IoU 0.5", "short": "mAP50", "higher_is_better": True},
    "lane": {"metric": "agree rate vs the CLRNet teacher, CULane VAL (G3_frame); the teacher is 1.0 by definition", "short": "agree",
             "higher_is_better": True},
    "range": {"metric": "AbsRel vs GT, KITTI Tracking replay, 16 sequences", "short": "AbsRel", "higher_is_better": False},
}
COLORS = {"pc_best": "#1f77b4", "phone_default": "#2ca02c", "phone_other": "#ff7f0e"}


# ---------------------------------------------------------------- pure functions

def num(x):
    """float, or None for None / bool / strings / NaN / inf."""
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
    """[lo, hi] as floats, or None."""
    if isinstance(x, (list, tuple)) and len(x) == 2:
        lo, hi = num(x[0]), num(x[1])
        if lo is not None and hi is not None:
            return [lo, hi]
    return None


def mcell(value, ci=None, source=None, note=None):
    """A measured cell."""
    c = {"value": value, "ci95": ci_pair(ci), "source": source, "reason": None}
    if note:
        c["note"] = note
    return c


def ncell(reason):
    """A cell without a value. A reason starting with "n/a" means the field does not apply; any other reason means 'not measured'."""
    return {"value": None, "ci95": None, "source": None, "reason": str(reason)}


def miss_text(cell):
    """Table text of a cell without a value: 'n/a' or 'not measured'."""
    reason = str((cell or {}).get("reason") or "")
    return "n/a" if reason.startswith("n/a") else NOT_MEASURED


def resolve_path(p, posix=None):
    """Windows drive path -> /mnt/<drive>/... when running on POSIX (WSL); anything else is returned unchanged."""
    s = str(p)
    if posix is None:
        posix = os.name != "nt"
    m = re.match(r"^([A-Za-z]):[/\\](.*)$", s)
    if posix and m:
        return "/mnt/" + m.group(1).lower() + "/" + m.group(2).replace("\\", "/")
    return s


def abs_path(p):
    """resolve_path, then a path without a root is taken relative to the repo root."""
    q = Path(resolve_path(p))
    return str(q if q.is_absolute() else ROOT / q)


def percentile(values, q):
    """q-th percentile (0..100), linear interpolation between order statistics (numpy default); None for no valid value."""
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    v = sorted(x for x in (num(a) for a in values) if x is not None)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def latency_stats(values, positive_only=False):
    """{"n", "p50", "p95"} of the valid numbers (only values > 0 when positive_only)."""
    v = [x for x in (num(a) for a in values) if x is not None and (x > 0 or not positive_only)]
    if not v:
        return {"n": 0, "p50": None, "p95": None}
    return {"n": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95)}


def count_initializer_elements(initializers):
    """Sum of the element counts of graph initializers. Each item needs `.dims` (onnx TensorProto has it); no dims = a scalar = 1 element."""
    total = 0
    n = 0
    for t in initializers:
        e = 1
        for d in t.dims:
            e *= int(d)
        total += e
        n += 1
    return {"tensors": n, "elements": total}


def scale_gflops(gflops, from_hw, to_hw):
    """GFLOPs of a conv net scale with the pixel count; from_hw / to_hw are (H, W)."""
    g = num(gflops)
    if g is None:
        return None
    return g * (to_hw[0] * to_hw[1]) / float(from_hw[0] * from_hw[1])


def parse_ultralytics_info(info):
    """ultralytics model.info(detailed=False) -> (layers, params, gradients, GFLOPs at 640x640); None when it is not that tuple."""
    if not (isinstance(info, (tuple, list)) and len(info) == 4):
        return None
    layers, params, grads, gflops = info
    p = num(params)
    if p is None:
        return None
    return {"layers": int(layers), "params": int(p), "gradients": int(grads), "gflops_640": num(gflops)}


def ratio(pc, phone):
    """pc / phone, None when an input is missing or phone <= 0."""
    a, b = num(pc), num(phone)
    if a is None or b is None or b <= 0 or a < 0:
        return None
    return a / b


def ratio_cell(pc_cell, phone_cell):
    a = num((pc_cell or {}).get("value"))
    b = num((phone_cell or {}).get("value"))
    if a is None or b is None:
        return ncell("an input is not measured")
    if b <= 0:
        return ncell("n/a: the phone value is 0")
    return mcell(a / b, source="PC value / phone value")


def delta_with_ci(pc, phone, pc_ci=None, phone_ci=None, higher_is_better=True):
    """delta = phone - pc. CI = delta +- sqrt(hw_pc^2 + hw_phone^2) (hw = half-width of each source CI), which is conservative.

    verdict: "not measured", "no CI in source", "no clear difference" (CI contains 0), else "phone better" / "phone worse".
    """
    a, b = num(pc), num(phone)
    if a is None or b is None:
        return {"delta": None, "ci95": None, "ci_method": None, "verdict": NOT_MEASURED}
    d = b - a
    c1, c2 = ci_pair(pc_ci), ci_pair(phone_ci)
    if c1 is None or c2 is None:
        return {"delta": d, "ci95": None, "ci_method": None, "verdict": "no CI in source"}
    hw = math.hypot((c1[1] - c1[0]) / 2.0, (c2[1] - c2[0]) / 2.0)
    ci = [d - hw, d + hw]
    if ci[0] <= 0 <= ci[1]:
        verdict = "no clear difference"
    else:
        verdict = "phone better" if (d > 0) == higher_is_better else "phone worse"
    return {"delta": d, "ci95": ci, "verdict": verdict,
            "ci_method": "sqrt of the summed squared half-widths of the two source CIs (conservative; the paired CI is narrower)"}


def describe_delta(d, scale=100.0, unit="points"):
    """One short phrase for a delta_with_ci result."""
    if d is None or d.get("delta") is None:
        return NOT_MEASURED
    x = d["delta"] * scale
    if d.get("ci95") is None:
        return f"{x:+.1f} {unit} (no CI in source)"
    lo, hi = d["ci95"][0] * scale, d["ci95"][1] * scale
    if d["verdict"] == "no clear difference":
        return f"no clear difference (delta {x:+.1f} {unit}, 95% CI {lo:+.1f} to {hi:+.1f})"
    return f"{x:+.1f} {unit}, 95% CI {lo:+.1f} to {hi:+.1f} ({d['verdict']})"


def loss_points(d, higher_is_better, scale=100.0):
    """Points the phone loses (positive = worse) from a delta_with_ci result, or None."""
    if d is None or d.get("delta") is None:
        return None
    return (-d["delta"] if higher_is_better else d["delta"]) * scale


def time_loop(fn, warmup, runs, sync=None):
    """Call fn() `warmup` times, then `runs` timed times; returns the list of ms. sync() (e.g. cuda synchronize) is called after the warm-up
    and after every timed call, inside the timed region."""
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def read_positive_column(path, column):
    """Values > 0 of one csv column; blank, non-numeric and <= 0 cells are skipped."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row.get(column)
            if s is None or s == "":
                continue
            try:
                v = float(s)
            except ValueError:
                continue
            if math.isfinite(v) and v > 0:
                out.append(v)
    return out


def validate_registry(reg):
    """List of problems (empty = valid): required keys, part / role values, unique ids, a source, exactly one pc_best and at least one
    phone_default per part that appears."""
    rows = reg.get("rows") if isinstance(reg, dict) else None
    if not isinstance(rows, list) or not rows:
        return ["registry has no rows"]
    problems = []
    ids = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            problems.append(f"row {i} is not an object")
            continue
        name = r.get("id", i)
        for k in REQUIRED_ROW_KEYS:
            if r.get(k) in (None, ""):
                problems.append(f"row {name}: missing {k}")
        if r.get("part") not in PARTS:
            problems.append(f"row {name}: part {r.get('part')!r} not in {PARTS}")
        if r.get("role") not in ROLES:
            problems.append(f"row {name}: role {r.get('role')!r} not in {ROLES}")
        hw = r.get("input_hw")
        if not (isinstance(hw, (list, tuple)) and len(hw) == 2 and all(isinstance(v, int) and v > 0 for v in hw)):
            problems.append(f"row {name}: input_hw must be [H, W] positive ints")
        if not r.get("source"):
            problems.append(f"row {name}: no source")
        if name in ids:
            problems.append(f"row {name}: duplicate id")
        ids.add(name)
    present = {r.get("part") for r in rows if isinstance(r, dict)} & set(PARTS)
    for part in sorted(present):
        roles = [r.get("role") for r in rows if isinstance(r, dict) and r.get("part") == part]
        if roles.count("pc_best") != 1:
            problems.append(f"part {part}: needs exactly one pc_best, found {roles.count('pc_best')}")
        if roles.count("phone_default") < 1:
            problems.append(f"part {part}: needs a phone_default row")
    return problems


def collect_not_measured(obj, prefix=""):
    """[(where, reason)] for every 'not measured' cell (value None with a reason) and every `missing` list found in a nested structure."""
    out = []
    if isinstance(obj, dict):
        if "value" in obj and "reason" in obj and obj.get("value") is None and obj.get("reason"):
            if not str(obj["reason"]).startswith("n/a"):
                out.append((prefix, obj["reason"]))
            return out
        for k, v in obj.items():
            if k == "missing" and isinstance(v, list):
                out.extend((f"{prefix}.missing" if prefix else "missing", str(m)) for m in v)
            else:
                out.extend(collect_not_measured(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(collect_not_measured(v, f"{prefix}[{i}]"))
    return out


def _acc(row):
    return (row.get("accuracy") or {}).get("primary") or ncell("no accuracy cell")


def _a73p(row):
    """The A73 clip primary cell (fidelity to the PC teacher) of a row, or None when the row has none."""
    return (row.get("accuracy") or {}).get("a73_primary")


def _size(row):
    return (row.get("file") or {}).get("size_mb") or ncell("no size cell")


A73_FIDELITY_LABEL = "fidelity to the PC teacher on A73"


def compare_rows(pc, row):
    """Ratios PC / phone and deltas phone - PC for one phone row against its part's pc_best row."""
    part = row["part"]
    hib = ACC_META[part]["higher_is_better"]
    pa, ra = _acc(pc), _acc(row)
    acc_delta = delta_with_ci(pa.get("value"), ra.get("value"), pa.get("ci95"), ra.get("ci95"), hib)
    acc_delta["text"] = describe_delta(acc_delta)
    # A73 clip: unlabeled, so only fidelity to the PC model. For the lane the PC teacher agrees with itself at 1.0 by definition, so the
    # delta is agree(phone) - 1.0 with the phone's CI.
    a_pc, a_ph = _a73p(pc), _a73p(row)
    a73_delta = None
    if a_pc is not None or a_ph is not None:
        a73_delta = delta_with_ci((a_pc or {}).get("value"), (a_ph or {}).get("value"), (a_pc or {}).get("ci95"), (a_ph or {}).get("ci95"), hib)
        a73_delta["text"] = describe_delta(a73_delta)
        a73_delta["label"] = A73_FIDELITY_LABEL
        a73_delta["reason"] = (a_ph or {}).get("reason") or (a_pc or {}).get("reason")
    m_pc = (pc.get("accuracy") or {}).get("map50_95")
    m_ph = (row.get("accuracy") or {}).get("map50_95")
    m_delta = None
    if m_pc is not None or m_ph is not None:
        m_delta = delta_with_ci((m_pc or {}).get("value"), (m_ph or {}).get("value"), None, None, True)
        m_delta["text"] = describe_delta(m_delta)
    lat_pc = ((pc.get("latency_pc") or {}).get("p50")) or ncell("no PC latency")
    lat_ph = ((row.get("latency_phone") or {}).get("p50")) or ncell("no phone latency")
    return {
        "part": part, "pc_id": pc["id"], "phone_id": row["id"], "phone_role": row["role"],
        "params_ratio": ratio_cell(pc.get("params"), row.get("params")),
        "gflops_ratio": ratio_cell(pc.get("gflops"), row.get("gflops")),
        "size_ratio": ratio_cell(_size(pc), _size(row)),
        "latency_ratio_pc_over_phone": ratio_cell(lat_pc, lat_ph),
        "accuracy_delta": acc_delta,
        "accuracy_reason": ra.get("reason") or pa.get("reason"),
        "a73_fidelity_delta": a73_delta,
        "map50_95_delta": m_delta,
        "a73_fidelity": (row.get("accuracy") or {}).get("a73"),
    }


def delta_lines(part, c):
    """Markdown bullets of the accuracy deltas of one comparison. The lane gets two: CULane VAL and the A73 fidelity to the PC teacher."""
    short = ACC_META[part]["short"]
    d = c["accuracy_delta"]
    a = c.get("a73_fidelity_delta")
    if part != "lane" and a is None:
        return [f"- {short} delta (phone minus PC): {d['text']}."]
    out = []
    val = d["text"]
    if d.get("verdict") == NOT_MEASURED and c.get("accuracy_reason"):
        val += f" ({c['accuracy_reason']})"
    out.append(f"- {short} delta on CULane VAL (phone minus PC): {val}.")
    if a is not None:
        extra = ""
        if a.get("verdict") == NOT_MEASURED and a.get("reason"):
            extra = f" ({a['reason']})"
        out.append(f"- {short} delta, {a['label']} (phone minus PC; the PC teacher agrees with itself at 1.0 by definition, so "
                   f"the delta is the phone's agree rate minus 1.0): {a['text']}{extra}.")
    return out


def build_comparisons(rows):
    out = []
    for part in PARTS:
        pc = next((r for r in rows if r["part"] == part and r["role"] == "pc_best"), None)
        if pc is None:
            continue
        for r in rows:
            if r["part"] == part and r["role"] in ("phone_default", "phone_other"):
                out.append(compare_rows(pc, r))
    return out


def _fmt(x, nd=1):
    return NOT_MEASURED if x is None else f"{x:.{nd}f}"


def summary_lines(comparisons, rows, system, n_not_measured):
    """Exactly 5 sentences: object, lane, range, latency and system, caveats."""
    fps = num(dig(system, "fps_0_5min", "value"))
    fps_txt = f"~{round(fps)} FPS" if fps is not None else "the target FPS"

    def comp(part):
        return next((c for c in comparisons if c["part"] == part and c["phone_role"] == "phone_default"), None)

    def ratio_clause(cell, small, large, missing):
        """small / large are templates with {:.1f}; a ratio below 1 means the phone model is the larger one."""
        v = (cell or {}).get("value")
        if v is None:
            return missing
        return small.format(v) if v >= 1 else large.format(1.0 / v) if v > 0 else missing

    def p_clause(c):
        return ratio_clause(c["params_ratio"], "{:.1f} times smaller in parameters", "{:.1f} times larger in parameters",
                            "smaller by an unmeasured factor in parameters")

    def g_clause(c):
        return ratio_clause(c["gflops_ratio"], "{:.1f} times fewer GFLOPs", "{:.1f} times more GFLOPs",
                            "lower by an unmeasured factor in GFLOPs")

    def acc_clause(d, name, hib, unit):
        if d.get("verdict") == NOT_MEASURED:
            return f"has an unmeasured {name} loss"
        pts = loss_points(d, hib)
        if d["verdict"] == "no clear difference":
            return f"shows no clear difference in {name} ({describe_delta(d)})"
        word = "loses" if pts > 0 else "gains"
        tail = "" if d["ci95"] is not None else " (no CI in source)"
        return f"{word} {abs(pts):.1f} {name} {unit}{tail}"

    lines = []
    c = comp("object")
    if c:
        m = c["map50_95_delta"]
        m_txt = "mAP50-95 is not measured"
        if m is not None and m.get("delta") is not None:
            direction = "lower" if m["delta"] < 0 else "higher"
            m_txt = f"mAP50-95 is {abs(m['delta']) * 100:.1f} points {direction} (separate ultralytics val runs, no CI)"
        lines.append(
            f"Object: to reach {fps_txt} on the A73 the phone model ({c['phone_id']}) is {p_clause(c)} and {g_clause(c)} "
            f"and {acc_clause(c['accuracy_delta'], 'mAP50', True, 'points')}; {m_txt}.")
    else:
        lines.append("Object: no phone row in the registry.")
    c = comp("lane")
    if c:
        a73 = c.get("a73_fidelity_delta")
        d = c["accuracy_delta"]
        if d.get("verdict") == NOT_MEASURED and a73 is not None and a73.get("verdict") != NOT_MEASURED:
            # CULane VAL is not measured: say so and give the A73 fidelity to the PC teacher (agree - 1.0)
            tail = (f"has an unmeasured agree loss on CULane VAL and {acc_clause(a73, 'agree', True, 'points')} "
                    f"on the A73 clip ({A73_FIDELITY_LABEL})")
        else:
            tail = acc_clause(d, 'agree', True, 'points vs the CLRNet teacher on CULane VAL')
        lines.append(f"Lane: to reach {fps_txt} on the A73 the phone model ({c['phone_id']}) is {p_clause(c)} and {g_clause(c)} and {tail}.")
    else:
        lines.append("Lane: no phone row in the registry.")
    c = comp("range")
    if c:
        lines.append(
            f"Range: FUc, V2-M and the app estimator ({c['phone_id']}) are geometric with no learned weights, so there are no parameters or "
            f"GFLOPs to cut; against FUc the app estimator {acc_clause(c['accuracy_delta'], 'AbsRel', False, 'points on KITTI Tracking')}.")
    else:
        lines.append("Range: no phone row in the registry.")
    det = next((r for r in rows if r["role"] == "phone_default" and r["part"] == "object"), None)
    lane = next((r for r in rows if r["role"] == "phone_default" and r["part"] == "lane"), None)

    def p50(r, key):
        return num(dig(r or {}, key, "p50", "value"))

    pc_det = next((r for r in rows if r["role"] == "pc_best" and r["part"] == "object"), None)
    warn = num(dig(system, "warn_rate_5_20min", "value"))
    lines.append(
        f"Latency: on the A73 the detector takes p50 {_fmt(p50(det, 'latency_phone'))} ms and lane inference p50 "
        f"{_fmt(p50(lane, 'latency_phone'))} ms; the PC teacher forward takes p50 {_fmt(p50(pc_det, 'latency_pc'))} ms; "
        f"the phone runs {_fmt(fps, 2)} FPS over minutes 0-5 with a warn rate (minutes 5-20) of {_fmt(warn, 2)}.")
    lines.append(
        f"Caveats: delta CIs combine the two source CIs and are conservative; the A73 clip has no labels, so its numbers are fidelity to the "
        f"teacher, not accuracy; {n_not_measured} items are not measured and each has its reason below.")
    return lines


# ---------------------------------------------------------------- files and loaders

def load_json(path):
    """(object, None) or (None, reason)."""
    p = Path(path)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, f"{p} not found"
    except (OSError, ValueError) as e:
        return None, f"{p} unreadable: {e}"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_facts(path, artifact, expected_sha):
    """Existence, size (weights only), sha256 and the check against the sha256 written in the registry."""
    p = Path(path)
    exp = expected_sha.lower() if expected_sha else None
    if not p.is_file():
        return {"exists": False, "size_mb": ncell(f"{p} not found"), "sha256": None, "expected_sha256": exp, "sha256_matches_expected": None}
    sha = sha256_file(p)
    size = p.stat().st_size
    if artifact == "weights":
        size_cell = mcell(size / 1e6, source=f"{p} (bytes / 1e6)")
    else:
        size_cell = ncell("n/a: no weights file (geometric code)")
    return {"exists": True, "size_bytes": size, "size_mb": size_cell, "sha256": sha, "expected_sha256": exp,
            "sha256_matches_expected": (sha == exp) if exp else None}


def json_key_cell(path, keys):
    p = abs_path(path)
    obj, err = load_json(p)
    if obj is None:
        return ncell(err)
    v = num(dig(obj, *keys))
    name = "/".join(keys)
    if v is None:
        return ncell(f"{p}: {name} missing")
    return mcell(v, source=f"{p} {name}")


def a73_series(eval_root, runs, filename, value_keys, ci_keys=None):
    """Per-run values of a layer-B json (a73/<run>/<filename>), their mean and min / max."""
    per_run, missing = [], []
    for r in runs:
        p = Path(eval_root) / "a73" / r / filename
        obj, err = load_json(p)
        if obj is None:
            missing.append(err)
            continue
        v = num(dig(obj, *value_keys))
        if v is None:
            missing.append(f"{p}: {'/'.join(value_keys)} missing")
            continue
        per_run.append({"run": r, "value": v, "ci95": ci_pair(dig(obj, *ci_keys)) if ci_keys else None})
    vals = [x["value"] for x in per_run]
    return {"file": filename, "n_runs": len(vals), "mean": (sum(vals) / len(vals)) if vals else None,
            "min": min(vals) if vals else None, "max": max(vals) if vals else None, "per_run": per_run, "missing": missing}


def g3_segments_flags(rows, seg_ms=G3_SEG_MS):
    """([60 s segment id], [1.0 agree / 0.0 disagree]) of the per-frame rows of a g3_frame.json; rows without left / right / video_ms are skipped."""
    segs, flags = [], []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or "left" not in r or "right" not in r:
            continue
        t = num(r.get("video_ms"))
        if t is None:
            continue
        segs.append(int(t // seg_ms))
        flags.append(1.0 if (r["left"] and r["right"]) else 0.0)
    return segs, flags


def segment_ci(segs, flags):
    """(95% CI or None, reason or None): the 60 s segment bootstrap of phone_vs_teacher_report.py (2000 resamples, seed 17), so the CI is
    the same number as in phone_vs_teacher_v1.md. The report module needs numpy; without it the CI is None with the reason."""
    if not flags:
        return None, "no usable per-frame rows (left, right, video_ms)"
    try:
        from phone_vs_teacher_report import segment_bootstrap_ci  # numpy
    except ImportError as e:
        return None, f"CI not computed, phone_vs_teacher_report.py is not importable: {e}"
    return segment_bootstrap_ci(segs, flags), None


def mean_run_cell(per_run, source):
    """One cell from per-run {"value", "ci95"}: mean value; CI = mean of the per-run bounds when every run has one (not a pooled CI)."""
    vals = [x["value"] for x in per_run]
    cis = [x["ci95"] for x in per_run if x.get("ci95")]
    ci = [sum(c[0] for c in cis) / len(cis), sum(c[1] for c in cis) / len(cis)] if cis and len(cis) == len(per_run) else None
    return mcell(sum(vals) / len(vals), ci, source,
                 note="CI = mean of the per-run 95% bounds (60 s segment bootstrap, 2000 resamples, seed 17), not a pooled CI")


def lane_a73_cell(eval_root, runs):
    """G3_frame agree rate of the phone student vs the CLRNet teacher on the A73 clip, mean over the runs (a73/<run>/g3_frame.json),
    with the 60 s segment bootstrap CI of the per-frame rows. A cell without a value says which file or key is missing."""
    per_run, missing, why_ci = [], [], []
    for r in runs:
        p = Path(eval_root) / "a73" / r / "g3_frame.json"
        obj, err = load_json(p)
        if obj is None:
            missing.append(err)
            continue
        segs, flags = g3_segments_flags(obj.get("rows") if isinstance(obj, dict) else None)
        rate = num(obj.get("agree_rate")) if isinstance(obj, dict) else None
        if rate is None and flags:
            rate = sum(flags) / len(flags)
        if rate is None:
            missing.append(f"{p}: agree_rate missing and no usable rows")
            continue
        ci, why = segment_ci(segs, flags)
        if why:
            why_ci.append(f"{r}: {why}")
        per_run.append({"run": r, "value": rate, "ci95": ci})
    if not per_run:
        return ncell("; ".join(missing) or "no phone runs given")
    cell = mean_run_cell(per_run, f"{Path(eval_root) / 'a73'}/<run>/g3_frame.json agree_rate, runs {', '.join(x['run'] for x in per_run)}")
    cell["per_run"] = per_run
    if missing:
        cell["missing"] = missing
    if why_ci:
        cell["ci_missing"] = why_ci
    return cell


def bdd_cell(eval_root, name):
    p = Path(eval_root) / "bdd_layer_a" / f"{name}.json"
    obj, err = load_json(p)
    if obj is None:
        return ncell(err)
    v = num(dig(obj, "summary", "mAP50"))
    if v is None:
        return ncell(f"{p}: summary/mAP50 missing")
    return mcell(v, ci_pair(obj.get("mAP50_ci95")), f"{p} summary.mAP50")


def kitti_cell(eval_root, name, which):
    p = Path(eval_root) / "kitti_layer_a.json"
    obj, err = load_json(p)
    if obj is None:
        return ncell(err)
    v = num(dig(obj, "ranges", name, which, "abs_rel"))
    if v is None:
        return ncell(f"{p}: ranges/{name}/{which}/abs_rel missing")
    return mcell(v, dig(obj, "ranges", name, which, "abs_rel_ci95"), f"{p} ranges.{name}.{which}.abs_rel")


def lane_layer_a_cell(eval_root):
    p = Path(eval_root) / "lane_layer_a.json"
    obj, err = load_json(p)
    if obj is None:
        return ncell(err + " (scripts/eval/lane_layer_a.py writes it; it needs the CLRNet VAL predictions)")
    v = num(obj.get("agree_rate"))
    if v is None:
        return ncell(f"{p}: agree_rate missing")
    return mcell(v, dig(obj, "ci95", "agree_rate"), f"{p} agree_rate")


def row_accuracy(entry, eval_root, runs):
    """Accuracy block of one row: primary cell (+ CI), optional fidelity on the labeled set, mAP50-95, and the A73 clip series."""
    part = entry["part"]
    key = entry.get("eval_key")
    root = Path(eval_root)
    out = {"metric": ACC_META[part]["metric"], "higher_is_better": ACC_META[part]["higher_is_better"],
           "primary": ncell(f"no eval_key for row {entry['id']}"), "map50_95": None, "fidelity_labeled": None, "a73": None,
           "a73_primary": None}
    if key == "object_teacher":
        out["primary"] = bdd_cell(root, "teacher_vs_gt")
    elif key == "object_phone":
        out["primary"] = bdd_cell(root, "phone_vs_gt")
        out["fidelity_labeled"] = {"metric": "mAP50 vs teacher pseudo-GT (conf >= 0.5), BDD val", "cell": bdd_cell(root, "phone_vs_teacher")}
        out["a73"] = {"metric": "mAP50 vs teacher pseudo-GT, A73 clip (fidelity, not accuracy)",
                      **a73_series(root, runs, "object.json", ("summary", "mAP50"), ("mAP50_ci95",))}
    elif key == "lane_teacher":
        out["primary"] = mcell(1.0, [1.0, 1.0], "by definition: the student is scored against this model")
        out["a73_primary"] = mcell(1.0, [1.0, 1.0], "by definition: the A73 agree rate of the phone is scored against this model")
    elif key == "lane_student":
        out["primary"] = lane_layer_a_cell(root)
        out["a73_primary"] = lane_a73_cell(root, runs)
        out["a73"] = {"metric": "G3_frame agree rate vs the CLRNet teacher on the PC, A73 clip (descriptive; the CI of each run is in a73_primary)",
                      **a73_series(root, runs, "g3_frame.json", ("agree_rate",))}
    elif key == "lane_none":
        out["primary"] = ncell("no eval json for this model in the listed inputs (lane_layer_a.json scores the student only)")
    elif key in ("range_fuc", "range_v2m", "range_app"):
        name = key.split("_", 1)[1]
        out["primary"] = kitti_cell(root, name, "vs_gt")
        if name != "fuc":
            out["fidelity_labeled"] = {"metric": "AbsRel vs FUc, KITTI Tracking replay", "cell": kitti_cell(root, name, "vs_fuc")}
        fname = {"app": "range_app.json", "v2m": "range_v2m.json"}.get(name)
        if fname:
            out["a73"] = {"metric": "AbsRel vs FUc on the teacher boxes, A73 clip (fidelity, not accuracy)",
                          **a73_series(root, runs, fname, ("abs_rel",), ("abs_rel_ci95",))}
    ms = entry.get("map50_95_source")
    if ms:
        c = json_key_cell(ms["path"], ms["keys"])
        if ms.get("note"):
            c["note"] = ms["note"]
        out["map50_95"] = c
    return out


def phone_latency(run_dirs, column):
    """Pooled p50 / p95 of one metrics.csv column over the runs (rows > 0) plus per-run p50 / p95."""
    pooled, per_run, missing = [], [], []
    for d in run_dirs:
        p = Path(d) / "metrics.csv"
        if not p.is_file():
            missing.append(f"{p} not found")
            continue
        vals = read_positive_column(p, column)
        per_run.append({"run": Path(d).name, **latency_stats(vals)})
        pooled.extend(vals)
    st = latency_stats(pooled)
    src = f"metrics.csv column {column} of {len(per_run)} runs, rows > 0"
    if st["n"] == 0:
        reason = "; ".join(missing) or f"no value > 0 in column {column}"
        return {"p50": ncell(reason), "p95": ncell(reason), "n": 0, "per_run": per_run, "missing": missing, "column": column}
    return {"p50": mcell(st["p50"], source=src), "p95": mcell(st["p95"], source=src), "n": st["n"], "per_run": per_run,
            "missing": missing, "column": column}


def phone_system(path, variant):
    obj, err = load_json(path)
    out = {"variant": variant, "source": str(path), "runs": []}
    v = dig(obj, "variants", variant) if obj is not None else None
    for key in ("fps_0_5min_mean", "warn_rate_5_20min_mean", "det_rate_5_20min_mean"):
        short = key.replace("_mean", "")
        if obj is None:
            out[short] = ncell(err)
        elif not isinstance(v, dict) or num(v.get(key)) is None:
            out[short] = ncell(f"{path}: variants/{variant}/{key} missing")
        else:
            out[short] = mcell(num(v[key]), source=f"{path} variants.{variant}.{key}")
    if isinstance(v, dict):
        out["runs"] = [{"dir": r.get("dir"), "fps_0_5min": num(r.get("fps_0_5min")), "warn_rate_5_20min": num(r.get("warn_rate_5_20min"))}
                       for r in v.get("runs", []) if isinstance(r, dict)]
    return out


# ---------------------------------------------------------------- heavy parts (imports inside)

def ultralytics_info(path, input_hw):
    """Parameters and GFLOPs of a .pt: YOLO(pt).info(detailed=False) = (layers, params, gradients, GFLOPs at 640x640)."""
    from ultralytics import YOLO  # heavy import
    y = YOLO(str(path))
    info = parse_ultralytics_info(y.info(detailed=False))
    if info is None:
        raise RuntimeError("model.info() did not return (layers, params, gradients, gflops)")
    yaml_file = ""
    try:
        yaml_file = str(getattr(y.model, "yaml", {}).get("yaml_file", ""))
    except Exception:  # noqa: BLE001  arch name is a courtesy field
        pass
    info["arch_detected"] = (Path(yaml_file).stem if yaml_file else type(y.model).__name__)
    info["gflops_at_input"] = scale_gflops(info["gflops_640"], (640, 640), input_hw)
    return info


def onnx_initializer_params(path):
    import onnx  # heavy import
    m = onnx.load(str(path), load_external_data=False)
    return count_initializer_elements(m.graph.initializer)


def measure_ultralytics(path, hw, warmup, runs):
    import torch  # heavy import
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = YOLO(str(path)).model.float()
    try:
        net = net.fuse(verbose=False)
    except TypeError:
        net = net.fuse()
    net = net.to(dev).eval()
    x = torch.rand(1, 3, hw[0], hw[1], device=dev)
    sync = torch.cuda.synchronize if dev == "cuda" else None
    with torch.inference_mode():
        times = time_loop(lambda: net(x), warmup, runs, sync)
    return {"provider": f"pytorch-{dev}", "device": dev, "stats": latency_stats(times)}


def measure_onnx(path, hw, warmup, runs):
    import numpy as np  # heavy import
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), providers=prov)
    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise RuntimeError(f"model has {len(inputs)} inputs, expected 1")
    inp = inputs[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    x = np.random.default_rng(SEED).random((1, 3, hw[0], hw[1])).astype(dtype)
    used = sess.get_providers()[0]
    times = time_loop(lambda: sess.run(None, {inp.name: x}), warmup, runs, None)
    return {"provider": used, "device": "cuda" if used.startswith("CUDA") else "cpu", "stats": latency_stats(times)}


def measure_pc_latency(spec, hw, warmup, runs):
    kind = spec.get("kind")
    path = abs_path(spec["path"])
    try:
        if kind == "ultralytics":
            return measure_ultralytics(path, hw, warmup, runs)
        if kind == "onnx":
            return measure_onnx(path, hw, warmup, runs)
        return {"error": f"unknown pc_measure kind {kind!r}"}
    except Exception as e:  # noqa: BLE001  any failure of an external runtime becomes a "not measured" reason
        return {"error": f"{type(e).__name__}: {e}"}


def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        return names[0] if names else None
    except (OSError, subprocess.SubprocessError):
        return None


def model_complexity(entry, path):
    """(params cell, gflops cell, gflops_640 cell or None, extra dict) from the registry's params_from."""
    spec = entry.get("params_from") or {}
    kind = spec.get("kind")
    hw = entry["input_hw"]
    if kind == "none":
        reason = spec.get("reason", "no weights")
        return (mcell(0, source=f"registry: {reason}"),
                mcell(0.0, source="registry: a few arithmetic operations per box, reported as 0 (trivial)"), None, {"note": reason})
    src = abs_path(spec["path"]) if spec.get("path") else path
    try:
        if kind == "ultralytics":
            info = ultralytics_info(src, hw)
            extra = {"counted_on": src, "arch_detected": info["arch_detected"], "layers": info["layers"]}
            if spec.get("note"):
                extra["note"] = spec["note"]
            if info["gflops_at_input"] is None:
                return mcell(info["params"], source=f"{src} YOLO(pt).info()"), ncell("ultralytics returned no GFLOPs"), None, extra
            return (mcell(info["params"], source=f"{src} YOLO(pt).info()"),
                    mcell(info["gflops_at_input"], source=f"{src} YOLO(pt).info() GFLOPs at 640x640 scaled by pixels to {hw[0]}x{hw[1]}"),
                    mcell(info["gflops_640"], source=f"{src} YOLO(pt).info()"), extra)
        if kind == "onnx":
            c = onnx_initializer_params(src)
            return (mcell(c["elements"], source=f"{src} sum of graph initializer element counts ({c['tensors']} tensors)"),
                    ncell("onnx: GFLOPs not measured (no profiler in this script)"), None,
                    {"counted_on": src, "initializer_tensors": c["tensors"],
                     "note": "includes quantization scales and zero points when the graph is QDQ; weights stored as Constant nodes are not counted"})
        return ncell(f"unknown params_from kind {kind!r}"), ncell("unknown params_from kind"), None, {}
    except Exception as e:  # noqa: BLE001  a missing package or file becomes a "not measured" reason
        r = f"{type(e).__name__}: {e}"
        return ncell(r), ncell(r), None, {}


def lat_block(p50, p95, **extra):
    return {"p50": p50, "p95": p95, **extra}


def build_row(entry, o, gpu, phone_cache):
    hw = entry["input_hw"]
    path = abs_path(entry["path"])
    row = {k: entry.get(k) for k in ("id", "part", "role", "arch", "input_hw", "precision", "backend", "path", "source")}
    row["path_resolved"] = path
    row["file"] = file_facts(path, entry.get("artifact", "weights"), entry.get("expected_sha256"))
    params, gflops, g640, extra = model_complexity(entry, path)
    row["params"], row["gflops"], row["gflops_640x640"], row["complexity_extra"] = params, gflops, g640, extra
    # PC latency
    spec = entry.get("pc_measure")
    if not o.measure_pc:
        r = "run with --measure-pc (WSL python with CUDA)"
        row["latency_pc"] = lat_block(ncell(r), ncell(r), n=0)
    elif not spec:
        r = entry.get("pc_measure_reason") or "no PC-runnable file for this row"
        row["latency_pc"] = lat_block(ncell(r), ncell(r), n=0)
    else:
        m = measure_pc_latency(spec, hw, o.warmup, o.runs)
        if "error" in m:
            row["latency_pc"] = lat_block(ncell(m["error"]), ncell(m["error"]), n=0, measured_file=abs_path(spec["path"]))
        else:
            st = m["stats"]
            src = f"--measure-pc: {o.warmup} warm-up + {o.runs} timed runs, batch 1, random input {hw[0]}x{hw[1]}"
            row["latency_pc"] = lat_block(mcell(st["p50"], source=src), mcell(st["p95"], source=src), n=st["n"], provider=m["provider"],
                                          device=m["device"], gpu=gpu, measured_file=abs_path(spec["path"]), note=spec.get("note"),
                                          method="network forward only, no pre/post-processing, no NMS")
    # phone latency
    col = entry.get("phone_latency_column")
    if col:
        if col not in phone_cache:
            phone_cache[col] = phone_latency(o.run_dirs, col)
        row["latency_phone"] = phone_cache[col]
    else:
        r = entry.get("phone_latency_reason") or "no phone latency column for this row"
        row["latency_phone"] = lat_block(ncell(r), ncell(r), n=0)
    row["accuracy"] = row_accuracy(entry, o.eval_root, o.runs_list)
    return row


def build_card(registry, o):
    gpu = gpu_name() if o.measure_pc else None
    phone_cache = {}
    rows = [build_row(e, o, gpu, phone_cache) for e in registry["rows"]]
    system = phone_system(o.app_fps_json, o.variant)
    comps = build_comparisons(rows)
    card = {
        "params": {
            "registry": str(o.registry), "out_dir": str(o.out_dir), "measure_pc": bool(o.measure_pc), "warmup": o.warmup, "runs": o.runs,
            "eval_root": str(o.eval_root), "runs_root": str(o.runs_root), "phone_runs": o.runs_list, "app_fps_json": str(o.app_fps_json),
            "phone_variant": o.variant, "python": sys.version.split()[0], "platform": platform.platform(), "gpu": gpu,
            "size_unit": "MB = bytes / 1e6",
            "params_method": "ultralytics .pt: model.info(); onnx: sum of initializer element counts",
            "ci_method": "delta CI = sqrt of the summed squared half-widths of the two source CIs (conservative)",
        },
        "rows": rows, "comparisons": comps, "phone_system": system,
    }
    nm = collect_not_measured({**{r["id"]: r for r in rows}, "phone_system": system})
    seen, uniq = set(), []
    for where, reason in nm:
        if (where, reason) not in seen:
            seen.add((where, reason))
            uniq.append({"where": where, "reason": reason})
    card["not_measured"] = uniq
    card["summary"] = summary_lines(comps, rows, system, len(uniq))
    return card


# ---------------------------------------------------------------- markdown and chart

def ratio_text(cell, nd=1):
    v = (cell or {}).get("value")
    return miss_text(cell) if v is None else f"{v:.{nd}f}"


def fmt_params(c):
    v = (c or {}).get("value")
    return miss_text(c) if v is None else ("0" if v == 0 else f"{v / 1e6:.2f} M")


def fmt_gflops(c):
    v = (c or {}).get("value")
    return miss_text(c) if v is None else ("0" if v == 0 else f"{v:.2f}")


def fmt_size(c):
    v = (c or {}).get("value")
    return miss_text(c) if v is None else f"{v:.1f}"


def fmt_lat(block):
    p50 = (block or {}).get("p50") or {}
    a = p50.get("value")
    b = ((block or {}).get("p95") or {}).get("value")
    return miss_text(p50) if a is None else f"{a:.1f} / {_fmt(b)}"


def fmt_acc(part, cell):
    v = (cell or {}).get("value")
    if v is None:
        return miss_text(cell)
    ci = (cell or {}).get("ci95")
    s = f"{ACC_META[part]['short']} {v:.3f}"
    return s + (f" ({ci[0]:.3f} to {ci[1]:.3f})" if ci else "")


def render_md(card):
    rows, comps, sysd = card["rows"], card["comparisons"], card["phone_system"]
    p = card["params"]
    L = []
    L.append("# Phone vs PC models: size, compute, accuracy, latency")
    L.append("")
    L.append(f"Phone numbers are from the {p['phone_variant']} runs on the A73 (about 14 FPS). PC numbers are from the best PC model of each part.")
    L.append("Size is bytes / 1e6. Parameters of the phone detector are counted on the best.pt it was exported from. "
             "PC latency is the network forward only (random input, batch 1, no pre/post-processing).")
    L.append(f"GPU for PC latency: {p['gpu'] or NOT_MEASURED}. Latency cells read p50 / p95 in ms.")
    L.append("")
    titles = {"object": "Object detection", "lane": "Lane detection", "range": "Range estimation"}
    for part in PARTS:
        prow = [r for r in rows if r["part"] == part]
        if not prow:
            continue
        L.append(f"## {titles[part]}")
        L.append("")
        L.append(f"Accuracy metric: {ACC_META[part]['metric']} ({'higher' if ACC_META[part]['higher_is_better'] else 'lower'} is better).")
        L.append("")
        L.append("| model | role | arch | input HxW | precision | backend | params | GFLOPs | size MB | PC ms | A73 ms | accuracy |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in prow:
            hw = "geometry" if r["part"] == "range" else f"{r['input_hw'][0]}x{r['input_hw'][1]}"
            L.append(f"| {r['id']} | {r['role']} | {r['arch']} | {hw} | {r['precision']} | {r['backend']} | {fmt_params(r['params'])} | "
                     f"{fmt_gflops(r['gflops'])} | {fmt_size(_size(r))} | {fmt_lat(r['latency_pc'])} | {fmt_lat(r['latency_phone'])} | "
                     f"{fmt_acc(part, _acc(r))} |")
        L.append("")
        for c in [c for c in comps if c["part"] == part]:
            L.append(f"{c['phone_id']} ({c['phone_role']}) against {c['pc_id']}:")
            L.append(f"- Ratios PC / phone: parameters {ratio_text(c['params_ratio'])}, "
                     f"GFLOPs {ratio_text(c['gflops_ratio'])}, size {ratio_text(c['size_ratio'])}, "
                     f"latency {ratio_text(c['latency_ratio_pc_over_phone'], 2)}. A ratio above 1 means the phone model is smaller; "
                     f"for latency it means the PC is slower.")
            L.extend(delta_lines(part, c))
            if c.get("map50_95_delta") is not None:
                L.append(f"- mAP50-95 delta (phone minus PC): {c['map50_95_delta']['text']}. The two values come from separate ultralytics val runs.")
            a = c.get("a73_fidelity")
            if a and a.get("mean") is not None:
                L.append(f"- A73 clip, {a['metric']}: mean {a['mean']:.3f} over {a['n_runs']} runs (min {a['min']:.3f}, max {a['max']:.3f}). "
                         f"Descriptive only.")
        for r in prow:
            fl = (r["accuracy"] or {}).get("fidelity_labeled")
            if fl and fl["cell"].get("value") is not None:
                L.append(f"- {r['id']}: {fl['metric']}: {fmt_acc(part, fl['cell'])}.")
        L.append("")
    L.append("## Phone system numbers")
    L.append("")
    L.append(f"- {sysd['variant']} FPS, minutes 0-5 (mean of runs): {_fmt((sysd.get('fps_0_5min') or {}).get('value'), 2)}")
    L.append(f"- {sysd['variant']} warn rate, minutes 5-20 (mean of runs): {_fmt((sysd.get('warn_rate_5_20min') or {}).get('value'), 2)}")
    L.append(f"- {sysd['variant']} detection rate, minutes 5-20 (mean of runs): {_fmt((sysd.get('det_rate_5_20min') or {}).get('value'), 2)}")
    L.append("")
    L.append("## Summary")
    L.append("")
    for i, s in enumerate(card["summary"], 1):
        L.append(f"{i}. {s}")
    L.append("")
    L.append("## Not measured")
    L.append("")
    if card["not_measured"]:
        for x in card["not_measured"]:
            L.append(f"- {x['where']}: {x['reason']}")
    else:
        L.append("- none")
    L.append("")
    L.append("## Sources")
    L.append("")
    for r in rows:
        f = r["file"]
        sha = f["sha256"] or NOT_MEASURED
        match = {True: "matches the registry", False: "DIFFERS from the registry", None: "no expected value"}[f["sha256_matches_expected"]]
        L.append(f"- {r['id']}: `{r['path']}`; sha256 {sha} ({match}). {r['source']}")
    L.append("")
    L.append("Chart: phone_vs_pc_models.png (accuracy vs latency per part, marker size = parameters).")
    L.append("")
    return "\n".join(L)


def render_chart(card, out_png):
    """(written, reason). Marker area grows with the square root of the parameters; rows without latency or accuracy are listed, not plotted."""
    try:
        import matplotlib  # heavy import
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as e:
        return False, f"matplotlib not available: {e}"
    rows = card["rows"]
    pmax = max([r["params"]["value"] for r in rows if (r["params"].get("value") or 0) > 0] or [1])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, part in zip(axes, PARTS):
        skipped = []
        n_plotted = 0
        for r in [x for x in rows if x["part"] == part]:
            block = r["latency_phone"] if r["role"] != "pc_best" else r["latency_pc"]
            lat = num((block.get("p50") or {}).get("value"))
            cell = _acc(r)
            acc = num(cell.get("value"))
            if lat is None or acc is None:
                skipped.append(r["id"])
                continue
            p = num(r["params"].get("value")) or 0
            size = 60 + 600 * math.sqrt(p / pmax) if p > 0 else 60
            ax.scatter([lat], [acc], s=size, c=COLORS[r["role"]], alpha=0.75, edgecolors="k", zorder=3)
            ci = cell.get("ci95")
            if ci:
                ax.errorbar([lat], [acc], yerr=[[max(acc - ci[0], 0)], [max(ci[1] - acc, 0)]], fmt="none", ecolor="k", capsize=3, zorder=2)
            ax.annotate(r["id"], (lat, acc), textcoords="offset points", xytext=(7, 7), fontsize=7)
            n_plotted += 1
        hib = ACC_META[part]["higher_is_better"]
        ax.set_title(part)
        ax.set_xlabel("latency p50 (ms): PC rows on the PC GPU, phone rows on the A73")
        ax.set_ylabel(f"{ACC_META[part]['short']} ({'higher' if hib else 'lower'} is better)")
        ax.grid(alpha=0.3)
        if n_plotted == 0:
            ax.text(0.5, 0.5, "no model has both accuracy and latency", transform=ax.transAxes, ha="center", va="center", fontsize=9)
        if skipped:
            ax.text(0.01, 0.01, "not plotted: " + ", ".join(skipped), transform=ax.transAxes, fontsize=6, va="bottom")
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", markersize=9, label=k) for k, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8)
    fig.suptitle("Phone vs PC models: accuracy vs latency (marker area ~ sqrt(parameters))", y=0.995, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return True, None


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--measure-pc", action="store_true", help="time the PC-runnable models (needs CUDA python: WSL ~/adas_object_work/.venv)")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--eval-root", default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT, help="folder holding the phone run folders")
    ap.add_argument("--phone-runs", default=DEFAULT_PHONE_RUNS, help="comma separated run folder names of the phone default")
    ap.add_argument("--app-fps-json", default=DEFAULT_APP_FPS)
    ap.add_argument("--variant", default=DEFAULT_VARIANT, help="variant key in app_fps_v1.json")
    ap.add_argument("--no-png", action="store_true")
    return ap


def main(argv=None):
    o = build_parser().parse_args(argv)
    reg_path = Path(abs_path(o.registry))
    reg, err = load_json(reg_path)
    if reg is None:
        print(json.dumps({"error": err}))
        return 2
    problems = validate_registry(reg)
    if problems:
        print(json.dumps({"error": "invalid registry", "problems": problems}))
        return 2
    o.registry = str(reg_path)
    o.out_dir = Path(abs_path(o.out_dir))
    o.eval_root = abs_path(o.eval_root)
    o.runs_root = abs_path(o.runs_root)
    o.app_fps_json = abs_path(o.app_fps_json)
    o.runs_list = [r.strip() for r in o.phone_runs.split(",") if r.strip()]
    o.run_dirs = [str(Path(o.runs_root) / r) for r in o.runs_list]
    card = build_card(reg, o)
    out_json = o.out_dir / f"{OUT_STEM}.json"
    out_md = o.out_dir / f"{OUT_STEM}.md"
    out_png = o.out_dir / f"{OUT_STEM}.png"
    if o.no_png:
        card["chart"] = {"written": False, "reason": "--no-png"}
    else:
        ok, why = render_chart(card, out_png)
        card["chart"] = {"written": ok, "path": str(out_png) if ok else None, "reason": why}
    write_json(out_json, card)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_md(card), encoding="utf-8")
    print(json.dumps({"out_json": str(out_json), "out_md": str(out_md), "png": card["chart"]["written"], "rows": len(card["rows"]),
                      "not_measured": len(card["not_measured"]), "measure_pc": bool(o.measure_pc)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
