"""Build the Vietnamese final report of FA26AI71 from JSON result files only.

Purpose: read the numbers of the final report from the JSON files listed in FILES (each number is read through a key path),
write the markdown report, `sources.json` (every path read, with the key paths used) and, when python-docx is available, the DOCX.
A file or key that is missing is written as "chưa có số (reason)". No number is estimated or invented.

CLI example:
  python scripts/report/build_final_report.py --repo . --out-dir docs/reports/final
  python scripts/report/build_final_report.py --repo . --file app_fps=<ADAS_APP_TEST_REPO>/docs/reports/app/app_fps_v1.json --no-docx

DOCX: calls the repo's `md_to_docx.py` (found under docs/reports/, review2 first). When no converter exists it falls back to a
small python-docx writer (`--docx-only <md>`). Python is taken from this interpreter, else from the venv in --venv.
When python-docx is not installed anywhere the DOCX is skipped and the reason is printed; the markdown is still written.

The pure functions (number formatting, missing-source wording, key lookup, section assembly) import nothing heavy.
"""
from __future__ import annotations

import os

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

MISSING_WORD = "chưa có số"
NO_INPUT = "không có trong dữ liệu đầu vào"

# file id -> path. A relative path is resolved against --repo.
FILES = {
    "d1_sanity": os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "d4/out/E5_m1quan-5060ti_20261101/d1_sanity.json",
    "d_b_result": os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "d4/out/E5_m1quan-5060ti_20261101/D-b/result.json",
    "o2": os.path.join(os.environ.get("ADAS_RESULTS_ROOT", "local_data/week_runs/results"), "O2_s17.json"),
    "lane_seed": "docs/reports/task2/Task2_Lane/analysis/lane_seed_results.json",
    "w640_s17": os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "lane_student/results/w640_seed17_summary.json",
    "w640_s29": os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "lane_student/results/w640_seed29_summary.json",
    "w640_s43": os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "lane_student/results/w640_seed43_summary.json",
    "group_d": "docs/reports/app/group_d_v1.json",
    "kitti": "docs/reports/app/kitti_replay_v1.json",
    "app_test": "docs/reports/app/app_test_v1.json",
    "app_fps": os.path.join(os.environ.get("ADAS_APP_TEST_REPO", "."), "docs/reports/app/app_fps_v1.json"),
    "pvt": "docs/reports/app/phone_vs_teacher_v1_report.json",
    "pvpc": "docs/reports/app/phone_vs_pc_models.json",
}

# markdown files cited for numbers that no JSON holds (text only, never parsed)
CITED_MD = [
    {"path": "docs/reports/app/app_fps_integration_issues.md", "used_for": "student 800x320 VAL F1 (raw 0.7685, cleaner v3 0.774805), G1 on the app 0.953"},
    {"path": "docs/reports/task2/Task2_Lane/Bao_cao_Lane_Task2_FA26AI71.md", "used_for": "CLRNet-R18 paper F1 79.58"},
    {"path": "docs/reports/app/app_test_v1.md", "used_for": "KITTI v2 dev/eval: 'chưa phân biệt'; A73 distances are qualitative"},
    {"path": "docs/reports/final/stale_numbers.md", "used_for": "Cohen's kappa still missing"},
]
CITED = {"student800_val_f1_raw": 0.7685, "student800_val_f1_cleaner_v3": 0.774805, "student800_g1_app": 0.953, "clrnet_paper_f1": 79.58}

APP_VARIANTS = ["F0", "F2", "F3", "F4", "F7", "F8", "F9", "F0L", "F11", "F12", "F12L", "F12S", "F13", "F11U"]
SEEDS = (17, 29, 43)
DB_TFLITE = "D-b_544x960_float16.tflite"
KITTI_KEYS = {
    "base": "range=app,ttc=app,lead=app",
    "ekf": "range=app,ttc=ekf_h,lead=app",
    "ls5": "range=app,ttc=ls5,lead=app",
    "fuc": "range=fuc,ttc=app,lead=app",
    "v2m": "range=v2m,ttc=app,lead=app",
    "best": "range=v2m,ttc=ekf_h,lead=app",
}
APP_TEST_KEYS = {
    "off": "group=A,lane=off,det=544x960_fp16,range=app,ttc=app",
    "rfs": "group=A,lane=clrnet800_rfs,det=544x960_fp16,range=app,ttc=app",
    "student": "group=A,lane=ufldv2s800_gpu,det=544x960_fp16,range=app,ttc=app",
    "a4": "group=A4,lane=clrnet800_rfs,det=544x960_fp16_dd,range=app,ttc=app",
}
CHARTS = {
    "obj": [("e5/phone_bench_v1_latency.png", "Độ trễ các model điện thoại (E5)")],
    "depth": [("app/kitti_depth_ttc.png", "Depth và TTC trên KITTI replay")],
    "fps": [
        ("app/app_test_fps.png", "FPS theo nhóm A (app_test_v1)"),
        ("app/app_fps_v1.png", "FPS và warn_rate theo biến thể (app_fps_v1)"),
        ("app/app_fps_v1_a2.png", "Amendment 2: FPS và G3_frame"),
        ("app/app_fps_v1_a3.png", "Amendment 3: agree, warn_rate, độ ổn định lane"),
    ],
    "pvt": [
        ("app/phone_vs_teacher_v1.png", "Fidelity và accuracy theo từng phần"),
        ("app/phone_vs_pc_models.png", "Điện thoại so với model PC"),
    ],
}


# ---------------------------------------------------------------- pure helpers
class Missing:
    """A value that could not be read; `reason` says why."""

    def __init__(self, reason: str = ""):
        self.reason = reason

    def __repr__(self) -> str:
        return f"Missing({self.reason!r})"


def missing_text(reason: str = "") -> str:
    return f"{MISSING_WORD} ({reason})" if reason else MISSING_WORD


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fmt_num(x, nd: int = 4, pct: bool = False, signed: bool = False) -> str:
    """Format a number with nd decimals; a missing value gives the 'chưa có số' wording, a string is shown as is."""
    if isinstance(x, Missing):
        return missing_text(x.reason)
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return MISSING_WORD
    if not is_number(x):
        return str(x)
    if pct:
        return f"{x * 100:{'+' if signed else ''}.{nd}f}%"
    if isinstance(x, int):
        return f"{x:+d}" if signed else str(x)
    return f"{x:{'+' if signed else ''}.{nd}f}"


def fmt_ci(ci, nd: int = 4) -> str:
    """Format [lo, hi]."""
    if isinstance(ci, Missing):
        return missing_text(ci.reason)
    if not isinstance(ci, (list, tuple)) or len(ci) != 2 or not all(is_number(c) for c in ci):
        return MISSING_WORD
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def fmt_verdict(x) -> str:
    if isinstance(x, Missing):
        return missing_text(x.reason)
    if x is True:
        return "PASS"
    if x is False:
        return "FAIL"
    if x is None:
        return MISSING_WORD
    if x == "not evaluable":
        return "không đánh giá được"
    return str(x)


def key_str(keys) -> str:
    parts = []
    for k in keys:
        if isinstance(k, dict):
            parts.append("[" + ",".join(f"{a}={b}" for a, b in k.items()) + "]")
        else:
            parts.append(str(k))
    return "/".join(parts)


def get_path(obj, keys):
    """Walk keys: str = dict key, int = list index, dict = first list item whose fields all equal the dict. Raises KeyError."""
    cur = obj
    for k in keys:
        if isinstance(k, dict):
            if not isinstance(cur, list):
                raise KeyError(f"{k}: not a list")
            for item in cur:
                if isinstance(item, dict) and all(item.get(a) == b for a, b in k.items()):
                    cur = item
                    break
            else:
                raise KeyError(f"no list item with {k}")
        elif isinstance(k, int):
            if not isinstance(cur, list) or not -len(cur) <= k < len(cur):
                raise KeyError(f"index {k}")
            cur = cur[k]
        else:
            if not isinstance(cur, dict) or k not in cur:
                raise KeyError(f"key {k}")
            cur = cur[k]
    return cur


def read_value(obj, keys):
    """Value at keys, or Missing(reason). A null value is Missing too."""
    try:
        val = get_path(obj, keys)
    except KeyError as exc:
        return Missing(f"key not found: {key_str(keys)} ({exc.args[0]})")
    if val is None:
        return Missing(f"null value: {key_str(keys)}")
    return val


def mean_std(vals):
    """(mean, sample std ddof 1) of numbers; Missing for each part that cannot be computed."""
    if not vals or not all(is_number(v) for v in vals):
        miss = Missing("at least one input is missing")
        return miss, miss
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, Missing("fewer than 2 values")
    return m, math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def parse_gate(text):
    """Threshold at the end of a gate text such as 'VAL full F1 >= 0.755368'."""
    if not isinstance(text, str):
        return Missing("no gate text")
    m = re.search(r"(\d+\.\d+)\s*$", text)
    return float(m.group(1)) if m else Missing(f"no threshold in gate text {text!r}")


def ge(a, b):
    """a >= b as a bool, or Missing when either side is not a number."""
    if not is_number(a) or not is_number(b):
        return Missing("a number is missing")
    return a >= b


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def V(values, vid):
    return values.get(vid, Missing(NO_INPUT))


def N(values, vid, nd=4, **kw):
    return fmt_num(V(values, vid), nd, **kw)


def CI(values, vid, nd=4):
    return fmt_ci(V(values, vid), nd)


def all_failed_text(failed_for_all):
    if isinstance(failed_for_all, Missing):
        return missing_text(failed_for_all.reason)
    if failed_for_all is True:
        return "không biến thể nào đạt"
    if failed_for_all is False:
        return "có biến thể đạt (xem bảng)"
    return MISSING_WORD


def chart_lines(items, exists):
    out = []
    for rel, caption in items:
        if exists is None or rel in exists:
            out.append(f"![{caption}](../{rel})")
        else:
            out.append(f"Hình `docs/reports/{rel}`: chưa có trong nhánh này.")
    return out


# ---------------------------------------------------------------- spec: which value comes from where
def build_spec():
    """List of (value id, file id, key path)."""
    s = []

    def add(vid, fid, *keys):
        s.append((vid, fid, list(keys)))

    def row(rid):
        return ["rows", {"id": rid}]

    # object
    for vid, k in (("d1_map50", "mAP50"), ("d1_map50_95", "mAP50_95"), ("d1_pass", "pass"), ("d1_sha", "d1_sha256")):
        add(vid, "d1_sanity", k)
    add("db_map50", "d_b_result", "tflite", DB_TFLITE, "mAP50")
    add("db_map50_95", "d_b_result", "tflite", DB_TFLITE, "mAP50_95")
    add("db_g1_pass", "d_b_result", "tflite", DB_TFLITE, "G1_pass")
    for vid, k in (("o2_value", "value"), ("o2_threshold", "threshold"), ("o2_g1", "G1"), ("o2_best_pt", "best_pt_mAP50"), ("o2_pass", "pass")):
        add(vid, "o2", k)
    for pre, acc in (("teacher", "teacher_vs_gt"), ("phone", "phone_vs_gt"), ("fid", "phone_vs_teacher")):
        add(f"bdd_{pre}_map50", "pvt", "layer_a", "object", acc, "mAP50", "value")
        add(f"bdd_{pre}_map50_ci", "pvt", "layer_a", "object", acc, "mAP50", "ci95")
    for pre, rid in (("d1pc", "object_d1_pc"), ("db", "object_e5_db_phone")):
        add(f"{pre}_params", "pvpc", *row(rid), "params", "value")
        add(f"{pre}_gflops", "pvpc", *row(rid), "gflops", "value")
        add(f"{pre}_size_mb", "pvpc", *row(rid), "file", "size_mb", "value")
    add("d1pc_p50", "pvpc", *row("object_d1_pc"), "latency_pc", "p50", "value")
    add("d1pc_p95", "pvpc", *row("object_d1_pc"), "latency_pc", "p95", "value")
    add("db_p50", "pvpc", *row("object_e5_db_phone"), "latency_phone", "p50", "value")
    add("db_p95", "pvpc", *row("object_e5_db_phone"), "latency_phone", "p95", "value")
    obj = ["comparisons", {"part": "object"}]
    for vid, k in (("obj_params_ratio", "params_ratio"), ("obj_gflops_ratio", "gflops_ratio"), ("obj_size_ratio", "size_ratio")):
        add(vid, "pvpc", *obj, k, "value")
    add("obj_delta", "pvpc", *obj, "accuracy_delta", "delta")
    add("obj_delta_ci", "pvpc", *obj, "accuracy_delta", "ci95")

    # lane
    add("clr_val_mean", "lane_seed", "summary", "CLRNet-R18 (V1)", "val", 0)
    add("clr_val_std", "lane_seed", "summary", "CLRNet-R18 (V1)", "val", 1)
    add("clr_test_mean", "lane_seed", "summary", "CLRNet-R18 (V1)", "test", 0)
    add("clr_test_std", "lane_seed", "summary", "CLRNet-R18 (V1)", "test", 1)
    add("clr_pc_p50", "pvpc", *row("lane_clrnet_r18_pc"), "latency_pc", "p50", "value")
    add("clr_pc_params", "pvpc", *row("lane_clrnet_r18_pc"), "params", "value")
    add("clr_pc_size_mb", "pvpc", *row("lane_clrnet_r18_pc"), "file", "size_mb", "value")
    add("stu_params", "pvpc", *row("lane_ufldv2_student_htp"), "params", "value")
    add("stu_size_mb", "pvpc", *row("lane_ufldv2_student_htp"), "file", "size_mb", "value")
    add("stu_p50", "pvpc", *row("lane_ufldv2_student_htp"), "latency_phone", "p50", "value")
    for sd in SEEDS:
        f = f"w640_s{sd}"
        add(f"{f}_best_epoch", f, "best_epoch")
        add(f"{f}_val_f1", f, "val_full_f1")
        add(f"{f}_pass", f, "pass")
        add(f"{f}_qdq_f1", f, "qdq_val_clean", "full_f1")
        add(f"{f}_test_used", f, "test_used")
    add("w640_gate", "w640_s17", "gate")
    add("gd_student_g1", "group_d", "lane_parity", "student", "all_lanes_match_rate")
    add("gd_student_pass", "group_d", "lane_parity", "student", "pass")
    add("gd_rfs_g1", "group_d", "lane_parity", "rfs", "all_lanes_match_rate")
    add("gd_rfs_pass", "group_d", "lane_parity", "rfs", "pass")
    add("gd_det_gate", "group_d", "gates", "bench_A_C_D_dd")
    add("gd_det_dmap_gpu", "group_d", "detector_parity_dd", "gpu", "A_map_abs_diff")

    # depth / range / TTC (KITTI replay) and app_test_v1
    for alias, kk in KITTI_KEYS.items():
        m = ["variants", kk, "metrics"]
        add(f"kt_{alias}_absrel", "kitti", *m, "distance", "abs_rel")
        add(f"kt_{alias}_ttc_mae", "kitti", *m, "ttc", "mae_s")
        add(f"kt_{alias}_fcw_f1", "kitti", *m, "fcw", "f1")
        add(f"kt_{alias}_fcw_recall", "kitti", *m, "fcw", "recall")
        add(f"kt_{alias}_fwpm", "kitti", *m, "fcw", "false_warnings_per_min")
    add("kt_range_chosen", "kitti", "decision_range", "chosen")
    add("kt_ttc_chosen", "kitti", "decision_ttc", "chosen")
    add("kt_fuc_replaces", "kitti", "decision_range", "verdict", KITTI_KEYS["fuc"], "replaces_base")
    add("kt_fuc_recall_ok", "kitti", "decision_range", "verdict", KITTI_KEYS["fuc"], "fcw_recall_ok")
    add("kt_v2m_replaces", "kitti", "decision_range", "verdict", KITTI_KEYS["v2m"], "replaces_base")
    add("kt_ekf_replaces", "kitti", "decision_ttc", "verdict", KITTI_KEYS["ekf"], "replaces_base")
    add("at_n_runs", "app_test", "n_runs")
    add("at_n_valid", "app_test", "n_valid")
    for alias, kk in APP_TEST_KEYS.items():
        add(f"at_fps_{alias}", "app_test", "configs", kk, "mean_valid", "fps_5_20min")

    # app FPS (app_fps_v1.json from the app_test branch)
    for var in APP_VARIANTS:
        add(f"app_{var}_fps", "app_fps", "variants", var, "fps_0_5min_mean")
        add(f"app_{var}_warn", "app_fps", "variants", var, "warn_rate_5_20min_mean")
        add(f"app_{var}_t10", "app_fps", "variants", var, "T10")
        add(f"app_{var}_t15", "app_fps", "variants", var, "T15")
        add(f"app_{var}_report_only", "app_fps", "variants", var, "report_only")
    add("a3_ceiling", "app_fps", "amendment_3", "ceiling_F0L_agree")
    add("a3_threshold", "app_fps", "amendment_3", "threshold")
    for c in ("F12L", "F12S", "F13"):
        add(f"a3_{c}_agree", "app_fps", "amendment_3", "candidates", c, "agree_rate_mean")
        add(f"a3_{c}_warn", "app_fps", "amendment_3", "candidates", c, "warn_rate_5_20min_mean")
        add(f"a3_{c}_pass", "app_fps", "amendment_3", "candidates", c, "pass")
    add("a3_F13_event_g3", "app_fps", "amendment_3", "variants", "F13", "gates", "event_G3")
    add("a2_noninf", "app_fps", "amendment_2", "decision", "G3_frame_noninferiority")
    add("a2_diff", "app_fps", "amendment_2", "decision", "F13_minus_F12L")
    add("concl_t10_pass", "app_fps", "conclusion", "targets", "T10", "pass")
    add("concl_t15_failed", "app_fps", "conclusion", "targets", "T15", "failed_for_all")
    add("concl_t15_best_variant", "app_fps", "conclusion", "targets", "T15", "best", "variant")
    add("concl_t15_best_fps", "app_fps", "conclusion", "targets", "T15", "best", "fps_0_5min_mean")
    add("concl_winner", "app_fps", "conclusion", "default_change", "winner_by_rule")
    add("concl_winner_warn", "app_fps", "conclusion", "default_change", "winner_warn_rate_5_20min_mean")
    add("tc_fps", "app_fps", "conclusion", "thermal_cap", "fps_0_5min_mean")
    add("tc_warn", "app_fps", "conclusion", "thermal_cap", "warn_rate_5_20min_mean")
    add("tc_f13_fps_delta", "app_fps", "conclusion", "thermal_cap", "vs", "F13", "fps_delta")
    add("tc_f13_warn_delta", "app_fps", "conclusion", "thermal_cap", "vs", "F13", "warn_rate_delta")
    for i in range(3):
        add(f"f12s_r{i + 1}_share", "app_fps", "conclusion", "f12s_thermal", "runs", i, "moderate_share")
        add(f"f12s_r{i + 1}_warn", "app_fps", "conclusion", "f12s_thermal", "runs", i, "warn_rate_5_20min")

    # phone vs teacher and phone vs PC models
    for vid, k in (("obj", "object_map50"), ("lane", "lane_agree"), ("range", "range_app")):
        for var in ("F0L", "F12L", "F12S", "F13"):
            add(f"lb_{var}_{vid}", "pvt", "layer_b", "variants", var, k, "value")
    for c in ("F12L", "F12S", "F13"):
        add(f"g_obj_{c}", "pvt", "gates", "object", "overall", c)
        add(f"g_lane_{c}", "pvt", "gates", "lane", "overall", c)
    add("g_range_v2m", "pvt", "gates", "range", "overall", "v2m")
    add("g_obj_thr", "pvt", "gates", "object", "rows", {"candidate": "F13"}, "threshold")
    add("g_lane_thr", "pvt", "gates", "lane", "rows", {"candidate": "F13"}, "threshold")
    for part in ("object", "lane", "range"):
        add(f"valid_{part}", "pvt", "fidelity_validity", part, "status")
        add(f"split_{part}_name", "pvt", "error_split", part, "largest", "name")
        add(f"split_{part}_value", "pvt", "error_split", part, "largest", "value")
    for alias, pid in (("app", "range_app_phone"), ("v2m", "range_v2m_phone")):
        add(f"rng_{alias}_delta", "pvpc", "comparisons", {"phone_id": pid}, "accuracy_delta", "delta")
        add(f"rng_{alias}_delta_ci", "pvpc", "comparisons", {"phone_id": pid}, "accuracy_delta", "ci95")
    return s


def collect(files, spec, repo):
    """Read every spec value. Returns (values, sources). Missing file or key -> Missing(reason); nothing is invented."""
    repo = Path(repo)
    entries = {fid: {"id": fid, "path": str(p), "status": "not requested", "keys": []} for fid, p in files.items()}
    loaded = {}
    values = {}
    for vid, fid, keys in spec:
        ent = entries.get(fid)
        if ent is None:
            values[vid] = Missing(f"unknown file id: {fid}")
            continue
        if fid not in loaded:
            path = Path(ent["path"])
            path = path if path.is_absolute() else repo / path
            try:
                loaded[fid] = json.loads(path.read_text(encoding="utf-8"))
                ent["status"] = "read"
            except FileNotFoundError:
                loaded[fid] = Missing(f"file not found: {ent['path']}")
                ent["status"] = "missing"
            except (OSError, ValueError) as exc:
                loaded[fid] = Missing(f"cannot read {ent['path']}: {exc}")
                ent["status"] = "unreadable"
        ks = key_str(keys)
        if ks not in ent["keys"]:
            ent["keys"].append(ks)
        data = loaded[fid]
        values[vid] = data if isinstance(data, Missing) else read_value(data, keys)
    sources = {
        "generator": "scripts/report/build_final_report.py",
        "rule": "numbers come from the JSON files below only; a missing file or key is written as 'chưa có số (reason)'",
        "files": list(entries.values()),
        "cited_md": CITED_MD,
        "unresolved": sorted(vid for vid, x in values.items() if isinstance(x, Missing)),
    }
    return values, sources


def derive(values):
    """Add values computed from the collected ones (gate threshold, mean and std over seeds, counts)."""
    d = dict(values)
    d["w640_gate_value"] = parse_gate(d.get("w640_gate"))
    f1s = [d.get(f"w640_s{s}_val_f1") for s in SEEDS]
    d["w640_mean"], d["w640_std"] = mean_std(f1s)
    passes = [d.get(f"w640_s{s}_pass") for s in SEEDS]
    d["w640_npass"] = sum(passes) if all(isinstance(p, bool) for p in passes) else Missing("a seed result is missing")
    gate, mean = d["w640_gate_value"], d["w640_mean"]
    d["w640_margin"] = mean - gate if is_number(mean) and is_number(gate) else Missing("a number is missing")
    return d


# ---------------------------------------------------------------- sections
def section_1(v, exists):
    winner = fmt_num(V(v, "concl_winner"))
    rows = [
        ["Object", "D1 (YOLOv8s ft960 theo README.md), 7 lớp", "yolo11n D-b 544x960 fp16 TFLite", "BDD100K 7 lớp: pedestrian, rider, car, truck, bus, motorcycle, bicycle"],
        ["Lane", "CLRNet-R18 (800x320)", "UFLDv2 student 800x320, QDQ trên HTP", "CLRNet là teacher. Student chạy trong app F13."],
        ["Depth/range + TTC/FCW", "FUc (range teacher), EKF-h (TTC)", "range=app (mặc định), V2-M (tùy chọn)", "TTC theo tỉ lệ box. Đo trên KITTI replay và clip A73."],
        ["App Android A73", "-", "AdasTest trên Galaxy A73 (SM-A736B)", f"Biến thể mặc định = {winner}"],
    ]
    return ["## 1. Tổng quan hệ thống", "",
            "Hệ thống dùng một camera, không dùng lidar. Báo cáo này gom số liệu từ các file JSON. Chỗ nào chưa có số thì ghi rõ lý do.", "",
            *table(["Khối", "Model PC (teacher)", "Model điện thoại", "Ghi chú"], rows), "",
            "Luồng xử lý: detector tìm vật thể, lane model tìm làn, range ước lượng khoảng cách, TTC tính thời gian va chạm, FCW cảnh báo.", ""]


def section_2(v, exists):
    rows = [
        ["Tham số", N(v, "d1pc_params"), N(v, "db_params")],
        ["GFLOPs (PC 960x960, điện thoại 544x960)", N(v, "d1pc_gflops", 2), N(v, "db_gflops", 2)],
        ["Kích thước file (MB)", N(v, "d1pc_size_mb", 2), N(v, "db_size_mb", 2)],
        ["mAP50 BDD val, ultralytics val", N(v, "d1_map50"), N(v, "db_map50")],
        ["mAP50-95 BDD val, ultralytics val", N(v, "d1_map50_95"), N(v, "db_map50_95")],
        ["mAP50 BDD val, script layer A (95% CI)", f"{N(v, 'bdd_teacher_map50')} {CI(v, 'bdd_teacher_map50_ci')}", f"{N(v, 'bdd_phone_map50')} {CI(v, 'bdd_phone_map50_ci')}"],
        ["Độ trễ p50 (ms)", N(v, "d1pc_p50", 2), N(v, "db_p50", 2)],
        ["Độ trễ p95 (ms)", N(v, "d1pc_p95", 2), N(v, "db_p95", 2)],
    ]
    out = ["## 2. Object", "",
           "### 2.1 Teacher D1", "",
           f"D1 đạt sanity check: mAP50 {N(v, 'd1_map50')}, mAP50-95 {N(v, 'd1_map50_95')} trên BDD val, 7 lớp, imgsz 960. Kết quả: {fmt_verdict(V(v, 'd1_pass'))}.",
           f"sha256 của D1: `{N(v, 'd1_sha')}`.",
           "Hai cách chấm (ultralytics val và script layer A) cho số khác nhau. Không trộn hai cách trong một phép so.", "",
           "### 2.2 Model điện thoại E5 D-b", "",
           *table(["Chỉ số", "D1 trên PC", "D-b trên điện thoại"], rows), "",
           "PC đo forward của mạng trên RTX 5060 Ti, không gồm tiền xử lý và hậu xử lý. Điện thoại đo `det_ms` trong app (F13). Không so thẳng hai độ trễ này.",
           f"Chênh mAP50 điện thoại trừ PC (script layer A): {fmt_num(V(v, 'obj_delta'), 4, signed=True)}, 95% CI {CI(v, 'obj_delta_ci')}.",
           f"Tỉ lệ PC / điện thoại: tham số {N(v, 'obj_params_ratio', 2)}, GFLOPs {N(v, 'obj_gflops_ratio', 2)}, kích thước {N(v, 'obj_size_ratio', 2)}.", "",
           "### 2.3 Gate G1 và thử nghiệm O2", "",
           f"Gate G1: mAP50 TFLite fp16 trên BDD val, 7 lớp, phải đạt {N(v, 'o2_threshold')} hoặc hơn.", "",
           *table(["Thử nghiệm", "mAP50", "G1"], [
               ["D-b 544x960 (TFLite fp16)", N(v, "db_map50"), fmt_verdict(V(v, "db_g1_pass"))],
               ["O2 448x800 distill (last.pt, val 448x800)", N(v, "o2_value"), fmt_verdict(V(v, "o2_g1"))],
           ]), "",
           f"O2 là kết quả âm. last.pt đạt {N(v, 'o2_value')}, best.pt đạt {N(v, 'o2_best_pt')}, cả hai thấp hơn {N(v, 'o2_threshold')}. Không dùng O2.", ""]
    return out + chart_lines(CHARTS["obj"], exists) + [""]


def section_3(v, exists):
    clr = [
        ["CULane VAL F1 (3 seed, trung bình ± std)", f"{N(v, 'clr_val_mean', 2)} ± {N(v, 'clr_val_std', 2)}"],
        ["CULane test F1 (3 seed, trung bình ± std)", f"{N(v, 'clr_test_mean', 2)} ± {N(v, 'clr_test_std', 2)}"],
        ["CULane test F1 trong paper", f"{CITED['clrnet_paper_f1']:.2f}"],
        ["Độ trễ PC p50 (ms, forward, RTX 5060 Ti)", N(v, "clr_pc_p50", 2)],
        ["Tham số", N(v, "clr_pc_params")],
        ["Kích thước file (MB)", N(v, "clr_pc_size_mb", 2)],
    ]
    agree = [[var, N(v, f"lb_{var}_lane")] for var in ("F0L", "F12L", "F12S", "F13")]
    seeds = []
    for sd in SEEDS:
        f = f"w640_s{sd}"
        seeds.append([str(sd), N(v, f"{f}_best_epoch"), N(v, f"{f}_val_f1", 4), fmt_verdict(V(v, f"{f}_pass")), N(v, f"{f}_qdq_f1", 4), N(v, f"{f}_test_used")])
    gate = N(v, "w640_gate_value", 6)
    out = ["## 3. Lane", "",
           "### 3.1 Teacher CLRNet-R18", "",
           *table(["Chỉ số", "Giá trị"], clr), "",
           "Số CULane test chạy ở Task 2 (nguồn: `lane_seed_results.json`; paper theo `Bao_cao_Lane_Task2_FA26AI71.md`). Báo cáo này không chạy lại test.", "",
           "### 3.2 Student UFLDv2 800x320 (chạy trong F13)", "",
           *table(["Chỉ số", "Giá trị", "Nguồn"], [
               ["VAL F1, QDQ u16 per-channel, chưa lọc", f"{CITED['student800_val_f1_raw']:.4f}", "app_fps_integration_issues.md (trích)"],
               ["VAL F1 sau LaneCleaner v3", f"{CITED['student800_val_f1_cleaner_v3']:.6f}", "app_fps_integration_issues.md (trích)"],
               ["Gate VAL F1", f">= {gate}", "w640_seed17_summary.json (cùng gate)"],
               ["G1 parity trên app, sau Cv2BilinearResize (HTP)", f"{CITED['student800_g1_app']:.3f}", "app_fps_integration_issues.md (trích)"],
               ["G1 parity strict, 300 ảnh CULane val", f"{N(v, 'gd_student_g1')} ({fmt_verdict(V(v, 'gd_student_pass'))})", "group_d_v1.json"],
               ["G1 parity strict của CLRNet RFS", f"{N(v, 'gd_rfs_g1')} ({fmt_verdict(V(v, 'gd_rfs_pass'))})", "group_d_v1.json"],
               ["Tham số (gồm scale và zero point QDQ)", N(v, "stu_params"), "phone_vs_pc_models.json"],
               ["Kích thước file (MB)", N(v, "stu_size_mb", 2), "phone_vs_pc_models.json"],
               ["Độ trễ lane trên điện thoại p50 (ms)", N(v, "stu_p50", 2), "phone_vs_pc_models.json"],
           ]), "",
           "Mức đồng ý với CLRNet trên PC (G3_frame, clip A73, trung bình 3 run):", "",
           *table(["Biến thể", "Agree rate"], agree), "",
           "F0L là CLRNet chạy trên điện thoại. Agree rate đo mức giống teacher, không đo độ đúng: clip A73 không có nhãn.", "",
           "### 3.3 Student 640x256, 3 seed (bằng chứng yếu)", "",
           *table(["Seed", "Epoch tốt nhất", "VAL full F1", "Gate", "VAL F1 sau QDQ", "test_used"], seeds), "",
           f"Gate: VAL full F1 >= {gate}.",
           f"Bằng chứng yếu. {fmt_num(V(v, 'w640_npass'))}/3 seed đạt gate. Trung bình {N(v, 'w640_mean')} ± {N(v, 'w640_std')}, hơn gate {N(v, 'w640_margin')}. Độ lệch giữa các seed lớn hơn khoảng hơn đó.",
           "CULane test chưa được dùng cho student này.", ""]
    return out


def section_4(v, exists):
    labels = [("base", "range=app, TTC=app (gốc)"), ("ekf", "range=app, TTC=EKF-h"), ("ls5", "range=app, TTC=ls5"),
              ("fuc", "range=FUc, TTC=app"), ("v2m", "range=V2-M, TTC=app"), ("best", "range=V2-M, TTC=EKF-h (BEST)")]
    rows = [[lab, N(v, f"kt_{a}_absrel"), N(v, f"kt_{a}_ttc_mae", 2), N(v, f"kt_{a}_fcw_f1"), N(v, f"kt_{a}_fcw_recall"), N(v, f"kt_{a}_fwpm", 2)] for a, lab in labels]
    app_rows = [["lane tắt", N(v, "at_fps_off", 2)], ["CLRNet RFS (CPU)", N(v, "at_fps_rfs", 2)],
                ["student UFLDv2 (GPU)", N(v, "at_fps_student", 2)], ["CLRNet RFS với detector D-d", N(v, "at_fps_a4", 2)]]
    out = ["## 4. Depth/range + TTC/FCW", "",
           "### 4.1 KITTI replay (16 sequence)", "",
           *table(["Cấu hình", "AbsRel", "TTC MAE (s)", "FCW F1", "FCW recall", "Cảnh báo sai / phút"], rows), "",
           f"Quyết định theo luật đã đăng ký: range chọn `{N(v, 'kt_range_chosen')}`, TTC chọn `{N(v, 'kt_ttc_chosen')}`.",
           f"V2-M thay range=app: {fmt_verdict(V(v, 'kt_v2m_replaces'))}. EKF-h thay TTC gốc: {fmt_verdict(V(v, 'kt_ekf_replaces'))}.",
           f"FUc có AbsRel thấp nhất ({N(v, 'kt_fuc_absrel')}) nhưng thay range=app: {fmt_verdict(V(v, 'kt_fuc_replaces'))}, vì FCW recall không đạt ({fmt_verdict(V(v, 'kt_fuc_recall_ok'))}).",
           f"EKF-h đưa TTC MAE từ {N(v, 'kt_base_ttc_mae', 2)} s xuống {N(v, 'kt_ekf_ttc_mae', 2)} s.",
           "Trên KITTI v2 (dev/eval), CI95 của chênh lệch chứa 0 ở các so sánh lead và FUc, nên kết luận là chưa phân biệt (trích `app_test_v1.md`). Mặc định không đổi.", "",
           "### 4.2 app_test_v1 trên điện thoại A73", "",
           f"{N(v, 'at_n_valid')} run hợp lệ trên {N(v, 'at_n_runs')} run. FPS trung bình phút 5-20, nhóm A:", "",
           *table(["Cấu hình lane", "FPS phút 5-20"], app_rows), "",
           "Khoảng cách đo trên A73 chỉ mang tính định tính: camera điện thoại chưa hiệu chuẩn (trích `app_test_v1.md`).", ""]
    return out + chart_lines(CHARTS["depth"], exists) + [""]


def section_5(v, exists):
    rows = []
    for var in APP_VARIANTS:
        ro = V(v, f"app_{var}_report_only") is True
        t10 = "chỉ báo cáo (1 run)" if ro else fmt_verdict(V(v, f"app_{var}_t10"))
        t15 = "chỉ báo cáo (1 run)" if ro else fmt_verdict(V(v, f"app_{var}_t15"))
        rows.append([var, N(v, f"app_{var}_fps", 2), N(v, f"app_{var}_warn", 2), t10, t15])
    a3 = [[c, N(v, f"a3_{c}_agree", 4), N(v, f"a3_{c}_warn", 2), fmt_verdict(V(v, f"a3_{c}_pass"))] for c in ("F12L", "F12S", "F13")]
    t10_pass = V(v, "concl_t10_pass")
    t10_text = ", ".join(t10_pass) if isinstance(t10_pass, list) else fmt_num(t10_pass)
    out = ["## 5. FPS của app trên A73", "",
           "Số lấy từ `app_fps_v1.json` của nhánh app_test (mới hơn nhánh này). Mỗi biến thể có 3 run hợp lệ, chạy bằng pin, 1200 s. Riêng F11U chỉ có 1 run.", "",
           *table(["Biến thể", "FPS phút 0-5", "warn_rate phút 5-20", "T10 (>= 10)", "T15 (>= 15)"], rows), "",
           "### 5.1 Amendment 2 và 3", "",
           f"Ngưỡng agree của luật đổi mặc định = agree(F0L) − 0.05 = {N(v, 'a3_ceiling')} − 0.05 = {N(v, 'a3_threshold')}.", "",
           *table(["Biến thể", "Agree rate (G3_frame)", "warn_rate phút 5-20", "Luật đổi mặc định"], a3), "",
           f"Amendment 2: agree(F13) − agree(F12L) = {fmt_num(V(v, 'a2_diff'), 4, signed=True)}. Không kém hơn F12L: {fmt_verdict(V(v, 'a2_noninf'))}.",
           f"G3 theo sự kiện của F13: {fmt_verdict(V(v, 'a3_F13_event_g3'))}. Với F12L và F13 gate này được thay bằng G3_frame.", "",
           "### 5.2 Kết luận", "",
           f"- T10 (warn_rate >= 10): đạt ở {t10_text}.",
           f"- T15 (FPS >= 15): {all_failed_text(V(v, 'concl_t15_failed'))}. Tốt nhất: {N(v, 'concl_t15_best_variant')} với {N(v, 'concl_t15_best_fps', 2)}.",
           f"- Mặc định đổi theo luật amendment 3: **{N(v, 'concl_winner')}** (warn_rate {N(v, 'concl_winner_warn', 2)}). Mặc định app = {N(v, 'concl_winner')}.",
           f"- Giới hạn nhiệt: F11U không giới hạn đạt {N(v, 'tc_fps', 2)} FPS và warn_rate {N(v, 'tc_warn', 2)}. So với F13: +{N(v, 'tc_f13_fps_delta', 2)} FPS, +{N(v, 'tc_f13_warn_delta', 2)} warn_rate. F11U chỉ có 1 run.",
           f"- F12S thấp hơn T10 vì nhiệt: tỉ lệ mẫu MODERATE {N(v, 'f12s_r1_share', 1, pct=True)}, {N(v, 'f12s_r2_share', 1, pct=True)}, {N(v, 'f12s_r3_share', 1, pct=True)} cho ba run, warn_rate {N(v, 'f12s_r1_warn', 2)}, {N(v, 'f12s_r2_warn', 2)}, {N(v, 'f12s_r3_warn', 2)}. Chỉ 3 run, nên đây là tương quan chưa kiểm định.", ""]
    return out + chart_lines(CHARTS["fps"], exists) + [""]


def section_6(v, exists):
    layer_a = [["teacher so với GT (accuracy)", f"{N(v, 'bdd_teacher_map50')} {CI(v, 'bdd_teacher_map50_ci')}"],
               ["phone replica so với GT (accuracy)", f"{N(v, 'bdd_phone_map50')} {CI(v, 'bdd_phone_map50_ci')}"],
               ["phone replica so với teacher (fidelity)", f"{N(v, 'bdd_fid_map50')} {CI(v, 'bdd_fid_map50_ci')}"]]
    layer_b = [[var, N(v, f"lb_{var}_obj"), N(v, f"lb_{var}_lane"), N(v, f"lb_{var}_range")] for var in ("F0L", "F12L", "F12S", "F13")]
    gates = [["object", "fidelity mAP50 >= mặc định − 0.02", *[f"{c}: {fmt_verdict(V(v, f'g_obj_{c}'))}" for c in ("F12L", "F12S", "F13")]],
             ["lane", "G3_frame >= F0L − 0.05", *[f"{c}: {fmt_verdict(V(v, f'g_lane_{c}'))}" for c in ("F12L", "F12S", "F13")]],
             ["range", "AbsRel <= mặc định × 1.10", f"V2-M: {fmt_verdict(V(v, 'g_range_v2m'))}", "-", "-"]]
    split = [[p, N(v, f"split_{p}_name"), N(v, f"split_{p}_value")] for p in ("object", "lane", "range")]
    valid = [[p, N(v, f"valid_{p}")] for p in ("object", "lane", "range")]
    pc = [
        ["Object: D1 PC → D-b điện thoại", f"{N(v, 'obj_params_ratio', 2)} lần ít tham số hơn", f"{N(v, 'obj_gflops_ratio', 2)} lần ít GFLOPs hơn", f"mAP50 {fmt_num(V(v, 'obj_delta'), 4, signed=True)} {CI(v, 'obj_delta_ci')}"],
        ["Lane: CLRNet PC → student điện thoại", f"{N(v, 'clr_pc_params')} → {N(v, 'stu_params')} tham số", f"độ trễ PC p50 {N(v, 'clr_pc_p50', 2)} ms, điện thoại p50 {N(v, 'stu_p50', 2)} ms", "agree rate trên CULane VAL: chưa có số (thiếu `lane_layer_a.json`)"],
        ["Range: FUc → range=app", "không có tham số học", "-", f"AbsRel {fmt_num(V(v, 'rng_app_delta'), 4, signed=True)} {CI(v, 'rng_app_delta_ci')}"],
        ["Range: FUc → V2-M", "không có tham số học", "-", f"AbsRel {fmt_num(V(v, 'rng_v2m_delta'), 4, signed=True)} {CI(v, 'rng_v2m_delta_ci')}"],
    ]
    out = ["## 6. Điện thoại so với teacher và so với model PC", "",
           "### 6.1 Điện thoại so với teacher", "",
           "Fidelity là mức đồng ý với teacher, không phải độ đúng. Clip A73 không có nhãn.", "",
           "Lớp A, object, BDD val 10000 ảnh, mAP50 (95% CI):", "",
           *table(["Phép đo", "mAP50"], layer_a), "",
           "Lớp B, clip A73, trung bình 3 run mỗi biến thể:", "",
           *table(["Biến thể", "Object mAP50 vs teacher", "Lane agree vs CLRNet", "Range AbsRel vs FUc (range=app)"], layer_b), "",
           "Cột range của V2-M trên A73 trống: không box nào có `v2m_m` hợp lệ trong cột điện thoại, nên chưa có số.", "",
           "Gate theo giao thức đã đăng ký:", "",
           *table(["Phần", "Luật", "Kết quả 1", "Kết quả 2", "Kết quả 3"], gates), "",
           f"Ngưỡng object trên A73: {N(v, 'g_obj_thr')}. Ngưỡng lane: {N(v, 'g_lane_thr')}.",
           "Kiểm tra hiệu lực (Spearman giữa fidelity và accuracy theo segment) chưa tính được, nên các gate trên chỉ mang tính mô tả:", "",
           *table(["Phần", "Trạng thái"], valid), "",
           "Khoảng cách lớn nhất trong phân rã lỗi (đơn vị theo metric của từng phần):", "",
           *table(["Phần", "Thành phần lớn nhất", "Giá trị"], split), "",
           "### 6.2 Điện thoại so với model PC", "",
           *table(["So sánh", "Quy mô", "Tốc độ", "Độ chính xác"], pc), "",
           "CI của chênh lệch gộp hai CI nguồn theo cách thận trọng, nên rộng hơn CI ghép cặp.", ""]
    return out + chart_lines(CHARTS["pvt"], exists) + [""]


def gate_rows(v):
    thr = N(v, "o2_threshold")
    gate = V(v, "w640_gate_value")
    gate_s = N(v, "w640_gate_value", 6)
    raw_ok = ge(CITED["student800_val_f1_raw"], gate)
    npass = fmt_num(V(v, "w640_npass"))
    rows = [
        ["Object", "D1 sanity (mAP50 BDD val, 7 lớp)", fmt_verdict(V(v, "d1_pass")), f"mAP50 {N(v, 'd1_map50')}", "d1_sanity.json"],
        ["Object", f"E5 D-b G1: mAP50 TFLite fp16 >= {thr}", fmt_verdict(V(v, "db_g1_pass")), N(v, "db_map50"), "D-b/result.json"],
        ["Object", f"O2 448x800 distill G1 >= {thr}", fmt_verdict(V(v, "o2_g1")), N(v, "o2_value"), "O2_s17.json"],
        ["Object", "Parity detector điện thoại và replica (A, C, D)", fmt_verdict(V(v, "gd_det_gate")), f"A_map_abs_diff GPU {N(v, 'gd_det_dmap_gpu')}", "group_d_v1.json"],
        ["Object", "Fidelity trên A73: F13 >= F0L − 0.02", fmt_verdict(V(v, "g_obj_F13")), f"F13 {N(v, 'lb_F13_obj')}, ngưỡng {N(v, 'g_obj_thr')}", "phone_vs_teacher_v1_report.json"],
        ["Lane", f"Student 800x320 VAL F1 >= {gate_s}", fmt_verdict(raw_ok), f"{CITED['student800_val_f1_raw']:.4f}", "app_fps_integration_issues.md"],
        ["Lane", "Student 800x320 G1 parity strict", fmt_verdict(V(v, "gd_student_pass")), N(v, "gd_student_g1"), "group_d_v1.json"],
        ["Lane", f"Student 640x256 VAL F1 >= {gate_s} (3 seed)", f"{npass}/3 PASS", f"{N(v, 'w640_mean')} ± {N(v, 'w640_std')}", "w640_seed*_summary.json"],
        ["Lane", "G3_frame: F13 >= F0L − 0.05 (amendment 3)", fmt_verdict(V(v, "g_lane_F13")), f"F13 {N(v, 'lb_F13_lane')}, ngưỡng {N(v, 'g_lane_thr')}", "phone_vs_teacher_v1_report.json"],
        ["Lane", "G3 theo sự kiện của F13 (chỉ báo cáo)", fmt_verdict(V(v, "a3_F13_event_g3")), "thay bằng G3_frame", "app_fps_v1.json"],
        ["Range", "V2-M thay range=app trên KITTI replay", fmt_verdict(V(v, "kt_v2m_replaces")), f"AbsRel {N(v, 'kt_v2m_absrel')} so với {N(v, 'kt_base_absrel')}", "kitti_replay_v1.json"],
        ["Range", "FUc thay range=app trên KITTI replay", fmt_verdict(V(v, "kt_fuc_replaces")), f"AbsRel {N(v, 'kt_fuc_absrel')}, FCW recall {fmt_verdict(V(v, 'kt_fuc_recall_ok'))}", "kitti_replay_v1.json"],
        ["TTC", "EKF-h thay TTC gốc", fmt_verdict(V(v, "kt_ekf_replaces")), f"MAE {N(v, 'kt_base_ttc_mae', 2)} s → {N(v, 'kt_ekf_ttc_mae', 2)} s", "kitti_replay_v1.json"],
        ["Range", "V2-M so với app trên A73 (AbsRel vs FUc)", fmt_verdict(V(v, "g_range_v2m")), "cột v2m_m trống trong run điện thoại", "phone_vs_teacher_v1_report.json"],
        ["App", "T10: warn_rate phút 5-20 >= 10 (F13)", fmt_verdict(V(v, "app_F13_t10")), N(v, "app_F13_warn", 2), "app_fps_v1.json"],
        ["App", "T15: FPS phút 0-5 >= 15 (F13)", fmt_verdict(V(v, "app_F13_t15")), N(v, "app_F13_fps", 2), "app_fps_v1.json"],
        ["App", "Luật đổi mặc định, amendment 3 (F13)", fmt_verdict(V(v, "a3_F13_pass")), f"agree {N(v, 'a3_F13_agree')}, warn_rate {N(v, 'a3_F13_warn', 2)}", "app_fps_v1.json"],
    ]
    return rows


def section_7(v, exists):
    return ["## 7. Bảng gate", "",
            "PASS và FAIL theo luật đã đăng ký trước khi chạy. Các luật không được nới.", "",
            *table(["Phần", "Gate", "Kết quả", "Số liệu", "Nguồn"], gate_rows(v)), ""]


def section_8(v, exists):
    return ["## 8. Việc còn mở", "",
            "### Cần điện thoại", "",
            "- Chạy range=V2-M trên A73: cột `v2m_m` trống ở mọi run hiện có, nên chưa có số AbsRel của V2-M trên clip A73.",
            f"- T15 chưa đạt: tốt nhất là {N(v, 'concl_t15_best_variant')} với {N(v, 'concl_t15_best_fps', 2)} FPS (cần >= 15). F14 (thermal app_v10) chưa chạy.",
            "- Chạy lại LiteRT 2.x có tính I/O (mục 14 trong `app_fps_integration_issues.md`).", "",
            "### Cần nhãn", "",
            "- Clip A73 không có nhãn. Mọi số trên A73 là fidelity với teacher, không phải accuracy.",
            "- `lane_layer_a.json` chưa có: chưa đo agree rate của student so với teacher trên CULane VAL, nên chưa tách được lỗi capacity của lane.",
            "- Spearman giữa fidelity và accuracy chưa tính được vì nguồn chỉ có số cấp tập, không có số theo segment.",
            "- Cohen's kappa người và agent chưa có (trích `stale_numbers.md`).", "",
            "### Test chỉ mở một lần, chưa chạy", "",
            f"- CULane test cho student: chưa chạy (`test_used` = {N(v, 'w640_s17_test_used')}, {N(v, 'w640_s29_test_used')}, {N(v, 'w640_s43_test_used')} cho ba seed 640x256).",
            "- BDD100K test: chưa mở, giữ nguyên cho lần đánh giá cuối.", ""]


SECTIONS = [section_1, section_2, section_3, section_4, section_5, section_6, section_7, section_8]


def build_report(values, chart_exists=None):
    """Assemble the markdown. `values` maps value id -> number/str/list or Missing; absent ids read as missing."""
    v = derive(values)
    lines = ["# Báo cáo cuối FA26AI71: hệ hỗ trợ lái xe bằng camera", "",
             "File này do `scripts/report/build_final_report.py` sinh ra. Danh sách file nguồn và key đã đọc nằm trong `sources.json`.", ""]
    for fn in SECTIONS:
        lines += fn(v, chart_exists)
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------- DOCX
def python_has_docx(py) -> bool:
    try:
        return subprocess.run([str(py), "-c", "import docx"], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def find_converter(repo):
    found = sorted(Path(repo).glob("docs/reports/**/md_to_docx.py"), key=lambda p: ("review2" not in p.parts, str(p)))
    return found[0] if found else None


def write_docx_fallback(md_text, out_path):
    from docx import Document

    doc = Document()
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set(":- ") for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
                t.style = "Table Grid"
                for r, cells in enumerate(rows):
                    for c, cell in enumerate(cells):
                        t.cell(r, c).text = cell
            continue
        if ln.startswith("#"):
            doc.add_heading(ln.lstrip("#").strip(), level=min(len(ln) - len(ln.lstrip("#")), 4))
        elif ln.startswith("- "):
            doc.add_paragraph(ln[2:], style="List Bullet")
        elif ln.strip():
            doc.add_paragraph(ln)
        i += 1
    doc.save(out_path)


def make_docx(md_path, repo, venv_dir):
    """Write the DOCX next to the markdown. Returns (ok, message)."""
    md_path = Path(md_path)
    venv = Path(venv_dir)
    candidates = [Path(sys.executable)] + [p for p in (venv / "Scripts" / "python.exe", venv / "bin" / "python") if p.exists()]
    py = next((p for p in candidates if python_has_docx(p)), None)
    if py is None:
        return False, f"DOCX skipped: python-docx is not installed in {sys.executable} or in {venv}"
    conv = find_converter(repo)
    cmd = [str(py), str(conv), str(md_path)] if conv else [str(py), str(Path(__file__).resolve()), "--docx-only", str(md_path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"DOCX skipped: {exc}"
    out = md_path.with_suffix(".docx")
    if r.returncode != 0 or not out.exists():
        return False, f"DOCX failed (exit {r.returncode}): {r.stderr.strip()[-300:]}"
    return True, f"DOCX written with {conv if conv else 'built-in fallback'} using {py}"


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=".", help="repo root; relative file paths resolve here")
    ap.add_argument("--out-dir", default="docs/reports/final")
    ap.add_argument("--name", default="bao_cao_cuoi_FA26AI71")
    ap.add_argument("--file", action="append", default=[], metavar="ID=PATH", help="override a source path, e.g. app_fps=E:/x/app_fps_v1.json")
    ap.add_argument("--venv", default=os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "lane_phone/venv", help="fallback venv that may hold python-docx")
    ap.add_argument("--no-docx", action="store_true")
    ap.add_argument("--docx-only", metavar="MD", help="write the DOCX of an existing markdown with the built-in writer and exit")
    args = ap.parse_args(argv)

    if args.docx_only:
        md = Path(args.docx_only)
        write_docx_fallback(md.read_text(encoding="utf-8"), md.with_suffix(".docx"))
        return 0

    files = dict(FILES)
    for item in args.file:
        fid, _, path = item.partition("=")
        if fid not in files or not path:
            ap.error(f"--file expects a known ID=PATH, got {item!r}")
        files[fid] = path
    repo = Path(args.repo).resolve()
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else repo / out_dir

    values, sources = collect(files, build_spec(), repo)
    sources = {"params": {"repo": args.repo, "out_dir": args.out_dir, "name": args.name, "overrides": args.file, "venv": args.venv}, **sources}
    exists = {rel for items in CHARTS.values() for rel, _ in items if (repo / "docs" / "reports" / rel).exists()}
    md_text = build_report(values, exists)

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{args.name}.md"
    md_path.write_text(md_text, encoding="utf-8")
    (out_dir / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    docx_msg = "skipped by --no-docx"
    if not args.no_docx:
        _, docx_msg = make_docx(md_path, repo, args.venv)
    summary = {"md": str(md_path), "values": len(values), "unresolved": len(sources["unresolved"]),
               "files_missing": [f["id"] for f in sources["files"] if f["status"] in ("missing", "unreadable")], "docx": docx_msg}
    print(json.dumps(summary, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
