"""Layer A (labeled set) of the lane part of phone_vs_teacher_v1: UFLDv2 student vs CLRNet teacher on CULane VAL with the G3_frame metric.

Registered protocol: docs/reports/app/phone_vs_teacher_v1.json (layer_A_labeled.lane): CULane VAL 9,675 images, student vs teacher with the
G3_frame metric of scripts/phone/score_g3_frame.py (parse_lanes is not used here; frame_agree and summarize are imported, not copied).
CULane TEST is never read: the script refuses a list whose file name contains the word "test".

Both inputs are prediction folders that already exist (no model is run). Each folder holds one CULane `<list entry without .jpg>.lines.txt`
per image: one lane per line, "x y x y ...", pixels of the 1640x590 image. For every image of the list, the ego pair of the student
(nearest lane left / right of the image centre at y_ref = crop_top + 0.85 * crop_h) is compared with the teacher's: a side agrees when the mean |dx|
over the shared rows is <= 0.04 * 1640 px; both sides absent agrees, one absent disagrees; an image agrees when both sides agree.
Geometry as the registered run: image 1640x590, crop top 0, crop height 590 (y_ref = 501.5). CI = percentile bootstrap over images
(2000 resamples, seed 17, 95%), the same resamples for agree / left / right.

  python scripts/eval/lane_layer_a.py --student-dir <ADAS_D_ROOT>/FA26AI71_lane_student/qdq_val/u16_pc_clean_v3/predictions \
      --teacher-dir <CLRNet VAL predictions dir> --list "<ADAS_DATA_ROOT>/canonical/CULane/list/val.txt" \
      --out <ADAS_EVAL_ROOT>/lane_layer_a.json

Defaults: --student-dir is the QDQ u16-pc + cleaner v3 run (VAL F1 0.774805, <ADAS_D_ROOT>/FA26AI71_lane_student/qdq_val/u16_pc_clean_v3/eval.json);
--list is the CULane val list. --teacher-dir has no default. A candidate found on disk (not verified here): <ADAS_D_ROOT>/FA26AI71_lane_curve/export/rfs_app_val/predictions
(its meta.json says model clrnet-r18.onnx, 800x320, 9,675 images of list/val.txt); check its sha256 against the lane teacher
<ADAS_TEST_DATA>/models/models/clrnet-r18.onnx before relying on it.

Exit codes: 0 done; 2 bad input (test list, missing student folder, prediction files missing for some images unless --missing-as-empty,
malformed lines.txt); 3 the CLRNet VAL predictions do not exist (teacher folder absent or without any .lines.txt of the list).

Pure functions (numpy only): lines_txt_to_lanes, list_to_relpaths, score_images, bootstrap_ci, layer_a. Output JSON indent 1 with a "params"
block; a one-line JSON summary is printed.
"""

import os
import argparse
import json
import re
import sys
from pathlib import Path, PurePosixPath

import numpy as np

HERE = Path(__file__).resolve().parent
PHONE_SCRIPTS = HERE.parent / "phone"
sys.path.insert(0, str(PHONE_SCRIPTS))
import score_g3_frame as g3  # noqa: E402

IMG_W, IMG_H = 1640, 590
CROP_TOP, CROP_H = 0, 590
BOOT_N = 2000
BOOT_SEED = 17
EXPECTED_VAL_IMAGES = 9675
DEFAULT_STUDENT = os.environ.get("ADAS_D_ROOT", "local_data/FA26AI71_") + "lane_student/qdq_val/u16_pc_clean_v3/predictions"
DEFAULT_LIST = os.path.join(os.environ.get("ADAS_DATA_ROOT", "local_data/data"), "canonical/CULane/list/val.txt")
DEFAULT_OUT = os.path.join(os.environ.get("ADAS_EVAL_ROOT", "local_data/week_runs/eval"), "lane_layer_a.json")
METRICS = ("agree_rate", "left_rate", "right_rate")
_TEST_WORD = re.compile(r"(^|[^a-z])test([^a-z]|$)", re.IGNORECASE)


# ---------------------------------------------------------------- pure functions

def lines_txt_to_lanes(text):
    """CULane .lines.txt text -> list of (N, 2) float arrays (x, y), each sorted by y descending (as score_g3_frame.parse_lanes).

    One lane per line, "x y x y ...". Blank lines are skipped, and so are lanes with fewer than 2 points. An odd number of numbers on a line
    raises ValueError (a truncated file must not be scored as a shorter lane).
    """
    lanes = []
    for i, line in enumerate((text or "").splitlines(), 1):
        tok = line.split()
        if not tok:
            continue
        if len(tok) % 2:
            raise ValueError(f"line {i}: odd number of values ({len(tok)})")
        a = np.array([float(t) for t in tok], dtype=float).reshape(-1, 2)
        if len(a) < 2:
            continue
        lanes.append(a[np.argsort(-a[:, 1], kind="stable")])
    return lanes


def list_to_relpaths(text):
    """CULane list text ("/driver_x/clip.MP4/00020.jpg [labels]") -> ["driver_x/clip.MP4/00020.lines.txt", ...]; blank lines are skipped."""
    out = []
    for line in (text or "").lstrip("\ufeff").splitlines():
        tok = line.split()
        if not tok:
            continue
        p = PurePosixPath(tok[0].lstrip("/"))
        out.append(str(p.with_suffix(".lines.txt")))
    return out


def score_images(student_lanes, teacher_lanes):
    """[{"left", "right", "agree"}] per image: G3_frame (frame_agree of score_g3_frame) of student vs teacher on the CULane crop."""
    if len(student_lanes) != len(teacher_lanes):
        raise ValueError("student and teacher lane lists differ in length")
    return [g3.frame_agree(s, t, IMG_W, IMG_H, CROP_TOP, CROP_H) for s, t in zip(student_lanes, teacher_lanes)]


def bootstrap_ci(flags, n_boot=BOOT_N, seed=BOOT_SEED, chunk=250):
    """95% percentile bootstrap CI of the mean over rows (images). flags: (n,) or (n, k) 0/1 array.

    Returns [[lo, hi], ...] with one pair per column (the columns share the resamples), or None when n == 0.
    """
    f = np.asarray(flags, dtype=float)
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    n, k = f.shape
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty((n_boot, k))
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        means[s:s + m] = f[rng.integers(0, n, size=(m, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return [[float(a), float(b)] for a, b in zip(lo, hi)]


def layer_a(rows):
    """{"n", "agree_rate", "left_rate", "right_rate", "ci95": {metric: [lo, hi]}} from per-image rows (score_images output)."""
    s = g3.summarize(rows)
    flags = np.array([[r["agree"], r["left"], r["right"]] for r in rows], dtype=float).reshape(-1, 3)
    ci = bootstrap_ci(flags)
    s["ci95"] = {m: (ci[i] if ci else None) for i, m in enumerate(METRICS)}
    return s


# ---------------------------------------------------------------- files

def has_test_word(path):
    return bool(_TEST_WORD.search(Path(path).name))


def read_lanes_dir(pred_dir, relpaths, missing_as_empty=False):
    """([lanes per relpath], [relpaths without a file]). A missing file is [] lanes only with missing_as_empty, else it is just reported."""
    pred_dir = Path(pred_dir)
    lanes, missing = [], []
    for rel in relpaths:
        p = pred_dir / rel
        if p.is_file():
            try:
                lanes.append(lines_txt_to_lanes(p.read_text(encoding="utf-8")))
            except ValueError as e:
                raise ValueError(f"{p}: {e}") from e
        else:
            missing.append(rel)
            lanes.append([])
    return lanes, missing


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student-dir", default=DEFAULT_STUDENT, help="student VAL predictions (<dir>/<list entry>.lines.txt)")
    ap.add_argument("--teacher-dir", required=True, help="CLRNet VAL predictions (same layout)")
    ap.add_argument("--list", default=DEFAULT_LIST, help="CULane val list (never the test list)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--missing-as-empty", action="store_true",
                    help="treat an image without a .lines.txt as 'no lanes' instead of exit 2 (the count is reported either way)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    list_path = Path(a.list)
    if has_test_word(list_path):
        print(f"refusing list {list_path}: CULane test is not used, only VAL", file=sys.stderr)
        return 2
    if not list_path.is_file():
        print(f"list not found: {list_path}", file=sys.stderr)
        return 2
    rels = list_to_relpaths(list_path.read_text(encoding="utf-8"))
    if not rels:
        print(f"empty list: {list_path}", file=sys.stderr)
        return 2
    teacher_dir, student_dir = Path(a.teacher_dir), Path(a.student_dir)
    if not teacher_dir.is_dir() or not any((teacher_dir / r).is_file() for r in rels):
        print(f"CLRNet VAL predictions not found under {teacher_dir} (no .lines.txt of the list); not running any model", file=sys.stderr)
        return 3
    if not student_dir.is_dir():
        print(f"student predictions folder not found: {student_dir}", file=sys.stderr)
        return 2
    try:
        s_lanes, s_missing = read_lanes_dir(student_dir, rels)
        t_lanes, t_missing = read_lanes_dir(teacher_dir, rels)
    except ValueError as e:
        print(f"malformed prediction file: {e}", file=sys.stderr)
        return 2
    if (s_missing or t_missing) and not a.missing_as_empty:
        print(f"missing .lines.txt: student {len(s_missing)} (e.g. {s_missing[:3]}), teacher {len(t_missing)} (e.g. {t_missing[:3]}); "
              "use --missing-as-empty to score them as no lanes", file=sys.stderr)
        return 2
    rows = score_images(s_lanes, t_lanes)
    res = layer_a(rows)
    n_both_empty = sum(1 for s, t in zip(s_lanes, t_lanes) if not s and not t)
    result = {
        "student_dir": str(student_dir), "teacher_dir": str(teacher_dir), "list": str(list_path),
        **res,
        "n_list_is_expected_val": len(rels) == EXPECTED_VAL_IMAGES,
        "n_missing_student": len(s_missing), "n_missing_teacher": len(t_missing),
        "n_images_no_lanes_in_both": n_both_empty,
        "params": {"protocol": "docs/reports/app/phone_vs_teacher_v1.json layer_A_labeled.lane", "metric": "G3_frame (scripts/phone/score_g3_frame.py)",
                   "img_w": IMG_W, "img_h": IMG_H, "crop_top": CROP_TOP, "crop_h": CROP_H,
                   "y_ref_frac": g3.Y_REF_FRAC, "tol_frac_w": g3.TOL_FRAC, "step": g3.STEP,
                   "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED, "bootstrap_unit": "image", "ci_level": 0.95,
                   "expected_val_images": EXPECTED_VAL_IMAGES, "missing_as_empty": bool(a.missing_as_empty)},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "n": res["n"], "agree_rate": res["agree_rate"], "left_rate": res["left_rate"],
                      "right_rate": res["right_rate"], "agree_ci95": res["ci95"]["agree_rate"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
