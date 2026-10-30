"""One-command D4 evaluation after training.

Subcommands (each skips outputs that already exist and does not overwrite them):

  python d4_eval.py frames  --a-root A --objects objects.jsonl --union U --reviews R
      --human-frames frames.json --work W
  python d4_eval.py predict --runs <results root>... [--baselines name=result.json]
      [--blurred-root DIR]  (plus the same common args)
  python d4_eval.py score   [--unjudged-union U --unjudged-reviews R...] [--min-conf 0.25]
      [--auto-mislocalized 0.1]
  python d4_eval.py unjudged-page --fold A|B [--min-conf 0.25] [--auto-mislocalized 0.1]
  python d4_eval.py decide  --results <roots...> --d1-result <d1 result.json>
      (prints the decision, then per-class AP for remap off and remap on)
  python d4_eval.py all     --runs <results root>...   (stops before decide)

A job trained on fold T is scored on the other fold. Predict and score call the
existing a73 scripts. They do not run a detector in this process.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
PREDICT = PKG / "dataset" / "a73" / "a73_eval_predict.py"
REVIEW = PKG / "dataset" / "a73" / "a73_eval_review.py"
DRAW = PKG / "dataset" / "a73" / "a73_review_draw.py"
FOLD_AP = PKG / "machine" / "exp" / "a73_fold_ap.py"
JOBS = PKG / "docker" / "d4-train" / "jobs.json"

CONF = "0.05"
IMGSZ = __import__("os").environ.get("D4_EVAL_IMGSZ", "960")   # W2 R1 runs are evaluated at their own imgsz (1280)


def run_cmd(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Subprocess seam. Tests monkeypatch this; do not call subprocess elsewhere."""
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def _execute(argv: list[str]) -> subprocess.CompletedProcess[str]:
    proc = run_cmd(argv)
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
        if not proc.stdout.endswith("\n"):
            sys.stdout.write("\n")
    return proc


def other_fold(fold: str) -> str:
    if fold == "A":
        return "B"
    if fold == "B":
        return "A"
    raise SystemExit("fold must be A or B, got %s" % fold)


def _jobs_by_id() -> dict[str, dict]:
    doc = json.loads(JOBS.read_text(encoding="utf-8"))
    return {str(job["id"]): job for job in doc.get("jobs") or []}


def test_fold_from_job_id(job_id: str) -> str:
    """Train fold T from jobs.json (or the id) is tested on the other fold."""
    job = _jobs_by_id().get(job_id)
    if job and job.get("fold") in ("A", "B"):
        return other_fold(str(job["fold"]))
    if "_foldA_" in job_id:
        return "B"
    if "_foldB_" in job_id:
        return "A"
    raise SystemExit("cannot infer test fold for %s" % job_id)


def _job_mask_seed(job_id: str) -> tuple[str, int]:
    job = _jobs_by_id().get(job_id)
    if job:
        recipe = job.get("recipe") or {}
        mask = "on" if recipe.get("ignore_mask") else "off"
        return mask, int(recipe.get("seed") or 0)
    if "maskoff" in job_id:
        mask = "off"
    else:
        mask = "on"
    found = re.search(r"_s(\d+)", job_id)
    return mask, int(found.group(1)) if found else 0


def _is_d4_result(job_id: str, doc: dict) -> bool:
    if job_id.startswith("d4_") or job_id.startswith("d41_"):
        return True
    if str(doc.get("model") or "") == "d4":
        return True
    exp = doc.get("experiment") or {}
    if str(exp.get("name") or "") == "d4":
        return True
    return str(exp.get("job") or "").startswith("d4_")


def _test_fold_from_doc(job_id: str, doc: dict) -> str:
    exp = doc.get("experiment") or {}
    fold_test = exp.get("fold_test")
    if fold_test in ("A", "B"):
        return str(fold_test)
    fold_train = exp.get("fold_train")
    if fold_train in ("A", "B"):
        return other_fold(str(fold_train))
    return test_fold_from_job_id(job_id)


def iter_finished_d4(roots: list[Path]) -> list[dict]:
    """Job directories that already have result.json. Unfinished jobs are skipped."""
    found: list[dict] = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            raise SystemExit("results root is not a directory: %s" % root)
        children = sorted(path for path in root.iterdir() if path.is_dir())
        for child in children:
            result = child / "result.json"
            if not result.is_file():
                continue
            doc = json.loads(result.read_text(encoding="utf-8"))
            if not _is_d4_result(child.name, doc):
                continue
            found.append({
                "id": child.name,
                "result": result,
                "doc": doc,
                "fold": _test_fold_from_doc(child.name, doc),
            })
    return found


def _eval_frame_ids(objects: Path) -> set[str]:
    found: set[str] = set()
    for line in Path(objects).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("split") == "eval" and row.get("frame_file"):
            found.add(str(row["frame_file"]))
    return found


def human_eval_frames(human_frames: Path, objects: Path) -> dict[str, list[str]]:
    """Human frames.json rows whose objects split is eval, grouped by fold."""
    doc = json.loads(Path(human_frames).read_text(encoding="utf-8"))
    frames = doc["frames"] if isinstance(doc, dict) and isinstance(doc.get("frames"), dict) else doc
    if not isinstance(frames, dict):
        raise SystemExit("human frames.json must map frame_file to an object with fold")
    allowed = _eval_frame_ids(objects)
    grouped: dict[str, list[str]] = {"A": [], "B": []}
    for frame_file, info in frames.items():
        if str(frame_file) not in allowed:
            continue
        if not isinstance(info, dict):
            raise SystemExit("human frames.json entry %s is not an object" % frame_file)
        fold = str(info.get("fold") or "")
        if fold in grouped:
            grouped[fold].append(str(frame_file))
    return grouped


def _write_new(path: Path, text: str) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def _frames_path(work: Path, fold: str) -> Path:
    return work / ("frames_test_%s.txt" % fold)


def _fold_of_frames_list(path: Path) -> str:
    match = re.fullmatch(r"frames_test_([AB])\.txt", path.name)
    if not match:
        raise SystemExit("bad frames list name %s" % path.name)
    return match.group(1)


def cmd_frames(args: argparse.Namespace) -> int:
    grouped = human_eval_frames(args.human_frames, args.objects)
    for fold in ("A", "B"):
        text = "".join(frame + "\n" for frame in grouped[fold])
        _write_new(_frames_path(args.work, fold), text)
    return 0


def _append_predict_log(work: Path, argv: list[str], out: Path) -> None:
    log = work / "predict_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    row = {"argv": argv, "out": str(out)}
    with log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _logged_frames(work: Path, pred: Path) -> Path | None:
    log = work / "predict_log.jsonl"
    if not log.is_file():
        return None
    target = pred.resolve()
    found: Path | None = None
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out = row.get("out")
        if not out or Path(out).resolve() != target:
            continue
        argv = [str(part) for part in row.get("argv") or []]
        if "--frames-list" in argv:
            found = Path(argv[argv.index("--frames-list") + 1])
    return found


def _predict_one(
    *,
    work: Path,
    a_root: Path,
    objects: Path,
    model_name: str,
    result: Path,
    frames_list: Path,
    out: Path,
) -> None:
    if out.exists():
        return
    if not frames_list.is_file():
        raise SystemExit("missing %s; run the frames subcommand first" % frames_list)
    argv = [
        sys.executable,
        str(PREDICT),
        "--a-root", str(a_root),
        "--objects", str(objects),
        "--split", "eval",
        "--model", "%s=%s" % (model_name, result),
        "--imgsz", IMGSZ,
        "--conf", CONF,
        "--half",
        "--frames-list", str(frames_list),
        "--out", str(out),
    ]
    _execute(argv)
    _append_predict_log(work, argv, out)


def _parse_baseline(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise SystemExit("bad --baselines %r; expected name=result.json" % raw)
    name, path_s = raw.split("=", 1)
    name = name.strip()
    if not name or "/" in name or "\\" in name:
        raise SystemExit("bad --baselines %r; expected name=result.json" % raw)
    return name, Path(path_s)


def predict_model_name(job_id: str) -> str:
    """Pred jsonl model key must match classify_stem (d41_* -> d41, else d4)."""
    return "d41" if str(job_id).startswith("d41_") else "d4"


def cmd_predict(args: argparse.Namespace) -> int:
    preds = args.work / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    jobs = iter_finished_d4(list(args.runs))
    for job in jobs:
        _predict_one(
            work=args.work,
            a_root=args.a_root,
            objects=args.objects,
            model_name=predict_model_name(job["id"]),
            result=job["result"],
            frames_list=_frames_path(args.work, job["fold"]),
            out=preds / ("%s.jsonl" % job["id"]),
        )
    for raw in list(args.baselines or []):
        name, result = _parse_baseline(raw)
        for fold in ("A", "B"):
            _predict_one(
                work=args.work,
                a_root=args.a_root,
                objects=args.objects,
                model_name=name,
                result=result,
                frames_list=_frames_path(args.work, fold),
                out=preds / ("%s_test%s.jsonl" % (name, fold)),
            )
    blurred = args.blurred_root
    if blurred is not None:
        for job in jobs:
            _predict_one(
                work=args.work,
                a_root=Path(blurred),
                objects=args.objects,
                model_name=predict_model_name(job["id"]),
                result=job["result"],
                frames_list=_frames_path(args.work, job["fold"]),
                out=preds / ("%s_blurred.jsonl" % job["id"]),
            )
    return 0


def classify_stem(stem: str) -> dict:
    if stem.endswith("_blurred"):
        job = stem[: -len("_blurred")]
        if not job:
            raise SystemExit("bad blurred preds name %s" % stem)
        mask, seed = _job_mask_seed(job)
        return {
            "kind": "blurred",
            "job": job,
            "model": "d41" if job.startswith("d41_") else "d4",
            "fold": test_fold_from_job_id(job),
            "run_name": job + "_blurred",
            "mask": mask,
            "seed": seed,
        }
    match = re.fullmatch(r"(.+)_test([AB])", stem)
    if match:
        name, fold = match.group(1), match.group(2)
        return {
            "kind": "baseline",
            "name": name,
            "model": name,
            "fold": fold,
            "run_name": "%s_test%s" % (name, fold),
            "mask": "on",
            "seed": 0,
        }
    mask, seed = _job_mask_seed(stem)
    return {
        "kind": "d4",
        "job": stem,
        "model": "d41" if stem.startswith("d41_") else "d4",
        "fold": test_fold_from_job_id(stem),
        "run_name": stem,
        "mask": mask,
        "seed": seed,
    }


def _stamp_score(path: Path, *, fold: str, model: str, mask: str, seed: int, remap: str) -> None:
    """score-model does not write fold/mask/seed; fold AP skips files that lack them."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["fold"] = fold
    doc["model"] = model
    doc["mask"] = mask
    doc["seed"] = int(seed)
    doc["remap"] = remap
    path.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def cmd_score(args: argparse.Namespace) -> int:
    preds_dir = args.work / "preds"
    if not preds_dir.is_dir():
        raise SystemExit("missing %s; run predict first" % preds_dir)
    union = args.unjudged_union
    extra_reviews = [str(path) for path in (args.unjudged_reviews or [])]
    remaps = tuple(getattr(args, "remap_modes", None) or ("off", "on"))
    for pred in sorted(preds_dir.glob("*.jsonl")):
        info = classify_stem(pred.stem)
        logged = _logged_frames(args.work, pred)
        frames_list = logged if logged is not None else _frames_path(args.work, info["fold"])
        fold = _fold_of_frames_list(frames_list)
        for remap in remaps:
            out = args.work / "scores" / ("%s_remap%s.json" % (pred.stem, remap))
            unjudged = None
            if remap == "off":
                unjudged = args.work / "unjudged" / ("%s.jsonl" % pred.stem)
            if out.exists():
                continue
            if unjudged is not None and unjudged.exists():
                raise SystemExit("refusing to overwrite %s" % unjudged)
            argv = [
                sys.executable,
                str(REVIEW),
                "score-model",
                "--union", str(args.union),
                "--reviews", *[str(path) for path in args.reviews],
                "--preds", str(pred),
                "--model", info["model"],
                "--frames", str(frames_list),
                "--remap", remap,
                "--objects", str(args.objects),
                "--out", str(out),
            ]
            if unjudged is not None:
                argv.extend(["--unjudged-out", str(unjudged)])
            if union is not None:
                argv.extend([
                    "--unjudged-union", str(union),
                    "--run-name", info["run_name"],
                ])
            if extra_reviews:
                argv.append("--unjudged-reviews")
                argv.extend(extra_reviews)
            argv.extend(["--min-conf", str(float(getattr(args, "min_conf", 0.0)))])
            _extend_auto_mislocalized(argv, args)
            _execute(argv)
            _stamp_score(
                out,
                fold=fold,
                model=info["model"],
                mask=info["mask"],
                seed=info["seed"],
                remap=remap,
            )
    return 0


def _d4_runs_for_fold(work: Path, fold: str) -> list[tuple[str, Path]]:
    preds_dir = work / "preds"
    if not preds_dir.is_dir():
        return []
    runs: list[tuple[str, Path]] = []
    for pred in sorted(preds_dir.glob("*.jsonl")):
        info = classify_stem(pred.stem)
        if info["kind"] != "d4":
            continue
        logged = _logged_frames(work, pred)
        frames_list = logged if logged is not None else _frames_path(work, info["fold"])
        if _fold_of_frames_list(frames_list) != fold:
            continue
        runs.append((info["job"], work / "unjudged" / ("%s.jsonl" % pred.stem)))
    return runs


def _count_union(path: Path) -> tuple[int, int]:
    if not path.is_file():
        return 0, 0
    frames = 0
    boxes = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frames += 1
        boxes += len(row.get("clusters") or [])
    return frames, boxes


def _print_review(fold: str, frames: int, boxes: int, html: Path, draw: Path) -> None:
    print(json.dumps({
        "fold": fold,
        "frames": frames,
        "boxes": boxes,
        "html": str(html),
        "draw": str(draw),
    }, ensure_ascii=False))


def cmd_unjudged_page(args: argparse.Namespace) -> int:
    fold = str(args.fold)
    if fold not in ("A", "B"):
        raise SystemExit("fold must be A or B, got %s" % fold)
    pages = args.work / "pages"
    html = pages / ("unjudged_%s.html" % fold)
    draw = pages / ("unjudged_%s_draw.html" % fold)
    union = Path(str(html) + ".union.jsonl")
    if not html.exists():
        runs = _d4_runs_for_fold(args.work, fold)
        if not runs:
            _print_review(fold, 0, 0, html, draw)
            return 0
        if union.exists():
            raise SystemExit("refusing to overwrite %s" % union)
        argv = [
            sys.executable,
            str(REVIEW),
            "html-unjudged",
            "--a-root", str(args.a_root),
            "--out", str(html),
            "--page-label", "uj_%s" % fold,
            "--min-conf", str(float(getattr(args, "min_conf", 0.0))),
        ]
        _extend_auto_mislocalized(argv, args)
        argv.append("--unjudged")
        for name, path in runs:
            argv.append("%s=%s" % (name, path))
        _execute(argv)
    if html.exists() and not draw.exists():
        _execute([
            sys.executable,
            str(DRAW),
            "--html", str(html),
            "--out", str(draw),
        ])
    frames, boxes = _count_union(union)
    _print_review(fold, frames, boxes, html, draw)
    return 0


def decision_score_files(work: Path, roots: list[Path]) -> list[Path]:
    """D4 remap on and off, plus d1_rfs remap on (main) and off (raw). No blur gap files."""
    scores = work / "scores"
    wanted: list[Path] = []
    for job in iter_finished_d4(roots):
        for remap in ("off", "on"):
            path = scores / ("%s_remap%s.json" % (job["id"], remap))
            if path.is_file():
                wanted.append(path)
    for fold in ("A", "B"):
        for remap in ("off", "on"):
            path = scores / ("d1_rfs_test%s_remap%s.json" % (fold, remap))
            if path.is_file():
                wanted.append(path)
    return wanted


def cmd_decide(args: argparse.Namespace) -> int:
    out = args.work / "d4_decision_v1.json"
    if not out.exists():
        files = decision_score_files(args.work, list(args.results))
        if not files:
            raise SystemExit("no D4 or d1_rfs score files under %s" % (args.work / "scores"))
        argv = [
            sys.executable,
            str(FOLD_AP),
            "--scores", *[str(path) for path in files],
            "--results", *[str(path) for path in args.results], str(args.d1_result),
            "--out", str(out),
        ]
        _execute(argv)
    if not out.is_file():
        raise SystemExit("missing %s" % out)
    doc = json.loads(out.read_text(encoding="utf-8"))
    if "decision" not in doc:
        raise SystemExit("%s has no decision block" % out)
    print(json.dumps(doc["decision"], indent=2, ensure_ascii=False))
    if "per_class_ap_remap_off" in doc:
        report = {
            "per_class_ap_remap_off": doc.get("per_class_ap_remap_off") or [],
            "per_class_ap_remap_on": doc.get("per_class_ap_remap_on") or [],
        }
        if "per_class_ap_remap_rider_only" in doc:
            report["per_class_ap_remap_rider_only"] = doc.get("per_class_ap_remap_rider_only") or []
    else:
        import a73_fold_ap as fold_ap
        report = fold_ap.per_class_report(list(doc.get("groups") or []))
    print(json.dumps(report, ensure_ascii=False))
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    cmd_frames(args)
    cmd_predict(args)
    cmd_score(args)
    for fold in ("A", "B"):
        page = argparse.Namespace(**vars(args))
        page.fold = fold
        cmd_unjudged_page(page)
    print(json.dumps({"stopped_before": "decide"}, ensure_ascii=False))
    return 0


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--a-root", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--union", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, nargs="+", required=True)
    parser.add_argument("--human-frames", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    return parser


def _add_predict_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--baselines", action="append", default=None)
    parser.add_argument("--blurred-root", type=Path, default=None)


def _extend_auto_mislocalized(argv: list[str], args: argparse.Namespace) -> None:
    raw = getattr(args, "auto_mislocalized", None)
    if raw is None:
        return
    argv.extend(["--auto-mislocalized", str(float(raw))])


def _add_auto_mislocalized(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--auto-mislocalized", type=float, default=None,
                        help="unmatched box overlapping a reviewed object (IoU or centre) becomes FP")


def _add_score_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--unjudged-union", type=Path, default=None)
    parser.add_argument("--unjudged-reviews", type=Path, nargs="*", default=None)
    parser.add_argument("--min-conf", type=float, default=0.0,
                        help="drop model boxes below this confidence before matching")
    parser.add_argument("--remap", dest="remap_modes", nargs="+",
                        choices=("off", "on", "rider-only"), default=None,
                        help="remap modes to score (default: off on)")
    _add_auto_mislocalized(parser)


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frames", parents=[common], help="write frames_test_A.txt and frames_test_B.txt")
    predict = sub.add_parser("predict", parents=[common], help="predict finished D4 jobs and baselines")
    _add_predict_args(predict)
    score = sub.add_parser("score", parents=[common], help="score-model remap off and on")
    _add_score_args(score)
    page = sub.add_parser("unjudged-page", parents=[common], help="html-unjudged plus draw page")
    page.add_argument("--fold", choices=("A", "B"), required=True)
    page.add_argument("--min-conf", type=float, default=0.0,
                      help="drop unjudged boxes below this confidence")
    _add_auto_mislocalized(page)
    decide = sub.add_parser("decide", parents=[common], help="fold AP decision")
    decide.add_argument("--results", type=Path, nargs="+", required=True)
    decide.add_argument("--d1-result", type=Path, required=True)
    both = sub.add_parser("all", parents=[common], help="frames, predict, score, unjudged pages")
    _add_predict_args(both)
    _add_score_args(both)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "frames": cmd_frames,
        "predict": cmd_predict,
        "score": cmd_score,
        "unjudged-page": cmd_unjudged_page,
        "decide": cmd_decide,
        "all": cmd_all,
    }
    return int(commands[args.cmd](args))


if __name__ == "__main__":
    raise SystemExit(main())
