"""T8 D4 eval orchestration. Synthetic files only; subprocess is monkeypatched."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "machine" / "exp"))

import d4_eval  # noqa: E402


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def _common(tmp: Path, work: Path) -> list[str]:
    a_root = tmp / "A"
    a_root.mkdir(exist_ok=True)
    objects = tmp / "objects.jsonl"
    union = tmp / "union.jsonl"
    review = tmp / "review.json"
    human = tmp / "frames.json"
    if not objects.exists():
        _jsonl(objects, [])
    if not union.exists():
        _jsonl(union, [])
    if not review.exists():
        review.write_text("{}\n", encoding="utf-8", newline="\n")
    if not human.exists():
        human.write_text("{}\n", encoding="utf-8", newline="\n")
    return [
        "--a-root", str(a_root),
        "--objects", str(objects),
        "--union", str(union),
        "--reviews", str(review),
        "--human-frames", str(human),
        "--work", str(work),
    ]


def _result(path: Path, *, fold_train: str, fold_test: str | None, mask: bool, model: str = "d4") -> None:
    exp = {"job": path.parent.name, "fold_train": fold_train, "ignore_mask": mask, "name": "d4"}
    if fold_test is not None:
        exp["fold_test"] = fold_test
    doc = {"model": model, "experiment": exp, "best_pt": {"path": "unused.pt", "sha256": "abc"}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc) + "\n", encoding="utf-8", newline="\n")


def _install_fake(monkeypatch):
    calls: list[list[str]] = []

    def fake(argv):
        calls.append(list(argv))
        script = argv[1]
        out = Path(argv[argv.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        if script.endswith("a73_eval_predict.py"):
            out.write_text('{"frame_file":"f.jpg","models":{}}\n', encoding="utf-8", newline="\n")
        elif script.endswith("a73_eval_review.py") and "score-model" in argv:
            out.write_text("{}\n", encoding="utf-8", newline="\n")
            if "--unjudged-out" in argv:
                unjudged = Path(argv[argv.index("--unjudged-out") + 1])
                unjudged.parent.mkdir(parents=True, exist_ok=True)
                unjudged.write_text("{}\n", encoding="utf-8", newline="\n")
        elif script.endswith("a73_eval_review.py") and "html-unjudged" in argv:
            out.write_text("<html></html>\n", encoding="utf-8", newline="\n")
            union = Path(str(out) + ".union.jsonl")
            row = {"frame_file": "f.jpg", "clusters": [{"uj_id": "f.jpg#0"}, {"uj_id": "f.jpg#1"}]}
            union.write_text(json.dumps(row) + "\n", encoding="utf-8", newline="\n")
        elif script.endswith("a73_review_draw.py"):
            out.write_text("<html></html>\n", encoding="utf-8", newline="\n")
        elif script.endswith("a73_fold_ap.py"):
            out.write_text(json.dumps({"decision": {"accept": False}}) + "\n", encoding="utf-8", newline="\n")
        else:
            raise AssertionError(script)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(d4_eval, "run_cmd", fake)
    return calls


def _outs(calls: list[list[str]]) -> list[str]:
    return [argv[argv.index("--out") + 1] for argv in calls]


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_frames_split_by_fold_and_skip_existing(tmp_path: Path):
    work = tmp_path / "W"
    human = tmp_path / "frames.json"
    human.write_text(json.dumps({
        "frames": {
            "eval_a.jpg": {"fold": "A"},
            "eval_b.jpg": {"fold": "B"},
            "pool_a.jpg": {"fold": "A"},
            "eval_a2.jpg": {"fold": "A"},
        },
    }), encoding="utf-8", newline="\n")
    _jsonl(tmp_path / "objects.jsonl", [
        {"frame_file": "eval_a.jpg", "split": "eval"},
        {"frame_file": "eval_b.jpg", "split": "eval"},
        {"frame_file": "pool_a.jpg", "split": "pool"},
        {"frame_file": "eval_a2.jpg", "split": "eval"},
        {"frame_file": "not_human.jpg", "split": "eval"},
    ])
    argv = _common(tmp_path, work)
    assert d4_eval.main(["frames", *argv]) == 0
    text_a = (work / "frames_test_A.txt").read_text(encoding="utf-8")
    text_b = (work / "frames_test_B.txt").read_text(encoding="utf-8")
    assert text_a == "eval_a.jpg\neval_a2.jpg\n"
    assert text_b == "eval_b.jpg\n"
    assert "\r" not in text_a
    (work / "frames_test_A.txt").write_text(text_a + "KEEP\n", encoding="utf-8", newline="\n")
    assert d4_eval.main(["frames", *argv]) == 0
    assert (work / "frames_test_A.txt").read_text(encoding="utf-8") == text_a + "KEEP\n"


def test_predict_finished_jobs_test_fold_and_idempotent(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    (work / "frames_test_A.txt").write_text("a.jpg\n", encoding="utf-8", newline="\n")
    (work / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    root = tmp_path / "results"
    _result(root / "d4_foldA_s17_maskon" / "result.json", fold_train="A", fold_test="B", mask=True)
    (root / "d4_foldA_s29_maskon").mkdir(parents=True)
    _result(root / "d4_foldB_s17_maskoff" / "result.json", fold_train="B", fold_test=None, mask=False)
    _result(root / "d41_foldA_s17_maskon" / "result.json", fold_train="A", fold_test="B", mask=True)
    _result(root / "smoke_m2_friend" / "result.json", fold_train="B", fold_test="A", mask=False, model="smoke")
    (root / "smoke_m2_friend" / "result.json").write_text(
        json.dumps({"model": "smoke", "experiment": {"name": "smoke", "job": "smoke_m2_friend"}}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    baseline = tmp_path / "d1_rfs_result.json"
    baseline.write_text("{}\n", encoding="utf-8", newline="\n")
    blurred = tmp_path / "blurred"
    argv = _common(tmp_path, work)
    assert d4_eval.main([
        "predict", *argv, "--runs", str(root),
        "--baselines", "d1_rfs=%s" % baseline,
        "--blurred-root", str(blurred),
    ]) == 0

    by_out = {Path(path).name: argv for path, argv in zip(_outs(calls), calls)}
    assert "d4_foldA_s29_maskon.jsonl" not in by_out
    assert "smoke_m2_friend.jsonl" not in by_out

    fold_a_job = by_out["d4_foldA_s17_maskon.jsonl"]
    assert _flag(fold_a_job, "--frames-list").endswith("frames_test_B.txt")
    assert _flag(fold_a_job, "--conf") == "0.05"
    assert _flag(fold_a_job, "--imgsz") == "960"
    assert "--half" in fold_a_job
    assert _flag(fold_a_job, "--model").startswith("d4=")
    assert _flag(fold_a_job, "--a-root") == str(tmp_path / "A")
    d41_job = by_out["d41_foldA_s17_maskon.jsonl"]
    assert _flag(d41_job, "--model").startswith("d41=")
    assert _flag(d41_job, "--frames-list").endswith("frames_test_B.txt")
    assert d4_eval.classify_stem("d41_foldA_s17_maskon")["model"] == "d41"

    fold_b_job = by_out["d4_foldB_s17_maskoff.jsonl"]
    assert _flag(fold_b_job, "--frames-list").endswith("frames_test_A.txt")

    assert _flag(by_out["d1_rfs_testA.jsonl"], "--frames-list").endswith("frames_test_A.txt")
    assert _flag(by_out["d1_rfs_testB.jsonl"], "--frames-list").endswith("frames_test_B.txt")
    assert _flag(by_out["d1_rfs_testA.jsonl"], "--model").startswith("d1_rfs=")

    blurred_call = by_out["d4_foldA_s17_maskon_blurred.jsonl"]
    assert _flag(blurred_call, "--a-root") == str(blurred)
    assert _flag(blurred_call, "--frames-list").endswith("frames_test_B.txt")
    assert "d4_foldB_s17_maskoff_blurred.jsonl" in by_out

    log_lines = (work / "predict_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == len(calls)
    before = len(calls)
    assert d4_eval.main([
        "predict", *argv, "--runs", str(root),
        "--baselines", "d1_rfs=%s" % baseline,
        "--blurred-root", str(blurred),
    ]) == 0
    assert calls[before:] == []
    assert len((work / "predict_log.jsonl").read_text(encoding="utf-8").splitlines()) == before


def test_score_remap_pairs_and_idempotent(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    (work / "frames_test_A.txt").write_text("a.jpg\n", encoding="utf-8", newline="\n")
    (work / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    _jsonl(work / "preds" / "d4_foldA_s17_maskon.jsonl", [])
    _jsonl(work / "preds" / "d1_rfs_testA.jsonl", [])
    _jsonl(work / "preds" / "d4_foldA_s17_maskon_blurred.jsonl", [])
    argv = _common(tmp_path, work)
    assert d4_eval.main(["score", *argv]) == 0
    names = sorted(Path(path).name for path in _outs(calls))
    assert names == [
        "d1_rfs_testA_remapoff.json",
        "d1_rfs_testA_remapon.json",
        "d4_foldA_s17_maskon_blurred_remapoff.json",
        "d4_foldA_s17_maskon_blurred_remapon.json",
        "d4_foldA_s17_maskon_remapoff.json",
        "d4_foldA_s17_maskon_remapon.json",
    ]
    for argv_i in calls:
        if Path(_flag(argv_i, "--out")).name == "d4_foldA_s17_maskon_remapoff.json":
            assert _flag(argv_i, "--frames").endswith("frames_test_B.txt")
            assert _flag(argv_i, "--remap") == "off"
            assert _flag(argv_i, "--model") == "d4"
            assert Path(_flag(argv_i, "--unjudged-out")).name == "d4_foldA_s17_maskon.jsonl"
        if Path(_flag(argv_i, "--out")).name == "d4_foldA_s17_maskon_remapon.json":
            assert "--unjudged-out" not in argv_i
            assert _flag(argv_i, "--remap") == "on"
    stamped = json.loads((work / "scores" / "d4_foldA_s17_maskon_remapoff.json").read_text(encoding="utf-8"))
    assert stamped["fold"] == "B"
    assert stamped["model"] == "d4"
    assert stamped["mask"] == "on"
    assert stamped["seed"] == 17
    assert stamped["remap"] == "off"
    baseline = json.loads((work / "scores" / "d1_rfs_testA_remapon.json").read_text(encoding="utf-8"))
    assert baseline["fold"] == "A"
    assert baseline["model"] == "d1_rfs"
    assert baseline["mask"] == "on"
    assert baseline["remap"] == "on"
    before = len(calls)
    assert d4_eval.main(["score", *argv]) == 0
    assert calls[before:] == []


def test_min_conf_passed_to_score_and_unjudged_page(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    (work / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    _jsonl(work / "preds" / "d4_foldA_s17_maskon.jsonl", [])
    argv = _common(tmp_path, work)
    assert d4_eval.main(["score", *argv]) == 0
    assert all(_flag(argv_i, "--min-conf") == "0.0" for argv_i in calls if "score-model" in argv_i)
    fresh = tmp_path / "W25"
    fresh.mkdir()
    (fresh / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    _jsonl(fresh / "preds" / "d4_foldA_s17_maskon.jsonl", [])
    argv25 = _common(tmp_path, fresh)
    before = len(calls)
    assert d4_eval.main(["score", *argv25, "--min-conf", "0.25"]) == 0
    scored = [argv_i for argv_i in calls[before:] if "score-model" in argv_i]
    assert scored and all(_flag(argv_i, "--min-conf") == "0.25" for argv_i in scored)
    before = len(calls)
    assert d4_eval.main(["unjudged-page", *argv, "--fold", "B", "--min-conf", "0.25"]) == 0
    page_calls = [argv_i for argv_i in calls[before:] if "html-unjudged" in argv_i]
    assert len(page_calls) == 1
    assert _flag(page_calls[0], "--min-conf") == "0.25"


def test_auto_mislocalized_passed_to_score_and_unjudged_page(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    (work / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    _jsonl(work / "preds" / "d4_foldA_s17_maskon.jsonl", [])
    argv = _common(tmp_path, work)
    assert d4_eval.main(["score", *argv]) == 0
    assert all("--auto-mislocalized" not in argv_i for argv_i in calls if "score-model" in argv_i)
    fresh = tmp_path / "Wauto"
    fresh.mkdir()
    (fresh / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    _jsonl(fresh / "preds" / "d4_foldA_s17_maskon.jsonl", [])
    argv_auto = _common(tmp_path, fresh)
    before = len(calls)
    assert d4_eval.main(["score", *argv_auto, "--auto-mislocalized", "0.1"]) == 0
    scored = [argv_i for argv_i in calls[before:] if "score-model" in argv_i]
    assert scored and all(_flag(argv_i, "--auto-mislocalized") == "0.1" for argv_i in scored)
    before = len(calls)
    assert d4_eval.main(["unjudged-page", *argv, "--fold", "B", "--auto-mislocalized", "0.1"]) == 0
    page_calls = [argv_i for argv_i in calls[before:] if "html-unjudged" in argv_i]
    assert len(page_calls) == 1
    assert _flag(page_calls[0], "--auto-mislocalized") == "0.1"


def test_unjudged_page_names_every_run_of_that_fold(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    (work / "frames_test_A.txt").write_text("a.jpg\n", encoding="utf-8", newline="\n")
    (work / "frames_test_B.txt").write_text("b.jpg\n", encoding="utf-8", newline="\n")
    for name in (
        "d4_foldA_s17_maskon",
        "d4_foldB_s17_maskon",
        "d4_foldB_s17_maskoff",
        "d4_foldB_s17_maskon_blurred",
        "d1_rfs_testA",
    ):
        _jsonl(work / "preds" / ("%s.jsonl" % name), [])
        _jsonl(work / "unjudged" / ("%s.jsonl" % name), [])
    argv = _common(tmp_path, work)
    assert d4_eval.main(["unjudged-page", *argv, "--fold", "A"]) == 0
    html_calls = [argv_i for argv_i in calls if "html-unjudged" in argv_i]
    assert len(html_calls) == 1
    specs = []
    started = False
    for item in html_calls[0]:
        if item == "--unjudged":
            started = True
            continue
        if started:
            if item.startswith("--"):
                break
            name, path = item.split("=", 1)
            specs.append((name, Path(path).name))
    assert specs == [
        ("d4_foldB_s17_maskoff", "d4_foldB_s17_maskoff.jsonl"),
        ("d4_foldB_s17_maskon", "d4_foldB_s17_maskon.jsonl"),
    ]
    assert any(argv_i[1].endswith("a73_review_draw.py") for argv_i in calls)
    assert (work / "pages" / "unjudged_A_draw.html").is_file()
    before = len(calls)
    assert d4_eval.main(["unjudged-page", *argv, "--fold", "A"]) == 0
    assert calls[before:] == []


def test_decide_calls_fold_ap_with_d4_and_d1_scores(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    root = tmp_path / "results"
    _result(root / "d4_foldA_s17_maskon" / "result.json", fold_train="A", fold_test="B", mask=True)
    _result(root / "d4_foldB_s17_maskoff" / "result.json", fold_train="B", fold_test="A", mask=False)
    scores = work / "scores"
    keep = [
        "d4_foldA_s17_maskon_remapoff.json",
        "d4_foldA_s17_maskon_remapon.json",
        "d4_foldB_s17_maskoff_remapoff.json",
        "d4_foldB_s17_maskoff_remapon.json",
        "d1_rfs_testA_remapoff.json",
        "d1_rfs_testA_remapon.json",
        "d1_rfs_testB_remapoff.json",
        "d1_rfs_testB_remapon.json",
    ]
    drop = [
        "d4_foldA_s17_maskon_blurred_remapoff.json",
        "d4_foldA_s17_maskon_blurred_remapon.json",
        "d4_foldA_s29_maskon_remapoff.json",
    ]
    for name in keep + drop:
        path = scores / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8", newline="\n")
    d1 = tmp_path / "d1_result.json"
    d1.write_text("{}\n", encoding="utf-8", newline="\n")
    argv = _common(tmp_path, work)
    assert d4_eval.main(["decide", *argv, "--results", str(root), "--d1-result", str(d1)]) == 0
    assert len(calls) == 1
    fold_argv = calls[0]
    assert fold_argv[1].endswith("a73_fold_ap.py")
    score_args = []
    started = False
    for item in fold_argv:
        if item == "--scores":
            started = True
            continue
        if started:
            if item.startswith("--"):
                break
            score_args.append(Path(item).name)
    assert score_args == keep
    result_args = []
    started = False
    for item in fold_argv:
        if item == "--results":
            started = True
            continue
        if started:
            if item.startswith("--"):
                break
            result_args.append(item)
    assert str(root) in result_args
    assert str(d1) in result_args
    assert _flag(fold_argv, "--out").endswith("d4_decision_v1.json")
    before = len(calls)
    assert d4_eval.main(["decide", *argv, "--results", str(root), "--d1-result", str(d1)]) == 0
    assert calls[before:] == []


def test_decide_prints_remap_off_per_class_from_existing_groups(tmp_path: Path, monkeypatch, capsys):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    work.mkdir()
    classes = {"pedestrian": 0.1, "rider": 0.2, "motorcycle": 0.5, "bicycle": 0.0, "car": 0.9}
    off_classes = dict(classes)
    off_classes["bicycle"] = 0.8
    (work / "d4_decision_v1.json").write_text(json.dumps({
        "decision": {"accept": False},
        "groups": [
            {"fold": "B", "model": "d4", "mask": "on", "remap": "off", "seeds": [17], "per_class_ap": off_classes},
            {"fold": "B", "model": "d4", "mask": "on", "remap": "on", "seeds": [17], "per_class_ap": classes},
        ],
    }), encoding="utf-8", newline="\n")
    root = tmp_path / "results"
    root.mkdir()
    d1 = tmp_path / "d1_result.json"
    d1.write_text("{}\n", encoding="utf-8", newline="\n")
    argv = _common(tmp_path, work)
    assert d4_eval.main(["decide", *argv, "--results", str(root), "--d1-result", str(d1)]) == 0
    assert calls == []
    report = None
    for line in capsys.readouterr().out.splitlines():
        if "per_class_ap_remap_off" in line:
            report = json.loads(line)
    assert report is not None
    assert report["per_class_ap_remap_off"][0]["per_class_ap"]["bicycle"] == 0.8
    assert report["per_class_ap_remap_on"][0]["per_class_ap"]["bicycle"] == 0.0


def test_all_stops_before_decide(tmp_path: Path, monkeypatch):
    calls = _install_fake(monkeypatch)
    work = tmp_path / "W"
    human = tmp_path / "frames.json"
    human.write_text(json.dumps({"frames": {"a.jpg": {"fold": "A"}}}), encoding="utf-8", newline="\n")
    _jsonl(tmp_path / "objects.jsonl", [{"frame_file": "a.jpg", "split": "eval"}])
    root = tmp_path / "results"
    _result(root / "d4_foldB_s17_maskon" / "result.json", fold_train="B", fold_test="A", mask=True)
    argv = _common(tmp_path, work)
    assert d4_eval.main(["all", *argv, "--runs", str(root)]) == 0
    scripts = [Path(argv_i[1]).name for argv_i in calls]
    assert "a73_eval_predict.py" in scripts
    assert "a73_eval_review.py" in scripts
    assert "a73_fold_ap.py" not in scripts
    assert (work / "frames_test_A.txt").read_text(encoding="utf-8") == "a.jpg\n"
    assert (work / "pages" / "unjudged_A_draw.html").is_file()
