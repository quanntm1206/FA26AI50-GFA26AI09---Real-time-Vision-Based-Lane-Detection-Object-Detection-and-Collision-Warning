"""E5: nano detector students for the phone pipeline (Galaxy Tab S9 FE). Pre-registered in plan_locked.json (cmd `lock`).
Train/ONNX in the main venv (ultralytics 8.4.171); TFLite fp16 export + TFLite val in a separate export venv
(ultralytics 8.4.82, the last release whose format='tflite' is the onnx2tf path that writes *_float16.tflite; 8.4.83+
redirects tflite to LiteRT, which has no FP16). Every step is skip-if-done, so `run_e5.sh` can simply be re-run.
The class set follows the R5 verdict in w2_decision.json and is frozen in plan_locked.json by `lock`.
Part L does not depend on the class set, so `lock_lane` freezes it first and it runs during the W2 review (plan Part U3).
Data-loader workers are measured once before `lock` (`bench_workers`, rule WORKER_RULE) and the same value is locked for every run.
  python e5.py preflight|bench_workers|lock_lane|lock [--dry [decision.json]]|sanity|overlap|train RUN|val RUN|onnx RUN|tflite RUN|val_tflite RUN|info RUN|package"""
import hashlib, json, os, platform, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

HOME = Path.home()
BDD = HOME / "adas_object_work/datasets/bdd100k_det_yolo"
BDD_YAML = BDD / "data.yaml"
RFS_YAML = HOME / "adas_object_work/datasets/bdd100k_det_rfs/data.yaml"
D = Path("/mnt/d/FA26AI71_d4")
PACK = D / "d4_pack_v1"
D1 = D / "d1_rfs_best.pt"
WEIGHTS = HOME / "e5_weights"
X = Path("/mnt/e/wt_e5/Phân chia/Integration_Triet_Khang")
POINTER = D / "out/E5_CURRENT"
DECISION = D / "w2_decision.json"
SEVEN = [0, 1, 2, 3, 4, 6, 7]
FIVE = [1, 2, 3, 4, 6]
NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
G1 = 0.5673
D1_SANITY = (0.6293, 0.005)
EXPORT_HW = [544, 960]
# D1 recipe (args.yaml of d1_rfs_s17, user decision 2026-10-30) with epochs 30 / patience 0 from the E5 brief
RECIPE = dict(imgsz=960, epochs=30, batch=16, optimizer="SGD", lr0=0.002, lrf=0.1, momentum=0.937, weight_decay=0.0005,
              warmup_epochs=0.0, warmup_momentum=0.8, warmup_bias_lr=0.1, patience=0, close_mosaic=3, mosaic=1.0, mixup=0.0,
              copy_paste=0.0, fliplr=0.5, flipud=0.0, scale=0.5, translate=0.1, degrees=0.0, shear=0.0, perspective=0.0,
              hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, erasing=0.4, auto_augment="randaugment", amp=True, deterministic=True,
              cos_lr=False, nbs=64, val=True, plots=False, workers=2)
G4 = "CULane VAL F1@IoU0.5 >= 0.779 (reference 0.799 - 0.02); CULane test not touched"
LANE = {"L-a": "CLRNet-R18 img_w 640 img_h 256, cut_height 270 unchanged (CLRNet cuts in original 590-px "
               "coordinates before the resize, so the cut fraction is already identical), seed 17, 15 epochs, "
               "else identical to clr_resnet18_culane.py; primary checkpoint = last epoch (no val selection)",
        "anchor": "reference CLRNet-R18 800x320 ckpt 14.pth (sha256 db2824a8...) on CULane VAL, expect 0.799 +/- 0.01",
        "onnx": "same input/output names and order as clrnet-r18.onnx (sha256 a6f17c53...), only H/W change"}
POLICIES = {"oom_gpu": "batch 8 + nbs 64, lr unchanged, logged", "oom_ram": "workers 2 -> 1 then resume/finalize",
            "resume": "from last.pt", "no_test_sets": "no BDD test, no CULane test, no embargo"}
WORKER_CHOICES = (2, 3, 4)
WORKER_RULE = ("each value runs 1 epoch of yolo11n, fraction 0.03 of the RFS list, full BDD val, in its own process; choose the largest "
               "value whose run finished with min MemAvailable >= 2500 MB and swap growth <= 200 MB, and whose train it/s is >= 1.10 x "
               "the previous choice; Ultralytics also starts 2 x workers persistent val workers")
BENCH = D / "out/e5_workers_bench.json"
RUNS = {"D-a": {"model": "yolo26n.pt", "seed": 17, "data": "bdd"},
        "D-b": {"model": "yolo11n.pt", "seed": 17, "data": "bdd"},
        "D-c": {"model": "WINNER", "seed": 29, "data": "bdd"},
        "D-d": {"model": "WINNER", "seed": 17, "data": "bdd+a73_foldA_x10"}}


def out_root() -> Path:
    if not POINTER.exists():
        raise SystemExit("no E5 output dir yet: run `lock` first")
    return Path(POINTER.read_text().strip())


def locked() -> dict:
    return json.loads((out_root() / "plan_locked.json").read_text(encoding="utf-8"))


def workers() -> int:
    return locked()["detector_recipe"]["workers"]


def classes() -> list:
    return locked()["data"]["train_classes"]


def g1() -> float:
    return locked()["class_set"]["G1_threshold"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def jdump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def deviation(step: str, kind: str, reason: str, **extra) -> None:
    p = out_root() / "deviations.json"
    devs = json.loads(p.read_text()) if p.exists() else []
    devs.append({"utc": datetime.now(timezone.utc).isoformat(), "step": step, "kind": kind, "reason": reason, **extra})
    jdump(p, devs)
    print("DEVIATION", step, kind, reason)


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- preflight / lock
def preflight() -> None:
    import shutil as su
    rfs = (HOME / "adas_object_work/datasets/bdd100k_det_rfs/train_rfs.txt").read_text().split()
    pf = {"utc": datetime.now(timezone.utc).isoformat(), "os": platform.platform(),
          "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader"),
          "free_gb": {k: round(su.disk_usage(v).free / 1e9, 1) for k, v in
                      {"D": "/mnt/d", "E": "/mnt/e", "wsl_root": "/"}.items()},
          "ram": sh("free -g | head -2"),
          "bdd": {"train_images": len(list((BDD / "images/train").glob("*.jpg"))),
                  "val_images": len(list((BDD / "images/val").glob("*.jpg"))),
                  "names": NAMES, "manifest": (BDD / "PACK_MANIFEST.json").exists()},
          "rfs": {"lines": len(rfs), "unique": len(set(rfs))},
          "d1_sha256": sha256(D1), "pack_index_sha256": json.loads((PACK / "pack_index.json.sha256.json").read_text())["sha256"],
          "culane": {k: sum(1 for _ in open(f"/mnt/e/Đồ án/data/canonical/CULane/list/{k}"))
                     for k in ("train_gt.txt", "val.txt", "test.txt")}}
    import yaml
    names = yaml.safe_load(BDD_YAML.read_text())["names"]
    pf["bdd"]["names_match"] = [names[i] for i in range(10)] == NAMES if isinstance(names, dict) else names == NAMES
    print(json.dumps(pf, indent=1))
    jdump(D / "out/e5_preflight_latest.json", pf)


def class_set(decision: Path, measure: bool) -> dict:
    """R5 verdict (w2_w3_preregistration.md, addendum 2026-10-31) -> class set and G1 threshold. WIN scales G1 by the
    original ratio 0.5673/0.6293 applied to D1 on the same 5 classes."""
    if not decision.exists():
        raise SystemExit(f"no {decision}: finish Part W first")
    verdict = json.loads(decision.read_text(encoding="utf-8"))["r5_verdict"]["verdict"]
    if verdict not in ("WIN", "NO-WIN"):
        raise SystemExit(f"unknown R5 verdict {verdict!r}")
    out = {"r5_verdict": verdict, "class_set_reason": f"{decision.name} sha256 {sha256(decision)}"}
    if verdict == "NO-WIN":
        return {**out, "classes": SEVEN, "G1_threshold": G1, "D1_mAP50_same_classes": D1_SANITY[0], "G3": "report only"}
    d1_5 = val_pt(D1, FIVE)["mAP50"] if measure else None
    return {**out, "classes": FIVE, "G1_threshold": d1_5 * G1 / D1_SANITY[0] if measure else None,
            "D1_mAP50_same_classes": d1_5, "G1_formula": f"D1 5-class mAP50 x {G1}/{D1_SANITY[0]}",
            "G3": "n/a: pedestrian and bicycle are not in the class set"}


def git_head() -> str:
    """The worktree's .git file holds a Windows path, which git in WSL cannot follow."""
    gd = Path("/mnt/e/wt_e5/.git").read_text().split(":", 1)[1].strip()
    head = sh(f'git --git-dir="/mnt/{gd[0].lower()}{gd[2:]}" rev-parse HEAD')
    if not head:
        raise SystemExit("cannot read the E5 git commit")
    return head


def new_root() -> Path:
    return D / f"out/E5_m1quan-5060ti_{datetime.now().strftime('%Y%m%d')}"


def lock_lane() -> None:
    """Freeze Part L before the class set is known. Gate, anchor and recipe are the same as in `lock`."""
    if POINTER.exists():
        raise SystemExit(f"already locked: {POINTER.read_text().strip()}")
    root = new_root()
    root.mkdir(parents=True, exist_ok=False)
    p = root / "plan_locked_lane.json"
    jdump(p, {"schema": "e5-lane-locked-v1", "locked_utc": datetime.now(timezone.utc).isoformat(),
              "git_commit": git_head(), "machine": "m1_quan RTX 5060 Ti 16 GB",
              "gate": {"G4": G4}, "lane": LANE, "policies": POLICIES})
    (root / "plan_locked_lane.json.sha256").write_text(f"{sha256(p)}  plan_locked_lane.json\n", newline="\n")
    POINTER.write_text(str(root))
    deviation("L-a", "lane_before_detector", "Part L runs before Part D: it does not depend on the class set and the GPU is "
              "idle during the W2 review; only the order changes, not the gate, anchor or recipe")
    print("LOCKED", p, sha256(p))


def lock(dry: str = "", decision: str = str(DECISION)) -> None:
    root = new_root()
    if POINTER.exists() and not dry:    # an existing pointer without plan_locked.json comes from `lock_lane`
        root = Path(POINTER.read_text().strip())
        if (root / "plan_locked.json").exists():
            raise SystemExit(f"already locked: {root}")
    cs = class_set(Path(decision), not dry)
    cl, thr = cs["classes"], cs["G1_threshold"]
    n = len(cl)
    plan = {
        "schema": "e5-plan-locked-v1", "locked_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_head(), "machine": "m1_quan RTX 5060 Ti 16 GB",
        "question": "Can nano detector students trained with the D1 recipe, plus a lower-resolution CLRNet-R18, keep the "
                    "deployment gates?",
        "class_set": cs,
        "gates": {"G1": f"BDD val 10k, {n}-class mAP50 of the exported TFLite fp16 at 960x544 >= {thr}; winner: both seeds pass",
                  "G2": "measured elsewhere: A73 299-frame held-out (fold B) class accuracy >= 0.805",
                  "G3": cs["G3"],
                  "G4": G4},
        "detector_recipe": dict(RECIPE, classes=cl, workers=chosen_workers()),
        "workers_bench": json.loads(BENCH.read_text()) if BENCH.exists() else "not run: workers 2 kept",
        "recipe_source": "D1 args.yaml (d1_rfs_s17): lrf 0.1, warmup_epochs 0, close_mosaic 3 instead of the values listed "
                         "in the E5 brief (lrf 0.01, warmup 3, close_mosaic 10); user decision 2026-10-30 before training. "
                         "epochs 30 / patience 0 from the brief. workers 2 because host RAM (WSL 9.9 GB) OOM-killed runs.",
        "data": {"train_list": "bdd100k_det_rfs/train_rfs.txt (78,904 lines, 69,863 unique)", "val": "bdd100k_det_yolo val 10k",
                 "names": NAMES, "train_classes": cl,
                 "D-d": "BDD RFS + 298 human-labelled A73 frames of fold A x10 (pack d4_pack_v1 images/h), no silver; "
                        "held-out fold B (299 frames, eval_taskC/frames_test_B.txt) = G2 set"},
        "runs": RUNS, "winner_rule": f"D-a vs D-b by BDD val {n}-class mAP50 of best.pt at imgsz 960 (val call below)",
        "val_call": {"split": "val", "imgsz": 960, "rect": True, "conf": 0.001, "iou": 0.7, "classes": cl,
                     "metric": f"mean AP50 over the {n} classes (from per-class AP50)"},
        "d1_sanity": {"expected_7c_mAP50": D1_SANITY[0], "tol": D1_SANITY[1]},
        "exports": {"onnx": {"imgsz": EXPORT_HW, "opset": 17, "simplify": True},
                    "tflite_fp16": {"imgsz": EXPORT_HW, "half": True, "tool": "ultralytics 8.4.82 export venv (onnx2tf)"},
                    "yolo26": "both end2end (default) and end2end=False"},
        "lane": LANE,
        "policies": POLICIES,
    }
    if dry:
        print(json.dumps({k: plan[k] for k in ("class_set", "gates", "winner_rule", "val_call")}, indent=1)); return
    root.mkdir(parents=True, exist_ok=POINTER.exists())
    p = root / "plan_locked.json"
    jdump(p, plan)
    (root / "plan_locked.json.sha256").write_text(f"{sha256(p)}  plan_locked.json\n", newline="\n")
    POINTER.write_text(str(root))
    print("LOCKED", p, sha256(p))


# ---------------------------------------------------------------- data-loader workers
def _mem() -> dict:
    m = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}
    return {"avail_mb": m["MemAvailable"], "swap_used_mb": m["SwapTotal"] - m["SwapFree"]}


def bench_one(w: str) -> None:
    """Child process of bench_workers: train it/s after 20 warm-up batches, written to stdout as JSON."""
    from ultralytics import YOLO
    stamps = []
    m = YOLO(str(WEIGHTS / "yolo11n.pt"))
    m.add_callback("on_train_batch_end", lambda tr: stamps.append(time.time()))
    m.train(**{**RECIPE, "workers": int(w), "classes": SEVEN, "epochs": 1, "fraction": 0.03, "data": str(RFS_YAML), "seed": 17,
               "project": str(D / "out/e5_bench"), "name": f"w{w}", "exist_ok": True})
    s = stamps[20:]
    print("BENCH_JSON", json.dumps({"batches": len(stamps), "train_it_s": (len(s) - 1) / (s[-1] - s[0])}))


def chosen_workers() -> int:
    return json.loads(BENCH.read_text())["chosen"] if BENCH.exists() else 2


def bench_workers() -> None:
    if BENCH.exists():
        print(BENCH.read_text()); return
    import threading
    res, chosen = {}, None
    for w in WORKER_CHOICES:
        base, low, stop = _mem(), [], threading.Event()
        def sample():
            while not stop.is_set():
                low.append(_mem()); time.sleep(1)
        t = threading.Thread(target=sample, daemon=True); t.start()
        r = subprocess.run([sys.executable, __file__, "bench_one", str(w)], capture_output=True, text=True)
        stop.set(); t.join()
        line = next((x for x in r.stdout.splitlines() if x.startswith("BENCH_JSON")), None)
        row = {"exit": r.returncode, "min_avail_mb": min(x["avail_mb"] for x in low),
               "swap_growth_mb": max(x["swap_used_mb"] for x in low) - base["swap_used_mb"], **(json.loads(line.split(" ", 1)[1]) if line else {})}
        row["ok"] = r.returncode == 0 and line is not None and row["min_avail_mb"] >= 2500 and row["swap_growth_mb"] <= 200
        res[w] = row
        print(w, row, flush=True)
        if not row["ok"]:
            break
        if chosen is None or row["train_it_s"] >= 1.10 * res[chosen]["train_it_s"]:
            chosen = w
    jdump(BENCH, {"utc": datetime.now(timezone.utc).isoformat(), "rule": WORKER_RULE, "results": res, "chosen": chosen or 2})
    print("CHOSEN workers", chosen or 2)


# ---------------------------------------------------------------- val helpers
def class_map50(metrics, cl: list) -> dict:
    box = metrics.box
    ap50 = {NAMES[int(c)]: float(box.ap50[i]) for i, c in enumerate(box.ap_class_index)}
    ap = {NAMES[int(c)]: float(box.ap[i]) for i, c in enumerate(box.ap_class_index)}
    s = [NAMES[c] for c in cl]
    return {"n_classes": len(s), "mAP50": sum(ap50.get(n, 0.0) for n in s) / len(s), "mAP50_95": sum(ap.get(n, 0.0) for n in s) / len(s),
            "AP50_per_class": {n: ap50.get(n) for n in s}, "AP50_95_per_class": {n: ap.get(n) for n in s},
            "ultralytics_map50_all_present": float(box.map50)}


def val_pt(weights: Path, cl: list) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights)).val(data=str(BDD_YAML), split="val", imgsz=960, rect=True, conf=0.001, iou=0.7, classes=cl,
                               batch=16, workers=2, plots=False, verbose=False)
    return class_map50(m, cl)


def sanity() -> None:
    p = out_root() / "d1_sanity.json"
    if p.exists():
        print(p.read_text()); return
    r = val_pt(D1, SEVEN)   # always the 7 classes of the reference number, whatever the E5 class set is
    r["d1_sha256"] = sha256(D1)
    r["pass"] = abs(r["mAP50"] - D1_SANITY[0]) <= D1_SANITY[1]
    jdump(p, r)
    print("D1 sanity 7c mAP50 %.4f expected %.4f +/- %.3f -> %s" % (r["mAP50"], *D1_SANITY, r["pass"]))
    if not r["pass"]:
        raise SystemExit("D1 sanity check failed: stop E5")


# ---------------------------------------------------------------- runs
def run_model(run: str) -> str:
    m = RUNS[run]["model"]
    if m != "WINNER":
        return str(WEIGHTS / m)
    w = winner()
    return str(WEIGHTS / RUNS[w]["model"])


def winner() -> str:
    r = {k: json.loads((out_root() / k / "result.json").read_text())["pt"]["mAP50"] for k in ("D-a", "D-b")}
    w = max(r, key=r.get)
    jdump(out_root() / "winner.json", {"by": f"BDD val {len(classes())}-class mAP50 of best.pt @960", "values": r, "winner": w,
                                       "model": RUNS[w]["model"]})
    return w


def data_yaml(run: str) -> Path:
    rd = out_root() / run
    if RUNS[run]["data"] == "bdd":
        return RFS_YAML
    p = rd / "data.yaml"
    if p.exists():
        return p
    ov = json.loads((out_root() / "D-d/overlap_check.json").read_text())
    if ov["verdict"] != "no_overlap":
        raise SystemExit("D-d skipped: overlap not ruled out")
    sys.path.insert(0, str(X / "machine/exp"))
    import train_d4 as TD
    lines, h, _ = TD.compose_train_lines(PACK, BDD, "A", True, 10, 0)   # s_repeat 0 -> no silver line is written
    assert len(h) == 298 and not any("/images/s" in x for x in lines), len(h)
    assert sum("/images/h/" in x for x in lines) == 2980, "fold A human frames x10"
    (rd / "train_list.txt").write_text("".join(x + "\n" for x in lines), newline="\n")
    TD.write_data_yaml(p, rd / "train_list.txt", BDD)
    return p


def is_cuda_oom(e) -> bool:
    return "CUDA out of memory" in str(e) or "OutOfMemoryError" in type(e).__name__


def train(run: str) -> None:
    from ultralytics import YOLO
    rd = out_root() / run
    best = rd / "train/weights/best.pt"
    if (rd / "train.done").exists():
        print("done already", run); return
    rd.mkdir(parents=True, exist_ok=True)
    last = rd / "train/weights/last.pt"
    t0 = time.time()
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        args = dict(RECIPE, workers=workers(), classes=classes(), data=str(data_yaml(run)), seed=RUNS[run]["seed"], project=str(rd), name="train", exist_ok=True)
        try:
            YOLO(run_model(run)).train(**args)
        except Exception as e:  # noqa: BLE001
            if not is_cuda_oom(e):
                raise
            deviation(run, "batch", "CUDA OOM at batch 16 -> batch 8, nbs 64 kept, lr unchanged")
            import torch; torch.cuda.empty_cache()
            shutil.rmtree(rd / "train", ignore_errors=True)
            YOLO(run_model(run)).train(**{**args, "batch": 8})
    assert best.exists(), best
    meta = {"model": run_model(run), "seed": RUNS[run]["seed"], "data": RUNS[run]["data"],
            "train_wall_s_this_session": round(time.time() - t0, 1)}
    jdump(rd / "train_meta.json", meta)
    (rd / "train.done").write_text("ok")


def smoke() -> None:
    """1 epoch, fraction 0.01 per detector model (not counted), so a broken env fails in minutes, not after hours."""
    from ultralytics import YOLO
    for w in ("yolo26n.pt", "yolo11n.pt"):
        d = out_root() / "smoke" / w.split(".")[0]
        if (d / "ok").exists():
            continue
        YOLO(str(WEIGHTS / w)).train(**{**RECIPE, "workers": workers(), "classes": classes(), "epochs": 1, "fraction": 0.01, "data": str(RFS_YAML), "seed": 17,
                                        "project": str(d), "name": "train", "exist_ok": True})
        assert (d / "train/weights/last.pt").exists()
        (d / "ok").write_text("ok")
        print("SMOKE OK", w)


def val(run: str) -> None:
    rd = out_root() / run
    p = rd / "result.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    if "pt" in res:
        print(run, "pt", res["pt"]["mAP50"]); return
    best = rd / "train/weights/best.pt"
    res.update({"run": run, **json.loads((rd / "train_meta.json").read_text()), "best_pt_sha256": sha256(best),
                "pt": val_pt(best, classes())})
    jdump(p, res)
    print(run, "pt mAP50 %.4f" % res["pt"]["mAP50"])


def is_yolo26(run: str) -> bool:
    return "yolo26" in run_model(run)


def onnx(run: str) -> None:
    from ultralytics import YOLO
    rd = out_root() / run
    variants = [("e2e", {})] + ([("noe2e", {"end2end": False})] if is_yolo26(run) else [])
    for tag, kw in variants:
        dst = rd / f"{run}_{tag}_544x960.onnx" if is_yolo26(run) else rd / f"{run}_544x960.onnx"
        if dst.exists():
            continue
        try:
            f = YOLO(str(rd / "train/weights/best.pt")).export(format="onnx", imgsz=EXPORT_HW, opset=17, simplify=True, **kw)
        except Exception as e:  # noqa: BLE001
            deviation(run, "onnx_export", f"{tag} export failed: {e!r}"[:500]); continue
        shutil.move(f, dst)
    io_shapes(run)


def tflite(run: str) -> None:   # export venv (ultralytics 8.4.82)
    from ultralytics import YOLO
    import ultralytics
    rd = out_root() / run
    variants = [("e2e", {})] + ([("noe2e", {"end2end": False})] if is_yolo26(run) else [])
    for tag, kw in variants:
        name = f"{run}_{tag}_544x960_float16.tflite" if is_yolo26(run) else f"{run}_544x960_float16.tflite"
        if (rd / name).exists():
            continue
        tmp = rd / f"export_{tag}"; tmp.mkdir(exist_ok=True)
        shutil.copy2(rd / "train/weights/best.pt", tmp / "best.pt")
        try:
            YOLO(str(tmp / "best.pt")).export(format="tflite", half=True, imgsz=EXPORT_HW, **kw)
        except Exception as e:  # noqa: BLE001
            deviation(run, "tflite_export", f"{tag} export failed (ultralytics {ultralytics.__version__}): {e!r}"[:500])
            continue
        found = list(tmp.rglob("*float16.tflite"))
        if not found:
            deviation(run, "tflite_export", f"{tag}: no *float16.tflite produced"); continue
        shutil.copy2(found[0], rd / name)
        jdump(rd / f"export_{tag}_env.json", {"ultralytics": ultralytics.__version__, "files": [str(x) for x in tmp.rglob('*')]})
    io_shapes(run)


def io_shapes(run: str) -> None:
    rd = out_root() / run
    p = rd / "io_shapes.json"
    io = json.loads(p.read_text()) if p.exists() else {}
    for f in rd.glob("*.onnx"):
        if f.name in io:
            continue
        import onnx as ox
        g = ox.load(str(f)).graph
        dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
        io[f.name] = {"inputs": [(i.name, dims(i)) for i in g.input], "outputs": [(o.name, dims(o)) for o in g.output],
                      "sha256": sha256(f)}
    for f in rd.glob("*.tflite"):
        if f.name in io:
            continue
        try:
            import tensorflow as tf
            it = tf.lite.Interpreter(model_path=str(f))
        except ImportError:
            continue
        io[f.name] = {"inputs": [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in it.get_input_details()],
                      "outputs": [(d["name"], d["shape"].tolist(), str(d["dtype"])) for d in it.get_output_details()],
                      "sha256": sha256(f)}
    jdump(p, io)


def val_hw(weights: Path, cl: list, hw=EXPORT_HW, limit: int = 0, device: str = "cpu") -> dict:
    """BDD val mAP at a fixed HxW input with the Ultralytics validator itself (same NMS multi_label, matching and AP).
    Ultralytics val only takes a square imgsz and sets rect=False for TFLite (validator.py check_imgsz(max_dim=1), rect=False when not
    pt), so the val letterbox is patched from SxS (S = max(H, W)) to HxW: images are resized to fit HxW and padded to it, which is what
    a fixed HxW TFLite model takes. rect=False for .pt and TFLite alike; batch 1."""
    import tempfile, yaml
    import ultralytics.data.dataset as DS
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    hw = [int(hw[0]), int(hw[1])]
    side = max(hw)
    data = BDD_YAML
    if limit:
        tmp = Path(tempfile.mkdtemp())
        (tmp / "val.txt").write_text("".join(f"{x}\n" for x in sorted((BDD / "images/val").glob("*.jpg"))[:limit]))
        names = yaml.safe_load(BDD_YAML.read_text())["names"]
        (tmp / "d.yaml").write_text(yaml.safe_dump({"path": str(BDD), "train": str(tmp / "val.txt"), "val": str(tmp / "val.txt"), "names": names}))
        data = tmp / "d.yaml"
    orig = DS.LetterBox
    DS.LetterBox = lambda new_shape=(640, 640), **k: LetterBox(new_shape=tuple(hw) if tuple(new_shape) == (side, side) else new_shape, **k)
    try:
        m = YOLO(str(weights), task="detect").val(data=str(data), split="val", imgsz=side, rect=False, conf=0.001, iou=0.7, classes=cl,
                                                  batch=1, workers=0, device=device, plots=False, verbose=False)
    finally:
        DS.LetterBox = orig
    r = class_map50(m, cl)
    r.update({"images": limit or 10000, "input_hw": hw,
              "method": f"Ultralytics val, letterbox patched to {hw[0]}x{hw[1]}, rect False, {device} (e5.val_hw)"})
    return r


def val_544(weights: Path, cl: list, limit: int = 0) -> dict:
    """val_hw at the E5 phone input 544x960 on the CPU (the G1 TFLite method)."""
    r = val_hw(weights, cl, EXPORT_HW, limit, "cpu")
    r["method"] = "Ultralytics val, letterbox patched to 544x960, rect False, CPU (e5.val_544)"
    return r


def val_tflite(run: str) -> None:   # export venv
    rd = out_root() / run
    res = json.loads((rd / "result.json").read_text())
    res.setdefault("tflite", {})
    cl, thr = classes(), g1()
    if "pt_544x960_same_method" not in res:
        res["pt_544x960_same_method"] = val_544(rd / "train/weights/best.pt", cl)
        jdump(rd / "result.json", res)
    for f in sorted(rd.glob("*_float16.tflite")):
        if f.name in res["tflite"]:
            continue
        try:
            r = val_544(f, cl)
        except Exception as e:  # noqa: BLE001
            deviation(run, "tflite_val", f"{f.name}: {e!r}"[:500]); continue
        r["G1_pass"] = r["mAP50"] >= thr
        r["minus_pt_same_method"] = r["mAP50"] - res["pt_544x960_same_method"]["mAP50"]
        res["tflite"][f.name] = r
        jdump(rd / "result.json", res)
        print(run, f.name, "tflite mAP50 %.4f G1 %s" % (r["mAP50"], r["G1_pass"]))


def check_val_544(run: str, limit: str = "300") -> None:
    """.pt on the first N val images: official val (rect, GPU-free CPU run) against val_544, to show the input-size effect alone."""
    import tempfile, yaml
    from ultralytics import YOLO
    rd = out_root() / run
    best, n, cl = rd / "train/weights/best.pt", int(limit), classes()
    tmp = Path(tempfile.mkdtemp())
    (tmp / "val.txt").write_text("".join(f"{x}\n" for x in sorted((BDD / "images/val").glob("*.jpg"))[:n]))
    names = yaml.safe_load(BDD_YAML.read_text())["names"]
    (tmp / "d.yaml").write_text(yaml.safe_dump({"path": str(BDD), "train": str(tmp / "val.txt"), "val": str(tmp / "val.txt"), "names": names}))
    u = class_map50(YOLO(str(best)).val(data=str(tmp / "d.yaml"), split="val", imgsz=960, rect=True, conf=0.001, iou=0.7, classes=cl, batch=16,
                                       workers=0, device="cpu", plots=False, verbose=False), cl)
    c = val_544(best, cl, n)
    tfl = sorted(rd.glob("*_float16.tflite"))
    t = val_544(tfl[0], cl, n) if tfl else None
    out = {"images": n, "pt_official_rect": u["mAP50"], "pt_val_544": c["mAP50"], "tflite_val_544": t and t["mAP50"],
           "tflite_file": tfl[0].name if tfl else None}
    jdump(rd / "val_544_check.json", out)
    print(json.dumps(out))


def info(run: str) -> None:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    import csv
    rd = out_root() / run
    res = json.loads((rd / "result.json").read_text())
    m = YOLO(str(rd / "train/weights/best.pt"))
    rows = list(csv.DictReader(open(rd / "train/results.csv")))
    key = next(k for k in rows[0] if "mAP50(B)" in k)
    best_ep = max(rows, key=lambda r: float(r[key]))
    res["model_info"] = {"params": sum(p.numel() for p in m.model.parameters()),
                         "gflops_960x544": get_flops(m.model, imgsz=EXPORT_HW),
                         "epochs_done": len(rows), "best_epoch_by_ultralytics_fitness_proxy_mAP50": int(float(best_ep["epoch"])),
                         "last_epoch": int(float(rows[-1]["epoch"])),
                         "train_wall_s_results_csv": float(rows[-1].get("time", 0) or 0)}
    jdump(rd / "result.json", res)
    print(run, res["model_info"])


# ---------------------------------------------------------------- D-d overlap
def overlap() -> None:
    p = out_root() / "D-d/overlap_check.json"
    if p.exists():
        print(p.read_text()); return
    idx = json.loads((PACK / "pack_index.json").read_text())
    hA = [h for h in idx["human"] if h["fold"] == "A"]
    hB = [h for h in idx["human"] if h["fold"] == "B"]
    heldout = Path("/mnt/d/FA26AI71_d4/eval_taskC/frames_test_B.txt").read_text().split()
    stemB = {h["stem"] for h in hB}
    held_stems = {x.replace("/", "__").rsplit(".", 1)[0] for x in heldout}
    names_overlap = sorted({h["stem"] for h in hA} & (stemB | held_stems))
    shaA = {sha256(PACK / f"images/h/{h['stem']}.jpg"): h["stem"] for h in hA}
    shaB = {sha256(PACK / f"images/h/{h['stem']}.jpg"): h["stem"] for h in hB}
    anon = Path("/mnt/d/FA26AI71_d4/anon_h/images")
    sha_held_raw = {}
    for x in heldout:
        q = anon / x
        if q.exists():
            sha_held_raw[sha256(q)] = x
    sha_overlap = sorted(set(shaA) & (set(shaB) | set(sha_held_raw)))
    gA, gB = sorted({h["group"] for h in hA}), sorted({h["group"] for h in hB})
    sess_overlap = sorted(set(gA) & set(gB))
    folds_ok = set(idx["folds"]["A"]) >= set(gA) and set(idx["folds"]["B"]) >= set(gB)
    verdict = "no_overlap" if not names_overlap and not sha_overlap and not sess_overlap and folds_ok \
        and held_stems == stemB and len(hB) == 299 else "overlap_or_unverified"
    sys.path.insert(0, str(X / "dataset/a73")); sys.path.insert(0, str(X / "machine/exp"))
    from a73_silver_pack import BDD_10
    out = {"train_fold": "A", "heldout_fold": "B", "n_train_frames": len(hA), "n_heldout_frames": len(hB),
           "heldout_list": "eval_taskC/frames_test_B.txt", "heldout_list_equals_pack_fold_B": held_stems == stemB,
           "filename_overlap": names_overlap, "sha256_overlap": sha_overlap,
           "sha256_checked": {"train_pack_images": len(shaA), "heldout_pack_images": len(shaB),
                              "heldout_anon_raw_images": len(sha_held_raw)},
           "sessions_train": gA, "sessions_heldout": gB, "session_overlap": sess_overlap,
           "groups_match_pack_folds": folds_ok,
           "label_mapping": {"pack_label_ids": "BDD_10 order (a73_silver_pack.BDD_10)", "BDD_10": list(BDD_10),
                             "same_as_E5_names": list(BDD_10) == NAMES},
           "verdict": verdict}
    jdump(p, out)
    print(json.dumps({k: out[k] for k in ("n_train_frames", "n_heldout_frames", "filename_overlap", "sha256_overlap",
                                          "session_overlap", "verdict")}))
    print("label mapping (pack id -> name):", {i: n for i, n in enumerate(BDD_10)})


# ---------------------------------------------------------------- package
def package() -> None:
    root = out_root()
    env = {"utc": datetime.now(timezone.utc).isoformat(), "gpu": sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
           "train_venv": {"python": sh(f"{HOME}/adas_object_work/.venv/bin/python -V"),
                          "freeze": sh(f"{HOME}/adas_object_work/.venv/bin/pip freeze").splitlines()},
           "export_venv": {"python": sh(f"{HOME}/e5_export_venv/bin/python -V"),
                           "freeze": sh(f"{HOME}/e5_export_venv/bin/pip freeze").splitlines()},
           "lane_env": sh(f"{HOME}/miniforge3/envs/adas-lane-baselines/bin/python -c 'import torch,mmcv;print(torch.__version__,mmcv.__version__)'"),
           "docker_image": "fa26ai71-d4 (682fdfcf9c81) present on Windows but NOT used: no docker daemon inside WSL Ubuntu-E"}
    jdump(root / "env.json", env)
    if not (root / "deviations.json").exists():
        jdump(root / "deviations.json", [])
    def wanted(f: Path) -> bool:   # skip export scratch dirs, smoke runs and Ultralytics' per-batch images
        parts = f.relative_to(root).parts
        return f.is_file() and f.name != "SHA256SUMS" and not f.name.endswith(".jpg") \
            and not any(p.startswith("export_") or p == "smoke" for p in parts[:-1])
    keep = [f for f in sorted(root.rglob("*")) if wanted(f)]
    lines = [f"{sha256(f)}  {f.relative_to(root).as_posix()}" for f in keep]
    (root / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode())
    z = root.with_suffix(".zip")
    import zipfile
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for f in keep + [root / "SHA256SUMS"]:
            zf.write(f, f"{root.name}/{f.relative_to(root).as_posix()}")
    print("ZIP", z, sha256(z), round(z.stat().st_size / 1e9, 2), "GB")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    fn = {"preflight": preflight, "bench_workers": bench_workers, "bench_one": bench_one, "lock_lane": lock_lane, "lock": lock, "sanity": sanity, "smoke": smoke, "overlap": overlap, "package": package,
          "train": train, "val": val, "onnx": onnx, "tflite": tflite, "val_tflite": val_tflite, "check_val_544": check_val_544, "info": info}[cmd]
    fn(*rest)
