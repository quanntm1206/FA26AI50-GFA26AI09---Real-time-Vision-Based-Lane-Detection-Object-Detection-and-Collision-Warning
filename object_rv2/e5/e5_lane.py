"""E5 Part L helpers (run in the lane conda env `adas-lane-baselines`). Official CULane VAL only; CULane test never used.
  python e5_lane.py config RUN_ROOT      append the L-a overrides (640x256) to the run-local config (idempotent) + config diff
  python e5_lane.py metrics SELECTION.json OUT.json [--anchor]   copy val F1/P/R from a freeze record, gate check
  python e5_lane.py candidate SELECTION.json RUN_ID OUT.json      export candidate JSON for export_quan_lane_onnx.py
  python e5_lane.py compare REF.onnx NEW.onnx CKPT CONFIG OUT.json   I/O side by side + params + GFLOPs"""
import difflib, hashlib, json, sys
from pathlib import Path

MARK = "# ---- E5 L-a overrides (plan_locked.json) ----"
OVERRIDES = f"""
{MARK}
# Only the network input size changes; cut_height stays 270 because CLRNet crops in original 590-px coordinates before the
# resize, so the cut fraction is identical. Resize transforms were built with the old img_h/img_w, so patch them in place.
img_w = 640
img_h = 256
for _proc in (train_process, val_process):
    for _step in _proc:
        for _t in _step.get('transforms', []):
            if _t.get('name') == 'Resize':
                _t['parameters']['size'] = dict(height=img_h, width=img_w)
del _proc, _step, _t
"""


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def config(run_root):
    cfg = Path(run_root) / "config/clrnet_r18_culane.py"
    text = cfg.read_text(encoding="utf-8")
    base = text.split(MARK)[0]
    if MARK not in text:
        cfg.write_text(text + OVERRIDES, encoding="utf-8")
    new = cfg.read_text(encoding="utf-8")
    diff = "".join(difflib.unified_diff(base.splitlines(True), new.splitlines(True), "reference-run config", "L-a config"))
    (Path(run_root) / "config_diff.txt").write_text(diff, encoding="utf-8")
    print(diff)


def _find(d, key):
    if isinstance(d, dict):
        if key in d and not isinstance(d[key], (dict, list)):
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def metrics(sel, out, anchor=False):
    s = json.loads(Path(sel).read_text(encoding="utf-8"))
    f1, p, r = (_find(s, k) for k in ("f_measure", "precision", "recall"))
    res = {"split": "CULane VAL (list/val.txt, 9,675 images), official C++ evaluator, IoU 0.5, width 30",
           "f1": f1, "precision": p, "recall": r, "checkpoint_sha256": s.get("checkpoint_sha256"),
           "selection_record": str(sel), "test_used": False}
    if anchor:
        res["anchor_expected"] = "0.799 +/- 0.01"; res["anchor_pass"] = abs(float(f1) - 0.799) <= 0.01
    else:
        res["G4_threshold"] = 0.779; res["G4_pass"] = float(f1) >= 0.779
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res))


def candidate(sel, run_id, out):
    s = json.loads(Path(sel).read_text(encoding="utf-8"))
    row = {"model_id": "clrnet-r18", "split": "validation", "selection_split": "validation", "test_used_for_selection": False,
           "evidence_pass": True, "run_id": run_id, "seed": 17, "f1": _find(s, "f_measure"),
           "checkpoint": s["checkpoint"], "checkpoint_sha256": s["checkpoint_sha256"],
           "config": s["config"], "config_sha256": s["config_sha256"],
           "raw_evaluator_output": s["validation"]["raw_evaluator_output"],
           "note": "E5 L-a: last-epoch checkpoint (pre-registered, not val-selected); evidence_pass = val record exists"}
    doc = {"schema": "e5-lane-export-candidate-v1", "selection_split": "validation", "test_used_for_selection": False,
           "confirmation_runs": [row]}
    Path(out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def compare(ref, new, ckpt, cfg_path, out):
    import onnx, torch
    def io(p):
        g = onnx.load(str(p)).graph
        dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
        return {"inputs": [[i.name, dims(i)] for i in g.input], "outputs": [[o.name, dims(o)] for o in g.output],
                "sha256": sha(p)}
    r, n = io(ref), io(new)
    same_names = [x[0] for x in r["inputs"]] == [x[0] for x in n["inputs"]] and \
        [x[0] for x in r["outputs"]] == [x[0] for x in n["outputs"]]
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["net"]
    params = sum(v.numel() for k, v in state.items() if v.dtype.is_floating_point and "num_batches" not in k)
    sess_flops = None
    try:
        import onnxruntime  # noqa: F401
        from torch.utils.flop_counter import FlopCounterMode
        import os
        repo = Path("/mnt/e/Đồ án/FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance/external/lane/clrnet")
        os.chdir(repo); sys.path.insert(0, str(repo))
        from clrnet.models.registry import build_net
        from clrnet.utils.config import Config
        cfg = Config.fromfile(str(cfg_path)); cfg.backbone.pretrained = False
        m = build_net(cfg).eval()
        m.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=True)
        x = torch.zeros(1, 3, int(cfg.img_h), int(cfg.img_w))
        with FlopCounterMode(display=False) as fc, torch.inference_mode():
            m({"img": x})
        sess_flops = fc.get_total_flops() / 2e9   # FlopCounterMode counts multiply+add as 2 FLOPs -> GMACs-style GFLOPs/2
    except Exception as e:  # noqa: BLE001
        sess_flops = f"not measured: {e!r}"[:300]
    res = {"reference_800x320": r, "L-a_640x256": n, "same_tensor_names_and_order": same_names, "params": params,
           "gmacs_640x256": sess_flops, "note": "GMACs = torch FlopCounterMode total / 2 (forward only, batch 1)"}
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print("tensor | reference 800x320 | L-a 640x256")
    for (a, b) in zip(r["inputs"] + r["outputs"], n["inputs"] + n["outputs"]):
        print(f"{a[0]} | {a[1]} | {b[0]} {b[1]}")
    print("same names/order:", same_names, "params:", params, "GMACs:", sess_flops)


def last_epoch(cfg_path):
    """Index of the last trained epoch. CLRNet stops at cfg.total_iter, which the config computes with batch_size 24 before it sets
    batch_size 16, so 15 nominal epochs end after epoch 9 (the reference run too: its 10-14.pth come from resumes that train nothing)."""
    import math
    ns = {}
    exec(Path(cfg_path).read_text(encoding="utf-8"), ns)
    per_epoch = 88880 // ns["batch_size"]
    print(min(ns["epochs"], math.ceil(ns["total_iter"] / per_epoch)) - 1)


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "metrics":
        metrics(a[0], a[1], anchor="--anchor" in a)
    else:
        {"config": config, "candidate": candidate, "compare": compare, "last_epoch": last_epoch}[c](*a)
