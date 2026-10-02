"""Environment gate (ENV-01). Run inside the environment that trains/infers; copy the output into the submission as env/gate_env.json.

Usage: python gates/gate_env.py --out env/gate_env.json
Checks: Python 3.11; torch build +cu128 with CUDA available; ultralytics == 8.4.171; ONNX Runtime really executes on
CUDAExecutionProvider (a session is run - listing providers is not enough, ORT silently falls back to CPU when CUDA/cuDNN
DLLs are missing); GPU memory >= 8 GB. The GPU name is recorded; only an RTX 4060 laptop makes runtime results FINAL.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PASS, FAIL = "PASS", "FAIL"


def _check(fn):
    try:
        ok, detail = fn()
        return {"status": PASS if ok else FAIL, "detail": detail}
    except Exception as exc:  # missing package etc. is a FAIL with the reason, not a crash
        return {"status": FAIL, "detail": f"{type(exc).__name__}: {exc}"}


def py311():
    v = sys.version_info
    return (v.major, v.minor) == (3, 11), platform.python_version()


def torch_cu128():
    import torch
    return ("+cu128" in torch.__version__ and torch.cuda.is_available()), f"torch {torch.__version__}, cuda_available={torch.cuda.is_available()}"


def ultralytics_pin():
    import ultralytics
    return ultralytics.__version__ == "8.4.171", f"ultralytics {ultralytics.__version__}"


def ort_cuda_real():
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 9)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    sess.run(None, {"x": np.ones((1, 4), np.float32)})
    active = sess.get_providers()
    return active[0] == "CUDAExecutionProvider", f"onnxruntime {ort.__version__}, active providers {active}"


def gpu_8gb():
    import torch
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 1024 ** 3
    return gb >= 7.5, f"{p.name}: {gb:.1f} GiB"  # 8 GB cards report ~7.6-8.0 GiB


def info():
    out: dict[str, object] = {"python": platform.python_version(), "platform": platform.platform(),
                              "created_utc": datetime.now(timezone.utc).isoformat()}
    gpu: str | None = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out["torch"] = torch.__version__
    except Exception:
        pass
    out["gpu_name"] = gpu
    out["final_runtime_machine"] = bool(gpu and "4060" in gpu)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    checks = {"python_3_11": _check(py311), "torch_cu128_cuda": _check(torch_cu128), "ultralytics_8_4_171": _check(ultralytics_pin),
              "onnxruntime_cuda_ep_real": _check(ort_cuda_real), "gpu_memory_8gb": _check(gpu_8gb)}
    report = {"schema": "handoff-gate-env-v1", "status": PASS if all(c["status"] == PASS for c in checks.values()) else FAIL,
              "checks": checks, "info": info()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for k, c in checks.items():
        print(f"{k:28s} {c['status']}  {c['detail']}")
    print("ENV", report["status"], "| gpu:", report["info"].get("gpu_name"), "| final machine:", report["info"]["final_runtime_machine"])
    return 0 if report["status"] == PASS else 2


if __name__ == "__main__":
    raise SystemExit(main())
