"""amendment 58c part B: QDQ export of the flowpilot f2 supercombo.onnx (flowdriveai/flowpilot, GPL-3.0, sha256 69c1f8f7..) for the A73 Hexagon HTP.

Same recipe as export_op_qdq.py (onnxruntime get_qnn_qdq_config: activations u16, weights u8 per-channel). The f2 graph is already fp32 and has no Where
node (Conv / BatchNormalization / Gemm / Elu / Relu / Add / Concat / Reshape ...), so neither the fp16 promotion nor the mask rewrite is needed.
Calibration / held-out sets: the f2 model (scripts/ext_fcw/flowpilot_run.FlowModel, read-only import) is rolled over an A73 video exactly as in the amendment 59b
runner (teacher forced fp32 state, input_imgs = two stacked 6-channel frames); 200 calibration and 20 held-out sets are disjoint interleaved steps.
  python -m scripts.phone.export_flow_qdq --video <LaneTeach_..._082052.mp4> --seg 20261004_082052 --out E:/week_runs/a58/level3_overnight/flowpilot
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.ext_fcw import flowpilot_run as fr
from scripts.oprun import op_offline as o
from scripts.phone.export_op_qdq import pick_steps


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_sets(video: Path, calib: dict, n_steps: int, wanted: set[int]):
    e = o.euler_from_vp(float(calib["cx"]), float(calib["v0"]), o.A73_K)
    m = o.get_warp_matrix(e, o.A73_K, False)
    model = fr.FlowModel(threads=2)
    feeds: dict[int, dict] = {}
    n = -1
    for n, (_, _, bgr) in enumerate(o.video_frames(video, o.DT_MDL)):
        if n >= n_steps:
            break
        img = o.pack_yuv420_6ch(o.warp_to_model(bgr, m))
        # same buffer update as FlowModel.step, but keep the inputs of the step
        model.buf[0, 0:6] = model.buf[0, 6:12]
        model.buf[0, 6:12] = img.astype(np.float32)
        feed = {"input_imgs": model.buf.copy(), "desire": model.desire.copy(), "traffic_convention": model.traffic.copy(),
                "initial_state": model.state.copy()}
        if n in wanted:
            feeds[n] = feed
        raw = model.sess.run(None, feed)[0]
        model.state[0] = fr.parse_outputs(raw)["state"]
    return feeds, n + 1


def agreement(ref_raw: np.ndarray, q_raw: np.ndarray) -> dict:
    r, q = fr.parse_outputs(ref_raw), fr.parse_outputs(q_raw)
    d = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())   # noqa: E731
    return {"raw": d(ref_raw, q_raw), "lead_x_all": d(r["lead"][..., 0], q["lead"][..., 0]), "lead_x_slot0_t0": d(r["lead"][0, 0, 0], q["lead"][0, 0, 0]),
            "lead_prob": d(r["lead_prob"], q["lead_prob"]), "hb5": d(r["brake5"], q["brake5"]), "hb3": d(r["brake3"], q["brake3"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, default=fr.ONNX_PATH)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--calib-json", type=Path, default=Path("E:/week_runs/a58/calib_a73_t11.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--n-held", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2400)
    a = ap.parse_args()
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

    a.out.mkdir(parents=True, exist_ok=True)
    calib = json.loads(a.calib_json.read_text(encoding="utf-8"))[a.seg]
    calib_steps, held_steps = pick_steps(a.steps, a.n_calib, a.n_held)
    feeds, ran = build_sets(a.video, calib, a.steps, set(calib_steps) | set(held_steps))
    if ran < a.steps:
        calib_steps, held_steps = pick_steps(ran, a.n_calib, a.n_held)
        feeds, ran = build_sets(a.video, calib, ran, set(calib_steps) | set(held_steps))
    print(f"sets: {len(feeds)} of {ran} steps")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib_steps)

        def get_next(self):
            s = next(self.it, None)
            return None if s is None else feeds[s]

    src, pre, err = a.onnx, a.out / "flowpilot_f2_preproc.onnx", None
    try:
        if qnn_preprocess_model(str(a.onnx), str(pre)):
            src = pre
    except Exception as e:   # noqa: BLE001  (ort 1.26 + onnx 1.23 metadata_props bug, as in export_op_qdq)
        err = str(e)
        print(f"qnn_preprocess_model failed ({e}); quantizing the original graph")
    cfg = get_qnn_qdq_config(str(src), Reader(), activation_type=QuantType.QUInt16, weight_type=QuantType.QUInt8, per_channel=True)
    out = a.out / "flowpilot_f2_qdq_u16_pc.onnx"
    quantize(str(src), str(out), cfg)

    ref = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rows = [agreement(ref.run(None, feeds[s])[0], q.run(None, feeds[s])[0]) for s in held_steps]
    summ = {k: {"max": float(max(r[k] for r in rows)), "mean": float(np.mean([r[k] for r in rows]))} for k in rows[0]}
    rep = {"onnx_fp32": str(a.onnx), "onnx_fp32_sha256": sha256(a.onnx), "qdq": out.name, "qdq_sha256": sha256(out), "qdq_bytes": out.stat().st_size,
           "activation": "u16", "weights": "u8 per-channel", "preprocess_used": src == pre, "preprocess_error": err,
           "calibration": {"n_sets": len(calib_steps), "video": str(a.video), "seg": a.seg, "source": "FlowModel rolled over the A73 video, teacher forced fp32 state"},
           "held_out": {"n_sets": len(held_steps), "steps": held_steps, "per_metric": summ}, "onnxruntime": ort.__version__}
    (a.out / "export_flow_qdq_u16.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
