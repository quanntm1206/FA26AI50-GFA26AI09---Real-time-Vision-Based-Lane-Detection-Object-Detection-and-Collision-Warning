"""amendment 58 step 6 (level 3): QDQ export of the openpilot v0.11.2 driving_supercombo.onnx for the A73 Hexagon HTP.

Same recipe as export_student_qdq.py (onnxruntime get_qnn_qdq_config: activations u16, weights u8 per-channel, QNN-compatible QDQ).
The model has 7 inputs (new_img u8, desire, traffic_convention, action_t, state_img_q u8, state_desire_q, state_feat_q).
Calibration / held-out input sets: scripts/oprun/op_offline.py (read-only import) has no input-dump option, so the sets are built here
with the same code: A73 video -> 20 Hz grid -> warp_to_model / pack_yuv420_6ch (img and big_img from one camera, as op_offline) ->
fp32 OpModel on ORT CPU rolled over the whole video, so the recurrent inputs (state_img_q / state_desire_q / state_feat_q) are the
runner state at that step (teacher forced from the fp32 model). 200 calibration sets and 20 held-out sets are interleaved steps of
that run, disjoint.
  python scripts/phone/export_op_qdq.py --video <LaneTeach_..._082052.mp4> --seg 20261004_082052 --out E:/week_runs/a58/level3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "oprun"))

HB_5 = slice(6, 31, 6)   # op_offline.HARD_BRAKE_5 (meta indices, after sigmoid)
HB_3 = slice(4, 31, 6)   # HARD_BRAKE_3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_fp32(model):
    """The openpilot export keeps fp16 weights and fp16 activations behind Cast nodes; QDQ needs a single float type (QuantizeLinear T1),
    so promote fp16 initializers / Cast(to=fp16) / value_info to fp32 in place (inputs and outputs are already fp32 / u8)."""
    import onnx
    from onnx import TensorProto as TP, numpy_helper
    g = model.graph
    for i, t in enumerate(list(g.initializer)):
        if t.data_type == TP.FLOAT16:
            g.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))
    for n in g.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == TP.FLOAT16:
                a.i = TP.FLOAT
            if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TP.FLOAT16:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    del g.value_info[:]
    return model


def where_mask_to_arith(model, fill: float = -1e4):
    """Where(const_bool_mask, scalar, x) -> Mul(x, keep) + add_mask. The openpilot causal-attention masked_fill fills with -inf: that makes
    the QDQ calibration range of the node infinite (NaN scales) and the QNN HTP rejects ElementWiseSelect (graphAddNode 6007), so the
    constant mask becomes two float constants and the fill a finite -1e4 (softmax output identical after exp)."""
    from onnx import TensorProto as TP, helper, numpy_helper
    g = model.graph
    init = {t.name: t for t in g.initializer}
    out = []
    for n in g.node:
        if n.op_type == "Where" and n.input[0] in init and n.input[1] in init:
            cond = numpy_helper.to_array(init[n.input[0]]).astype(bool)
            keep, add = (~cond).astype(np.float32), np.where(cond, np.float32(fill), np.float32(0))
            kn, an = n.name + "_keep", n.name + "_addmask"
            g.initializer.extend([numpy_helper.from_array(keep, kn), numpy_helper.from_array(add.astype(np.float32), an)])
            mul = n.output[0] + "_x_keep"
            out += [helper.make_node("Mul", [n.input[2], kn], [mul], name=n.name + "_mul"),
                    helper.make_node("Add", [mul, an], [n.output[0]], name=n.name + "_add")]
        else:
            out.append(n)
    del g.node[:]
    g.node.extend(out)
    return model


def pick_steps(n_steps: int, n_calib: int, n_held: int) -> tuple[list[int], list[int]]:
    """Disjoint step indices spread over [0, n_steps): n_calib + n_held evenly spaced, every (n_calib+n_held)/n_held-th one held out."""
    total = n_calib + n_held
    if n_steps < total:
        raise ValueError(f"{n_steps} steps < {total} sets")
    idx = [int(i) for i in np.linspace(0, n_steps - 1, total).round()]
    if len(set(idx)) != total:
        raise ValueError("duplicate step indices")
    every = total // n_held
    held = idx[every // 2::every][:n_held]
    hs = set(held)
    return [i for i in idx if i not in hs], held


def agreement(ref_raw: np.ndarray, q_raw: np.ndarray, parse) -> dict:
    """Max |diff| of fp32 vs QDQ for one input set: raw outputs, lead x (all 3 slots x 6 times, and slot0 t=0), lead prob, hard-brake probs
    (HARD_BRAKE_5 and _3 over the 5 / 2 horizons that the FCW buffers read), plus the raw argmax-free sign test of the two thresholds."""
    r, q = parse(ref_raw), parse(q_raw)
    d = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())   # noqa: E731
    return {
        "raw": d(ref_raw, q_raw),
        "lead_x_all": d(r["lead"][..., 0], q["lead"][..., 0]),
        "lead_x_slot0_t0": d(r["lead"][0, 0, 0, 0], q["lead"][0, 0, 0, 0]),
        "lead_prob": d(r["lead_prob"], q["lead_prob"]),
        "hb5": d(r["meta"][0, HB_5], q["meta"][0, HB_5]),
        "hb3": d(r["meta"][0, HB_3], q["meta"][0, HB_3]),
    }


def summarize(rows: list[dict]) -> dict:
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k] = {"max": float(v.max()), "mean": float(v.mean())}
    return out


def build_sets(video: Path, seg: str, calib_json: Path, n_total_steps: int, wanted: set[int]):
    """Roll the fp32 OpModel over the video; return (feeds {step: dict}, n_steps_run)."""
    import op_offline as op
    c = json.loads(calib_json.read_text(encoding="utf-8"))[seg]
    e = op.euler_from_vp(float(c["cx"]), float(c["v0"]), op.A73_K)
    m_main, m_big = op.get_warp_matrix(e, op.A73_K, False), op.get_warp_matrix(e, op.A73_K, True)
    model = op.OpModel(providers=["CPUExecutionProvider"])
    feeds: dict[int, dict] = {}
    for n, (_, _, bgr) in enumerate(op.video_frames(video, op.DT_MDL)):
        if n >= n_total_steps:
            break
        img = op.pack_yuv420_6ch(op.warp_to_model(bgr, m_main))
        big = op.pack_yuv420_6ch(op.warp_to_model(bgr, m_big))
        if n in wanted:
            f = {"new_img": np.stack([img, big]), "desire": model.desire.copy(), "traffic_convention": model.traffic.copy(),
                 "action_t": model.action_t.copy()}
            f.update({k: v.copy() for k, v in model.state.items()})
            feeds[n] = f
        model.step(img, big)
    return feeds, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, default=Path("E:/ext/openpilot/openpilot/selfdrive/modeld/models/driving_supercombo.onnx"))
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--calib-json", type=Path, default=Path("E:/week_runs/calib_a73.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--n-held", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2400, help="grid steps rolled (20 Hz), the sets are spread over them")
    ap.add_argument("--act", choices=["u8", "u16"], default="u16")
    a = ap.parse_args()
    import onnxruntime as ort
    import op_offline as op
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config, qnn_preprocess_model

    a.out.mkdir(parents=True, exist_ok=True)
    calib_steps, held_steps = pick_steps(a.steps, a.n_calib, a.n_held)
    cache = a.out / "calib_sets.npz"
    if cache.is_file():
        z = np.load(cache)
        calib_steps, held_steps = z["calib_steps"].tolist(), z["held_steps"].tolist()
        feeds = {s: {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{s}/")} for s in calib_steps + held_steps}
        ran = int(z["ran"])
    else:
        feeds, ran = build_sets(a.video, a.seg, a.calib_json, a.steps, set(calib_steps) | set(held_steps))
        if ran < a.steps:   # video shorter than --steps: re-pick on the real length
            calib_steps, held_steps = pick_steps(ran, a.n_calib, a.n_held)
            feeds, ran = build_sets(a.video, a.seg, a.calib_json, ran, set(calib_steps) | set(held_steps))
        np.savez(cache, calib_steps=calib_steps, held_steps=held_steps, ran=ran,
                 **{f"s{s}/{k}": v for s, f in feeds.items() for k, v in f.items()})
    print(f"sets: {len(feeds)} of {ran} steps (cache {cache})")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib_steps)

        def get_next(self):
            s = next(self.it, None)
            return None if s is None else feeds[s]

    import onnx
    f32 = a.out / "supercombo_fp32_promoted.onnx"
    onnx.save(where_mask_to_arith(to_fp32(onnx.load(str(a.onnx)))), str(f32))
    ref0 = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    ref1 = ort.InferenceSession(str(f32), providers=["CPUExecutionProvider"])
    f0 = feeds[held_steps[0]]
    promote_diff = float(np.abs(ref0.run(["outputs"], f0)[0] - ref1.run(["outputs"], f0)[0]).max())
    print(f"fp16->fp32 + Where->arith mask max|diff| on one held set: {promote_diff:.3e}")
    del ref0, ref1
    pre = a.out / "supercombo_preproc.onnx"
    preprocess_error = None
    try:
        changed = qnn_preprocess_model(str(f32), str(pre))
    except TypeError as e:   # onnxruntime 1.26 + onnx 1.23: metadata_props dict.update bug in qnn/preprocess.py -> quantize the original graph
        print(f"qnn_preprocess_model failed ({e}); quantizing the unpreprocessed model")
        changed, preprocess_error = False, str(e)
    src = pre if changed else f32
    act = QuantType.QUInt16 if a.act == "u16" else QuantType.QUInt8
    cfg = get_qnn_qdq_config(str(src), Reader(), activation_type=act, weight_type=QuantType.QUInt8, per_channel=True)
    out = a.out / f"supercombo_qdq_{a.act}_pc.onnx"
    quantize(str(src), str(out), cfg)

    ref = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rows = []
    for s in held_steps:
        f = feeds[s]
        rows.append(agreement(ref.run(["outputs"], f)[0], q.run(["outputs"], f)[0], op.parse_outputs))
    rep = {"onnx_fp32": str(a.onnx), "onnx_fp32_sha256": sha256(a.onnx), "qdq": out.name, "qdq_sha256": sha256(out),
           "qdq_bytes": out.stat().st_size, "activation": a.act, "weights": "u8 per-channel",
           "calibration": {"n_sets": len(calib_steps), "source": "A73 video via op_offline warp code (no input-dump option in op_offline.py); "
                           "recurrent inputs = rolled fp32 runner state (teacher forced)", "video": str(a.video), "seg": a.seg,
                           "steps": calib_steps[:3] + ["..."] + calib_steps[-2:]},
           "held_out": {"n_sets": len(held_steps), "steps": held_steps, "per_metric": summarize(rows)},
           "fp16_to_fp32_promotion_max_abs_diff": promote_diff, "preprocess_changed_model": bool(changed), "preprocess_error": preprocess_error, "onnxruntime": ort.__version__}
    (a.out / f"export_op_qdq_{a.act}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep["held_out"]["per_metric"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
