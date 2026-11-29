import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "phone"))
import export_op_qdq as eq  # noqa: E402


def test_pick_steps_disjoint_and_sized():
    calib, held = eq.pick_steps(2400, 200, 20)
    assert len(calib) == 200 and len(held) == 20
    assert not set(calib) & set(held)
    assert calib == sorted(calib) and held == sorted(held)
    assert 0 in calib or 0 in held
    assert max(calib + held) <= 2399


def test_pick_steps_too_short():
    with pytest.raises(ValueError):
        eq.pick_steps(100, 200, 20)


def _parse(raw):
    meta = np.zeros((1, 55), np.float32)
    meta[0, :] = raw[0, :55]
    lead = np.zeros((1, 3, 6, 4), np.float32)
    lead.flat[:72] = raw[0, 55:127]
    return {"meta": meta, "lead": lead, "lead_prob": raw[:, 127:130]}


def test_agreement_zero_and_nonzero():
    rng = np.random.default_rng(0)
    raw = rng.random((1, 130), dtype=np.float32)
    z = eq.agreement(raw, raw, _parse)
    assert all(v == 0.0 for v in z.values())
    q = raw.copy()
    q[0, 6] += 0.25          # a HARD_BRAKE_5 meta index
    q[0, 55] += 0.5          # lead[0,0,0,0] = lead x of slot 0 at t=0
    d = eq.agreement(raw, q, _parse)
    assert d["hb5"] == pytest.approx(0.25, abs=1e-6)
    assert d["lead_x_slot0_t0"] == pytest.approx(0.5, abs=1e-6)
    assert d["lead_x_all"] >= d["lead_x_slot0_t0"]
    assert d["hb3"] == 0.0


def test_summarize():
    s = eq.summarize([{"a": 1.0}, {"a": 3.0}])
    assert s["a"] == {"max": 3.0, "mean": 2.0}


def test_to_fp32_promotes_fp16_graph():
    import onnx
    from onnx import TensorProto as TP, helper, numpy_helper
    w = numpy_helper.from_array(np.ones((2, 2), np.float16), "w")
    nodes = [helper.make_node("Cast", ["x"], ["xh"], to=TP.FLOAT16), helper.make_node("MatMul", ["xh", "w"], ["yh"]),
             helper.make_node("Cast", ["yh"], ["y"], to=TP.FLOAT)]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TP.FLOAT, [1, 2])],
                          [helper.make_tensor_value_info("y", TP.FLOAT, [1, 2])], [w],
                          value_info=[helper.make_tensor_value_info("xh", TP.FLOAT16, [1, 2])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    m = eq.to_fp32(m)
    assert m.graph.initializer[0].data_type == TP.FLOAT
    assert [a.i for n in m.graph.node if n.op_type == "Cast" for a in n.attribute] == [TP.FLOAT, TP.FLOAT]
    assert len(m.graph.value_info) == 0
    import onnxruntime as ort
    out = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": np.array([[1, 2]], np.float32)})[0]
    assert out.tolist() == [[3.0, 3.0]]
