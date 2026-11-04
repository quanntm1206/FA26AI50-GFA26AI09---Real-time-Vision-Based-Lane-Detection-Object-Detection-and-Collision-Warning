"""Replace every GridSample (bilinear, zeros padding, align_corners=1, batch 1, static H/W) of a CLRNet ONNX by an exact
Gather-based bilinear sampler. ORT's GridSample kernel is ~45 % of the CLRNet head time (PC CPU profile, 2026-11-04);
the 4-tap gather does the same arithmetic on [C, Ho*Wo] tensors.

  python scripts/phone/clrnet_gridsample_rewrite.py --model in.onnx --out out.onnx [--input-wh 800 320]
Checks: max abs error of the rewritten model vs the original on 5 random inputs (and timing on ORT CPU), printed + <out>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    g = model.graph
    new_nodes, inits, n_done = [], [], 0

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    for node in g.node:
        if node.op_type != "GridSample":
            new_nodes.append(node)
            continue
        at = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        assert at.get("align_corners") == 1 and at.get("mode") in (b"bilinear", b"linear") and at.get("padding_mode", b"zeros") == b"zeros", at
        x, grid = node.input
        _, C, H, W = shapes[x][-4:]
        assert H > 0 and W > 0 and C > 0, f"{node.name}: need static C/H/W, got {shapes.get(x)}"
        p = node.name.replace("/", "_") + "_gs"
        mk = lambda op, ins, outs=None, **kw: (new_nodes.append(helper.make_node(op, ins, outs or [f"{p}_{op}_{len(new_nodes)}"], **kw)),
                                               (outs or [f"{p}_{op}_{len(new_nodes) - 1}"])[0])[1]
        # grid [1, Ho, Wo, 2] -> gx, gy [1, Ho, Wo]
        gx = mk("Gather", [grid, const(f"{p}_i0", np.array(0, np.int64))], axis=3)
        gy = mk("Gather", [grid, const(f"{p}_i1", np.array(1, np.int64))], axis=3)
        # align_corners=1: ix = (gx + 1) / 2 * (W - 1)
        one = const(f"{p}_one", np.array(1.0, np.float32))
        ix = mk("Mul", [mk("Add", [gx, one]), const(f"{p}_sx", np.array((W - 1) / 2.0, np.float32))])
        iy = mk("Mul", [mk("Add", [gy, one]), const(f"{p}_sy", np.array((H - 1) / 2.0, np.float32))])
        x0 = mk("Floor", [ix]); y0 = mk("Floor", [iy])
        x1 = mk("Add", [x0, one]); y1 = mk("Add", [y0, one])
        wx1 = mk("Sub", [ix, x0]); wy1 = mk("Sub", [iy, y0])
        wx0 = mk("Sub", [one, wx1]); wy0 = mk("Sub", [one, wy1])
        zero = const(f"{p}_zero", np.array(0.0, np.float32))
        wmax, hmax = const(f"{p}_wmax", np.array(W - 1, np.float32)), const(f"{p}_hmax", np.array(H - 1, np.float32))
        flatC = const(f"{p}_flat", np.array([1, C, H * W], np.int64))
        xf = mk("Reshape", [x, flatC])                                   # [1, C, H*W]
        acc = None
        for xc, wxc in ((x0, wx0), (x1, wx1)):
            inx = mk("Cast", [mk("And", [mk("GreaterOrEqual", [xc, zero]), mk("LessOrEqual", [xc, wmax])])], to=TensorProto.FLOAT)
            xcl = mk("Clip", [xc, zero, wmax])
            for yc, wyc in ((y0, wy0), (y1, wy1)):
                iny = mk("Cast", [mk("And", [mk("GreaterOrEqual", [yc, zero]), mk("LessOrEqual", [yc, hmax])])], to=TensorProto.FLOAT)
                ycl = mk("Clip", [yc, zero, hmax])
                idx = mk("Cast", [mk("Add", [mk("Mul", [ycl, const(f"{p}_W{len(inits)}", np.array(W, np.float32))]), xcl])],
                         to=TensorProto.INT64)                            # [1, Ho, Wo]
                w = mk("Mul", [mk("Mul", [wxc, wyc]), mk("Mul", [inx, iny])])  # [1, Ho, Wo]
                v = mk("Gather", [xf, idx], axis=2)                       # [1, C, 1, Ho, Wo]
                v = mk("Squeeze", [v, const(f"{p}_ax{len(inits)}", np.array([2], np.int64))])  # [1, C, Ho, Wo]
                t = mk("Mul", [v, mk("Unsqueeze", [w, const(f"{p}_ux{len(inits)}", np.array([1], np.int64))])])
                acc = t if acc is None else mk("Add", [acc, t])
        new_nodes.append(helper.make_node("Identity", [acc], list(node.output)))
        n_done += 1
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(inits)
    name_nodes(model)
    return model, n_done


def name_nodes(model: onnx.ModelProto) -> None:
    """ORT 1.20 (Android) GatherSliceToSplitFusion builds fused names from node names; unnamed nodes collide
    ("two nodes with same node name"). Give every unnamed node a unique name (numerics unchanged)."""
    for i, n in enumerate(model.graph.node):
        if not n.name:
            n.name = f"/gs_rewrite/{n.op_type}_{i}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = onnx.load(str(a.model))
    m2, n = rewrite(m)
    onnx.checker.check_model(m2)
    onnx.save(m2, str(a.out))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s1 = ort.InferenceSession(str(a.model), so, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(str(a.out), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(17)
    feeds_list = []
    for _ in range(5):
        feeds_list.append({i.name: rng.random([d if isinstance(d, int) and d > 0 else 1 for d in i.shape], dtype=np.float32)
                           for i in s1.get_inputs()})
    err = max(float(np.abs(s1.run(None, f)[0] - s2.run(None, f)[0]).max()) for f in feeds_list)

    def tm(s):
        for f in feeds_list:
            s.run(None, f)
        t0 = time.perf_counter()
        for _ in range(4):
            for f in feeds_list:
                s.run(None, f)
        return (time.perf_counter() - t0) / 20 * 1000

    r = {"model": a.model.name, "model_sha256": sha(a.model), "out": a.out.name, "out_sha256": sha(a.out),
         "gridsample_replaced": n, "max_abs_err": err, "ort_cpu_1thread_ms": {"orig": tm(s1), "rewritten": tm(s2)}}
    a.out.with_suffix(".json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
