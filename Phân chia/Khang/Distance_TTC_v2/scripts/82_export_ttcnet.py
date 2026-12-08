"""v10: export OX-M to ONNX fp32 + static int8 (QDQ, per-channel) for phone / PC CPU, same recipe as v8 (74_export_vtype).

  /d/adas_work/.venv/Scripts/python.exe scripts/82_export_ttcnet.py --run outputs/<utc>_ttcnet_<backbone>_s<seed>

Calibration pairs: stage-2 TRAIN pairs (dev sequences minus holdout). The int8 calibration method is chosen on the
HOLDOUT sequences (lowest MiD of the raw net prediction); gate G5 = int8 MiD - fp32 MiD <= v10.export.g5_dmid,
gate G4 = median latency (1 thread, batch 1 pair) <= v10.export.g4_ms. Output: outputs/<utc>_ttcnet_export/."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config, out_dir, write_json
from dtt.ttcnet.data import RealPairs
from dtt.ttcnet.model import ScaleNet

OPSET = 17


def _load_train_module():
    import importlib.util

    p = Path(__file__).resolve().parent / "77_train_ttcnet.py"
    sp = importlib.util.spec_from_file_location("t77", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def stack(ds, idx):
    a, b = zip(*[(ds[i][0].numpy(), ds[i][1].numpy()) for i in idx])
    return np.stack(a).astype(np.float32), np.stack(b).astype(np.float32)


def ort_run(path, A, B, batch=64):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate(
        [
            s.run(None, {"a": A[i : i + batch], "b": B[i : i + batch]})[0]
            for i in range(0, len(A), batch)
        ]
    )


def latency_ms(path, S, n_warm, n_runs):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, S, S)).astype(np.float32)
    for _ in range(n_warm):
        s.run(None, {"a": x, "b": x})
    t = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        s.run(None, {"a": x, "b": x})
        t.append((time.perf_counter() - t0) * 1e3)
    return dict(median=float(np.median(t)), p90=float(np.percentile(t, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    cfg = load_config()
    ex, v10 = cfg["v10"]["export"], cfg["v10"]
    src = Path(args.run)
    ck = torch.load(src / "best.pt", map_location="cpu", weights_only=False)
    n, S = ck["net"], ck["net"]["crop"]
    model = ScaleNet(ck["backbone"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval()
    run = out_dir(cfg, "ttcnet_export")
    fp32, pre, int8 = run / "oxm_fp32.onnx", run / "oxm_pre.onnx", run / "oxm_int8.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, S, S), torch.zeros(1, 3, S, S)),
        str(fp32),
        input_names=["a", "b"],
        output_names=["mu_logsigma"],
        dynamic_axes={"a": {0: "n"}, "b": {0: "n"}, "mu_logsigma": {0: "n"}},
        opset_version=OPSET,
        dynamo=False,
    )
    t77 = _load_train_module()
    hold = v10["holdout_sequences"]
    tr = t77.real_pairs(
        cfg, [s for s in cfg["v8"]["kf"]["dev_sequences"] if s not in hold]
    )
    ho = t77.noisy_eval_rows(t77.real_pairs(cfg, hold), n, seed=1234)
    rng = np.random.default_rng(cfg["seed"])
    Ac, Bc = stack(RealPairs(tr, n), rng.choice(len(tr), ex["calib_n"], replace=False))
    Ah, Bh = stack(RealPairs(ho, n), range(len(ho)))
    yh = ho.logtau.to_numpy()

    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(range(len(Ac)))

        def get_next(self):
            i = next(self.it, None)
            return None if i is None else {"a": Ac[i : i + 1], "b": Bc[i : i + 1]}

    quant_pre_process(str(fp32), str(pre))
    mid = lambda o: float(np.mean(np.abs(o[:, 0] - yh)) * 1e4)  # noqa: E731
    with torch.no_grad():
        o_torch = np.concatenate(
            [
                model(
                    torch.from_numpy(Ah[i : i + 64]), torch.from_numpy(Bh[i : i + 64])
                ).numpy()
                for i in range(0, len(Ah), 64)
            ]
        )
    o_fp32 = ort_run(fp32, Ah, Bh)
    cands = {}
    import onnx

    head_nodes = [nd.name for nd in onnx.load(str(pre)).graph.node if not nd.name.startswith("/enc/")]
    for meth in ex["calib_methods"]:
        for scope, excl in (("all", []), ("backbone", head_nodes)):  # backbone: fusion + head stay fp32
            key = f"{meth}-{scope}"
            q = run / f"oxm_int8_{key}.onnx"
            quantize_static(str(pre), str(q), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=getattr(CalibrationMethod, meth), nodes_to_exclude=excl)
            cands[key] = dict(holdout_mid=mid(ort_run(q, Ah, Bh)), n_excluded=len(excl))
            print(key, cands[key], flush=True)
    best = min(cands, key=lambda m: cands[m]["holdout_mid"])
    (run / f"oxm_int8_{best}.onnx").replace(int8)
    for m in cands:
        (run / f"oxm_int8_{m}.onnx").unlink(missing_ok=True)
    pre.unlink()
    lat_f, lat_q = (
        latency_ms(fp32, S, ex["warmup"], ex["runs"]),
        latency_ms(int8, S, ex["warmup"], ex["runs"]),
    )
    res = dict(
        source_run=str(src),
        backbone=ck["backbone"],
        crop=S,
        opset=OPSET,
        calib_n=ex["calib_n"],
        calib_candidates=cands,
        calib_chosen=best,
        holdout_mid=dict(
            torch=mid(o_torch), fp32=mid(o_fp32), int8=cands[best]["holdout_mid"]
        ),
        max_abs_fp32_vs_torch=float(np.abs(o_fp32 - o_torch).max()),
        size_mb=dict(
            fp32=fp32.stat().st_size / 2**20, int8=int8.stat().st_size / 2**20
        ),
        latency_ms_1thread=dict(fp32=lat_f, int8=lat_q),
        gates=dict(
            G4_latency=lat_q["median"] <= ex["g4_ms"],
            G5_int8_dmid=cands[best]["holdout_mid"] - mid(o_fp32) <= ex["g5_dmid"],
        ),
        sigma_scale=ck["sigma_scale"],
    )
    write_json(run / "oxm_meta.json", res, cfg)
    print(res)


if __name__ == "__main__":
    main()
