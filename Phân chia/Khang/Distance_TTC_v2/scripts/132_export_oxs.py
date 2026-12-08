"""v13: export OX-S to ONNX fp32 + static int8 (QDQ, per-channel), same recipe as the OX-M export (scripts/82).

  /d/adas_work/.venv/Scripts/python.exe scripts/132_export_oxs.py --run outputs/<utc>_oxs_s<seed>

Calibration: 300 stage-2 TRAIN pairs (KITTI dev minus holdout + nuScenes train). The calibration method / quantised scope is chosen on
the KITTI HOLDOUT pairs (lowest MiD of the decoded log tau). Latency: 1 thread, batch 1 pair, CPU of this machine.
Output: outputs/<utc>_oxs_export/{oxs_fp32.onnx, oxs_int8.onnx, oxs_meta.json}."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import load_config, out_dir, write_json  # noqa: E402
from dtt.v13 import oxs  # noqa: E402
from dtt.v13 import pairs as PR  # noqa: E402

OPSET = 17


def _t131():
    sp = importlib.util.spec_from_file_location(
        "t131", Path(__file__).resolve().parent / "131_train_oxs.py"
    )
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def stack(ds, idx):
    a, b = zip(*[(ds[i][0].numpy(), ds[i][1].numpy()) for i in idx])
    return np.stack(a).astype(np.float32), np.stack(b).astype(np.float32)


def sess(path, threads=None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = so.inter_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_run(path, A, B, batch=64):
    s = sess(path)
    return np.concatenate(
        [
            s.run(None, {"earlier": A[i : i + batch], "later": B[i : i + batch]})[0]
            for i in range(0, len(A), batch)
        ]
    )


def latency_ms(path, p, n_warm, n_runs):
    s = sess(path, 1)
    rng = np.random.default_rng(0)
    e = rng.random((1, 3, oxs.s_earlier(p), oxs.s_earlier(p))).astype(np.float32)
    l = rng.random((1, 3, p["s_later"], p["s_later"])).astype(np.float32)
    for _ in range(n_warm):
        s.run(None, {"earlier": e, "later": l})
    t = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        s.run(None, {"earlier": e, "later": l})
        t.append((time.perf_counter() - t0) * 1e3)
    return dict(
        median=float(np.median(t)),
        mean=float(np.mean(t)),
        p95=float(np.percentile(t, 95)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    cfg = load_config()
    ex = cfg["v10"]["export"]
    src = Path(args.run)
    ck = torch.load(src / "best.pt", map_location="cpu", weights_only=False)
    p, n = ck["p"], ck["net"]
    model = oxs.OXS(ck["backbone"], p, pretrained=False)
    model.load_state_dict(ck["state"], strict=False)
    model.eval()
    run = out_dir(cfg, "oxs_export")
    fp32, pre, int8 = run / "oxs_fp32.onnx", run / "oxs_pre.onnx", run / "oxs_int8.onnx"
    SE, SL = oxs.s_earlier(p), p["s_later"]
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, SE, SE), torch.zeros(1, 3, SL, SL)),
        str(fp32),
        input_names=["earlier", "later"],
        output_names=["out"],
        dynamic_axes={"earlier": {0: "n"}, "later": {0: "n"}, "out": {0: "n"}},
        opset_version=OPSET,
        dynamo=False,
    )
    D = _t131().load_data(cfg)
    tr = pd.concat([D["k_tr"], D["n_tr"]], ignore_index=True)
    ho = PR.noisy_boxes(D["k_ho"], n["size_jitter"], n["dev_noise_seed"])
    rng = np.random.default_rng(cfg["seed"])
    Ac, Bc = stack(
        PR.RealPairsS(tr, n, p=p), rng.choice(len(tr), ex["calib_n"], replace=False)
    )
    Ah, Bh = stack(PR.RealPairsS(ho, n, p=p), range(len(ho)))
    yh = ho.logtau.to_numpy()
    nb = p["n_bins"]
    mid = lambda o: float(np.mean(np.abs(o[:, nb] - yh)) * 1e4)  # noqa: E731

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
            return (
                None
                if i is None
                else {"earlier": Ac[i : i + 1], "later": Bc[i : i + 1]}
            )

    quant_pre_process(str(fp32), str(pre))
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
    import onnx

    head_nodes = [
        nd.name
        for nd in onnx.load(str(pre)).graph.node
        if not nd.name.startswith("/enc/")
    ]
    cands = {}
    for meth in ex["calib_methods"]:
        for scope, excl in (("backbone", head_nodes),):  # "all" (sampler MatMuls int8) is unsupported per-channel in ORT and was 313 vs 194 MiD
            key = f"{meth}-{scope}"
            q = run / f"oxs_int8_{key}.onnx"
            quantize_static(
                str(pre),
                str(q),
                Reader(),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=getattr(CalibrationMethod, meth),
                nodes_to_exclude=excl,
            )
            cands[key] = dict(holdout_mid=mid(ort_run(q, Ah, Bh)), n_excluded=len(excl))
            print(key, cands[key], flush=True)
    best = min(cands, key=lambda m: cands[m]["holdout_mid"])
    (run / f"oxs_int8_{best}.onnx").replace(int8)
    for m in cands:
        (run / f"oxs_int8_{m}.onnx").unlink(missing_ok=True)
    pre.unlink()
    lat_f, lat_q = (
        latency_ms(fp32, p, ex["warmup"], ex["runs"]),
        latency_ms(int8, p, ex["warmup"], ex["runs"]),
    )
    res = dict(
        source_run=str(src),
        backbone=ck["backbone"],
        p=p,
        opset=OPSET,
        calib_n=ex["calib_n"],
        calib_candidates=cands,
        calib_chosen=best,
        holdout_mid=dict(
            torch=mid(o_torch),
            fp32=mid(o_fp32),
            int8=cands[best]["holdout_mid"],
            box_ratio=float(np.mean(np.abs(PR.box_ratio_logtau(ho) - yh)) * 1e4),
        ),
        max_abs_fp32_vs_torch=float(np.abs(o_fp32 - o_torch).max()),
        size_mb=dict(
            fp32=fp32.stat().st_size / 2**20, int8=int8.stat().st_size / 2**20
        ),
        latency_ms_1thread_per_pair=dict(fp32=lat_f, int8=lat_q),
        sigma_scale=ck["sigma_scale"],
        crop_pad=n["crop_pad"],
        min_box_px=n["min_box_px"],
    )
    write_json(run / "oxs_meta.json", res, cfg)
    print(res)


if __name__ == "__main__":
    main()
