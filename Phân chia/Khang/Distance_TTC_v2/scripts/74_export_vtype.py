"""v8 step 8: export the body-type classifier to ONNX fp32 + static int8 (QDQ) and check it (gate G4).

  /d/adas_work/.venv/Scripts/python.exe scripts/74_export_vtype.py [--run <vtype run folder>]

Out: outputs/<utc>_vtype_export/{vtype_fp32.onnx, vtype_int8.onnx, vtype_meta.json, export.json}
  vtype_meta.json = what an app needs: classes, input size, mean/std, temperature, heights, reject classes.
Checks on VTID2 test (eval transform): torch vs fp32 top-1 agreement; int8 vs fp32 agreement (>= 98 %) and accuracy drop
(<= 1 point); latency per crop, ORT CPU, 1 thread, batch 1 (G4: int8 <= 5 ms). Calibration: v8.export.calib_n VTID2 train
images (eval transform, seed 17)."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, latest_run, load_config, out_dir, root, write_json
from dtt.vtype.data import MEAN, STD, VTID2, load_split
from dtt.vtype.model import build, macro_f1

OPSET = 17


def size_mb(p):
    return p.stat().st_size / 2**20


def latency_ms(path, size, n_warm, n_runs):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    name = s.get_inputs()[0].name
    for _ in range(n_warm):
        s.run(None, {name: x})
    t = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        s.run(None, {name: x})
        t.append((time.perf_counter() - t0) * 1e3)
    return dict(median=float(np.median(t)), p90=float(np.percentile(t, 90)))


def ort_logits(path, X, batch=64):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return np.concatenate(
        [s.run(None, {name: X[i : i + batch]})[0] for i in range(0, len(X), batch)]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    args = ap.parse_args()
    cfg = load_config()
    v8, ex = cfg["v8"], cfg["v8"]["export"]
    if args.run:
        run_dir = PROJECT_DIR / "outputs" / args.run
    else:
        summ = json.loads(
            (latest_run(cfg, "vtype_summary") / "vtype_summary.json").read_text()
        )
        run_dir = PROJECT_DIR / "outputs" / summ["deployed_run"]
    rj = json.loads((run_dir / "run.json").read_text())
    classes, size = rj["classes"], v8["img_size"]
    model = build(rj["backbone"], len(classes), pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    run = out_dir(cfg, "vtype_export")
    fp32, int8, pre = (
        run / "vtype_fp32.onnx",
        run / "vtype_int8.onnx",
        run / "vtype_pre.onnx",
    )
    torch.onnx.export(
        model,
        torch.zeros(1, 3, size, size),
        str(fp32),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}},
        opset_version=OPSET,
        dynamo=False,
    )
    base = root() / v8["vtid2_dir"]
    sp = PROJECT_DIR / "protocols" / "vtid2_split.json"
    tr = load_split(sp, "train")
    rng = np.random.default_rng(cfg["seed"])
    cal_items = [tr[i] for i in rng.choice(len(tr), ex["calib_n"], replace=False)]
    cal = VTID2(base, cal_items, classes, size, train=False)
    Xc = np.stack([cal[i][0].numpy() for i in range(len(cal))]).astype(np.float32)
    val = VTID2(base, load_split(sp, "val"), classes, size, train=False)
    Xv = np.stack([val[i][0].numpy() for i in range(len(val))]).astype(np.float32)
    test = VTID2(base, load_split(sp, "test"), classes, size, train=False)
    Xt = np.stack([test[i][0].numpy() for i in range(len(test))]).astype(np.float32)
    yt = test.labels()

    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(Xc[i:i + 1] for i in range(len(Xc)))

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x}

    quant_pre_process(str(fp32), str(pre))
    # calibration method chosen on VTID2 VAL (agreement with fp32); test only reports the chosen one
    lfv = ort_logits(fp32, Xv)
    cands = {}
    for meth in ex["calib_methods"]:
        q = run / f"vtype_int8_{meth}.onnx"
        quantize_static(str(pre), str(q), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=getattr(CalibrationMethod, meth))
        lqv = ort_logits(q, Xv)
        cands[meth] = dict(val_agree=float((lqv.argmax(1) == lfv.argmax(1)).mean()),
                           val_acc=float((lqv.argmax(1) == val.labels()).mean()))
        print(meth, cands[meth], flush=True)
    best = max(cands, key=lambda m: cands[m]["val_agree"])
    (run / f"vtype_int8_{best}.onnx").replace(int8)
    for m in cands:
        (run / f"vtype_int8_{m}.onnx").unlink(missing_ok=True)
    pre.unlink()
    with torch.no_grad():
        lt = torch.cat(
            [model(torch.from_numpy(Xt[i : i + 64])) for i in range(0, len(Xt), 64)]
        ).numpy()
    lf, lq = ort_logits(fp32, Xt), ort_logits(int8, Xt)
    pt, pf, pq = lt.argmax(1), lf.argmax(1), lq.argmax(1)
    res = dict(
        calib_candidates_val=cands,
        calib_method=best,
        val_fp32_acc=float((lfv.argmax(1) == val.labels()).mean()),
        run=run_dir.name,
        backbone=rj["backbone"],
        n_test=int(len(yt)),
        opset=OPSET,
        calib_n=ex["calib_n"],
        size_mb=dict(fp32=size_mb(fp32), int8=size_mb(int8)),
        torch_vs_fp32=dict(
            top1_agree=float((pt == pf).mean()),
            max_abs_logit_diff=float(np.abs(lt - lf).max()),
        ),
        fp32=dict(
            acc=float((pf == yt).mean()), macro_f1=macro_f1(yt, pf, len(classes))[0]
        ),
        int8=dict(
            acc=float((pq == yt).mean()), macro_f1=macro_f1(yt, pq, len(classes))[0]
        ),
        int8_vs_fp32_top1_agree=float((pq == pf).mean()),
        latency_ms_1thread=dict(
            fp32=latency_ms(fp32, size, ex["warmup"], ex["runs"]),
            int8=latency_ms(int8, size, ex["warmup"], ex["runs"]),
        ),
    )
    res["checks"] = dict(
        agree_ge_098=res["int8_vs_fp32_top1_agree"] >= 0.98,
        acc_drop_le_1pt=res["fp32"]["acc"] - res["int8"]["acc"] <= 0.01,
        G4_int8_le_5ms=res["latency_ms_1thread"]["int8"]["median"] <= ex["g4_ms"],
    )
    heights = json.loads((PROJECT_DIR / v8["heights_path"]).read_text())["heights_m"]
    meta = dict(
        classes=classes,
        input=dict(
            name="image",
            shape=[1, 3, size, size],
            layout="NCHW",
            color="RGB",
            scale="x/255",
            mean=MEAN,
            std=STD,
            resize="crop with pad -> square resize, no letterbox",
        ),
        crop_pad=v8["crop_pad"],
        temperature=rj["temperature"],
        output="logits (divide by temperature, softmax)",
        heights_m=heights,
        reject_classes=v8["reject_classes"],
        min_box_px=v8["min_box_px"],
        apply_to=v8["apply_to_kitti_types"],
        source_run=run_dir.name,
        backbone=rj["backbone"],
    )
    (run / "vtype_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_json(run / "export.json", res, cfg)
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "size_mb",
                    "torch_vs_fp32",
                    "fp32",
                    "int8",
                    "int8_vs_fp32_top1_agree",
                    "latency_ms_1thread",
                    "checks",
                )
            },
            indent=1,
        )
    )
    print("wrote", run)


if __name__ == "__main__":
    main()
