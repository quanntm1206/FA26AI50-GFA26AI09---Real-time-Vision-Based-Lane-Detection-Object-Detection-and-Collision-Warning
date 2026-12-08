"""v11 step 4: export the FUc+R residual head to TFLite for the Android app (ADAS_Pipeline_v1/android_adas).

The head = timm MobileNetV4-Conv-S backbone (image branch) + float geometry embedding / MLP. Only the BACKBONE is converted to TFLite
(and quantized); the geometry embedding + MLP (17 -> 64, concat 1280+64 -> 128 -> 2) are exported as float32 weights and evaluated in
plain float in the app. This mirrors the ONNX G3 fix of step 2 (quantize the backbone only; the geometry path stays fp32) and lets the JVM
unit tests check the MLP numerically without a TFLite runtime.

Stages (three venvs are NOT required, only a converter venv):
  PY=/d/adas_work/.venv/Scripts/python.exe  PYT=/d/adas_work/.venv_tflite/Scripts/python.exe   (tensorflow + onnx2tf + ai-edge-litert)
  $PY  scripts/96_v11_export_tflite.py --stage export  [--run <outputs dir>]   # sha256 check, backbone ONNX, MLP weights, dev + calib arrays
  $PYT scripts/96_v11_export_tflite.py --stage convert --run <dir>              # onnx2tf: float32 / float16 / int8 (integer_quant, float I/O)
  $PY  scripts/96_v11_export_tflite.py --stage eval    --run <dir> [--assets <app assets dir>]   # numeric check, gate, assets + manifest
Only the TRAIN split is read (dev = dHash-cluster CV fold-0 rows of KITTI Object train, as the step-2 G3 check). Val / test are never opened.
Note: the locked seed checkpoints were trained on ALL train images, so fold-0 is in-sample for them; the gate measures the QUANTIZATION delta
(TFLite int8 vs ONNX fp32 of the same network on the same crops), not generalization."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

STEP2 = HERE / "protocols" / "protocol_v11_step2.json"
FUC_FIT_CACHE = HERE / "outputs" / "_cache_v11_ttcdepth" / "fuc_fit_near.pkl"
LAT_WARM, LAT_RUN = 50, 300
GATE_INT8_MINUS_FP32 = (
    0.003  # step-2 G3 / task gate: AbsRel(TFLite int8) - AbsRel(ONNX fp32) <= this
)
N_CAL = 256  # B5: static-int8 calibration crops (train), as step 2
CROP = 128
SEEDS_ALL = (17, 29, 41)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VARIANTS = {  # onnx2tf output file suffix -> manifest name
    "float32": "fp32",
    "float16": "fp16",
    "integer_quant": "int8",
    "dynamic_range_quant": "dyn8",
}


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / "scripts" / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ MLP in numpy (what Kotlin evaluates)
def gelu(x):
    from math import erf, sqrt

    return 0.5 * x * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def mlp_forward(w: dict, feat, geom):
    """feat (n,1280) backbone features, geom (n,17) raw geometry -> (n,2) [r_hat, log_sigma]. Float32 in, float64 maths, float32 out."""
    g = (geom.astype(np.float64) - w["g_mean"]) / w["g_std"]
    e = gelu(g @ w["emb_w"].T + w["emb_b"])
    h = gelu(np.concatenate([feat.astype(np.float64), e], 1) @ w["w1"].T + w["b1"])
    return (h @ w["w2"].T + w["b2"]).astype(np.float32)


MLP_ORDER = ["g_mean", "g_std", "emb_w", "emb_b", "w1", "b1", "w2", "b2"]


def write_mlp(path_bin: Path, path_json: Path, w: dict, seed: int):
    """One little-endian float32 blob, tensors in MLP_ORDER (row-major, PyTorch Linear layout [out, in]) + a json with the shapes."""
    with open(path_bin, "wb") as f:
        for k in MLP_ORDER:
            f.write(np.ascontiguousarray(w[k], "<f4").tobytes())
    path_json.write_text(
        json.dumps(
            dict(
                seed=seed,
                dtype="float32-le",
                order=MLP_ORDER,
                shapes={k: list(w[k].shape) for k in MLP_ORDER},
                activation="gelu_exact_erf",
                bin_sha256=sha256(path_bin),
            ),
            indent=1,
        )
    )


# ------------------------------------------------------------------ stage export (.venv: torch, timm, onnxruntime, dtt)
def stage_export(a):
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    from dtt.config import out_dir, load_config
    from dtt.v11 import head as HD

    T93 = _load("script_93", "93_v11_head_train.py")
    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    cfg = load_config()
    run = Path(a.run) if a.run else out_dir(cfg, "v11_tflite")
    run.mkdir(parents=True, exist_ok=True)
    # 1. locked weights: sha256 against the protocol (checkpoints + the ONNX fp32 used as the numeric reference)
    for k, v in p2["checkpoints"].items():
        if k.startswith("main_"):
            assert sha256(HERE / v["path"]) == v["sha256"], (
                f"{k} sha256 differs from the protocol"
            )
    onnx_ref = HERE / p2["onnx"]["final_s17_fp32"]["path"]
    assert sha256(onnx_ref) == p2["onnx"]["final_s17_fp32"]["sha256"], (
        "locked ONNX fp32 sha256 differs"
    )
    assert p2["config"] == dict(use_image=True, lr=0.0003, crop=CROP)
    # 2. dev (CV fold-0 of train) + calibration arrays, same rows as the G3 check
    import pickle

    import pandas as pd

    S = T93.setup(need_fit=False)
    fit = pickle.loads(FUC_FIT_CACHE.read_bytes())
    tr = S["df"][S["df"].split == "train"].reset_index(drop=True)
    pop = T93.head_pop(tr)
    clusters = pop.frame.map(S["cl"]["train"]).to_numpy()
    fold = HD.cluster_folds(clusters, 5, 17)
    dev = pop[fold == 0].reset_index(drop=True)
    cal = pop[fold != 0].sample(N_CAL, random_state=17).reset_index(drop=True)
    arrs = {}
    for name, rows in (("dev", dev), ("cal", cal)):
        box = pd.DataFrame(
            dict(x1=rows.x1, y1=rows.y1, x2=rows.x2, y2=rows.y2, cls=rows.type)
        )
        E = T93.build_eval_arrays(S, rows, box, dict(near=fit), S["cfg"])
        arrs[name] = dict(
            crops=E["crops"], geom=E["geom"], z=E["z"], gt=rows.df_exact.to_numpy(float)
        )
    assert HD.CROP_STORE == CROP
    np.savez_compressed(
        run / "dev.npz", **{f"dev_{k}": v for k, v in arrs["dev"].items()}
    )
    cal_in = ((arrs["cal"]["crops"].astype(np.float32) / 255.0 - MEAN) / STD).astype(
        np.float32
    )  # NHWC normalised
    np.save(run / "calib_nhwc.npy", cal_in)

    # 3. per seed: torch model -> backbone ONNX + MLP weights; check backbone-ONNX + numpy MLP == full torch model
    class BB(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.b = m.backbone

        def forward(self, img):
            return self.b(img)

    ref = {}
    n_chk = 64
    img_chk = (
        ((arrs["dev"]["crops"][:n_chk].astype(np.float32) / 255.0 - MEAN) / STD)
        .transpose(0, 3, 1, 2)
        .copy()
    )
    geom_chk = arrs["dev"]["geom"][:n_chk]
    meta = {}
    for seed in SEEDS_ALL:
        ck = torch.load(
            HERE / p2["checkpoints"][f"main_s{seed}"]["path"], map_location="cpu"
        )
        m = HD.make_model(
            True, ck["g_mean"].numpy(), ck["g_std"].numpy(), pretrained=False
        )
        m.load_state_dict(ck["state"])
        m.eval()
        w = {
            "g_mean": m.g_mean.numpy().astype(np.float64),
            "g_std": m.g_std.numpy().astype(np.float64),
            "emb_w": m.g_emb[0].weight.detach().numpy().astype(np.float64),
            "emb_b": m.g_emb[0].bias.detach().numpy().astype(np.float64),
            "w1": m.mlp[0].weight.detach().numpy().astype(np.float64),
            "b1": m.mlp[0].bias.detach().numpy().astype(np.float64),
            "w2": m.mlp[3].weight.detach().numpy().astype(np.float64),
            "b2": m.mlp[3].bias.detach().numpy().astype(np.float64),
        }
        assert (
            isinstance(m.mlp[1], nn.GELU)
            and m.mlp[1].approximate == "none"
            and isinstance(m.g_emb[1], nn.GELU)
        )
        onnx_bb = run / f"backbone_s{seed}.onnx"
        torch.onnx.export(
            BB(m).eval(),
            (torch.zeros(1, 3, CROP, CROP),),
            str(onnx_bb),
            input_names=["img"],
            output_names=["feat"],
            opset_version=17,
            dynamo=False,
        )
        write_mlp(
            run / f"head_mlp_s{seed}.bin", run / f"head_mlp_s{seed}.json", w, seed
        )
        np.savez(run / f"head_mlp_s{seed}.npz", **w)
        with torch.no_grad():
            full = m(torch.from_numpy(img_chk), torch.from_numpy(geom_chk)).numpy()
        sess = ort.InferenceSession(str(onnx_bb), providers=["CPUExecutionProvider"])
        feats = np.concatenate(
            [sess.run(None, {"img": img_chk[i : i + 1]})[0] for i in range(n_chk)]
        )
        got = mlp_forward(w, feats, geom_chk)
        meta[seed] = dict(
            torch_vs_onnxbb_numpymlp_max_abs=float(np.abs(full - got).max()),
            ckpt_sha256=p2["checkpoints"][f"main_s{seed}"]["sha256"],
            backbone_onnx_sha256=sha256(onnx_bb),
            mlp_bin_sha256=sha256(run / f"head_mlp_s{seed}.bin"),
        )
        print("seed", seed, meta[seed], flush=True)
        assert meta[seed]["torch_vs_onnxbb_numpymlp_max_abs"] < 1e-4
        # reference r_hat on ALL dev crops: torch fp32 CPU (all seeds) and the locked ONNX fp32 (seed 17)
        outs = []
        with torch.no_grad():
            for s in range(0, len(arrs["dev"]["geom"]), 256):
                im = (
                    (
                        (
                            arrs["dev"]["crops"][s : s + 256].astype(np.float32) / 255.0
                            - MEAN
                        )
                        / STD
                    )
                    .transpose(0, 3, 1, 2)
                    .copy()
                )
                outs.append(
                    m(
                        torch.from_numpy(im),
                        torch.from_numpy(arrs["dev"]["geom"][s : s + 256]),
                    ).numpy()
                )
        ref[f"torch_s{seed}"] = np.concatenate(outs)
    sess = T93.ort_session(onnx_ref)
    imgs = (
        ((arrs["dev"]["crops"].astype(np.float32) / 255.0 - MEAN) / STD)
        .transpose(0, 3, 1, 2)
        .copy()
    )
    ref["onnx_fp32_s17"] = T93.ort_predict(sess, imgs, arrs["dev"]["geom"])
    np.savez(run / "ref_dev.npz", **ref)
    meta["onnx_fp32_s17_sha256"] = sha256(onnx_ref)
    meta["n_dev"], meta["n_cal"] = int(len(dev)), int(len(cal))
    (run / "export.json").write_text(json.dumps(meta, indent=1))
    print("export done", run, flush=True)


# ------------------------------------------------------------------ stage convert (.venv_tflite)
def stage_convert(a):
    run = Path(a.run)
    cal = np.load(run / "calib_nhwc.npy")
    assert cal.shape[1:] == (CROP, CROP, 3)
    # onnx2tf downloads a 20x128x128x3 float32 sample from GitHub for its own output check; supply a local one (our train crops) instead
    np.save(run / "calibration_image_sample_data_20x128x128x3_float32.npy", cal[:20].astype(np.float32))
    exe = Path(sys.executable).parent / (
        "onnx2tf.exe" if os.name == "nt" else "onnx2tf"
    )
    for seed in SEEDS_ALL:
        out = run / f"tf_s{seed}"
        if out.exists():
            shutil.rmtree(out)
        cmd = [
            str(exe),
            "-i",
            f"backbone_s{seed}.onnx",
            "-o",
            f"tf_s{seed}",
            "-oiqt",
            "-cind",
            "img",
            "calib_nhwc.npy",
            "[[[[0.0,0.0,0.0]]]]",
            "[[[[1.0,1.0,1.0]]]]",
            "-n",
        ]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=run)
        (run / f"onnx2tf_s{seed}.log").write_text(r.stdout + "\n" + r.stderr)
        print(
            "seed",
            seed,
            "rc",
            r.returncode,
            f"{time.time() - t0:.0f}s",
            sorted(p.name for p in out.glob("*.tflite")),
            flush=True,
        )
        r.check_returncode()
    import tensorflow as tf
    import onnx2tf

    (run / "converter.json").write_text(
        json.dumps(
            dict(onnx2tf=onnx2tf.__version__, tensorflow=tf.__version__), indent=1
        )
    )


# ------------------------------------------------------------------ stage eval (.venv)
def run_tflite(path, crops_u8, bs_log=500):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path), num_threads=1)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    assert (
        tuple(i["shape"]) == (1, CROP, CROP, 3)
        and i["dtype"] == np.float32
        and o["dtype"] == np.float32
    ), (i, o)
    x = ((crops_u8.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32)
    out = []
    for k in range(len(x)):
        it.set_tensor(i["index"], x[k : k + 1])
        it.invoke()
        out.append(it.get_tensor(o["index"]).copy())
    return np.concatenate(out)


def render_md(res) -> str:
    L = ["# v11 step 4: FUc+R head -> TFLite (backbone-only quantization, float MLP)", ""]
    g = res["gate"]
    L += [f"Gate: {g['rule']}", f"int8 delta = {g['int8_delta']:.6f}  passed = {g['passed']}  shipped = {g['shipped_variant']}",
          f"n crops = {res['n']} (CV fold-0 of KITTI Object TRAIN; seed nets are in-sample); AbsRel FUc = {res['fuc_abs_rel']:.5f}", "",
          "| seed | variant | bytes | AbsRel | delta vs ref | max abs dr | mean abs dr |", "|---|---|---|---|---|---|---|"]
    for sd, v in res["seeds"].items():
        for n, r in v["variants"].items():
            L.append(f"| {sd} | {n} | {r['bytes']} | {r['abs_rel']:.5f} | {r['abs_rel_minus_reference']:+.6f} | {r['max_abs_dr']:.5f} | {r['mean_abs_dr']:.6f} |")
    L += ["", "Latency (desktop CPU, ms/crop, 50 warm + 300 runs)", "", "| model | threads | mean | p95 |", "|---|---|---|---|"]
    for k, v in res["latency_desktop_cpu"].items():
        if isinstance(v, dict):
            L.append(f"| {k.rsplit('_', 1)[0]} | {k.rsplit('_', 1)[1]} | {v['mean_ms']:.3f} | {v['p95_ms']:.3f} |")
    return chr(10).join(L) + chr(10)


def stage_eval(a):
    from dtt.config import load_config  # noqa: F401
    from dtt.v11 import head as HD

    T93 = _load("script_93", "93_v11_head_train.py")
    run = Path(a.run)
    d = np.load(run / "dev.npz")
    crops, geom, z, gt = d["dev_crops"], d["dev_geom"], d["dev_z"], d["dev_gt"]
    ref = np.load(run / "ref_dev.npz")
    ar = lambda r: T93.abs_rel(HD.apply_residual(z, r), gt)  # noqa: E731
    res = dict(
        n=int(len(gt)),
        fuc_abs_rel=T93.abs_rel(z, gt),
        onnx_fp32_s17=ar(ref["onnx_fp32_s17"][:, 0]),
        torch_fp32_s17=ar(ref["torch_s17"][:, 0]),
    )
    res["onnx_vs_torch_s17_max_abs_r"] = float(
        np.abs(ref["onnx_fp32_s17"][:, 0] - ref["torch_s17"][:, 0]).max()
    )
    seeds = {}
    for seed in SEEDS_ALL:
        w = dict(np.load(run / f"head_mlp_s{seed}.npz"))
        refr = ref["onnx_fp32_s17"] if seed == 17 else ref[f"torch_s{seed}"]
        sd = dict(
            reference="onnx_fp32 (locked)" if seed == 17 else "torch_fp32 (CPU)",
            reference_abs_rel=ar(refr[:, 0]),
            variants={},
        )
        for suffix, name in VARIANTS.items():
            f = run / f"tf_s{seed}" / f"backbone_s{seed}_{suffix}.tflite"
            t0 = time.time()
            feat = run_tflite(f, crops)
            out = mlp_forward(w, feat, geom)
            dr = np.abs(out[:, 0] - refr[:, 0])
            sd["variants"][name] = dict(
                file=f.name,
                bytes=f.stat().st_size,
                sha256=sha256(f),
                abs_rel=ar(out[:, 0]),
                abs_rel_minus_reference=ar(out[:, 0]) - ar(refr[:, 0]),
                max_abs_dr=float(dr.max()),
                mean_abs_dr=float(dr.mean()),
                max_abs_dlogsig=float(np.abs(out[:, 1] - refr[:, 1]).max()),
                eval_s=time.time() - t0,
            )
            print(seed, name, sd["variants"][name], flush=True)
        seeds[str(seed)] = sd
    res["seeds"] = seeds
    # decision (gate on seed 17 as in the task; the other seeds follow the same variant for a consistent ensemble)
    d17 = seeds["17"]["variants"]
    chosen = (
        "int8"
        if d17["int8"]["abs_rel_minus_reference"] <= GATE_INT8_MINUS_FP32
        else (
            "fp16"
            if d17["fp16"]["abs_rel_minus_reference"] <= GATE_INT8_MINUS_FP32
            else "fp32"
        )
    )
    res["gate"] = dict(
        rule=f"AbsRel(TFLite int8) - AbsRel(ONNX fp32 locked, same seed-17 net, same {len(gt)} crops) <= {GATE_INT8_MINUS_FP32}",
        int8_delta=d17["int8"]["abs_rel_minus_reference"],
        passed=bool(d17["int8"]["abs_rel_minus_reference"] <= GATE_INT8_MINUS_FP32),
        shipped_variant=chosen,
    )
    conv = (
        json.loads((run / "converter.json").read_text())
        if (run / "converter.json").exists()
        else {}
    )
    res["converter"] = conv
    # desktop CPU latency: every variant of seed 17, 1/2/4 threads, 50 warm-up + 300 runs, one crop per call, + ONNX int8 / fp32 reference
    from ai_edge_litert.interpreter import Interpreter

    lat = {}
    x = np.random.RandomState(0).rand(1, CROP, CROP, 3).astype(np.float32)

    def stats(fn):
        for _ in range(LAT_WARM):
            fn()
        t = []
        for _ in range(LAT_RUN):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1e3)
        return dict(mean_ms=float(np.mean(t)), p95_ms=float(np.percentile(t, 95)), n_warm=LAT_WARM, n_run=LAT_RUN)

    for suffix, name in VARIANTS.items():
        f = run / "tf_s17" / f"backbone_s17_{suffix}.tflite"
        for th in (1, 2, 4):
            it = Interpreter(model_path=str(f), num_threads=th)
            it.allocate_tensors()
            i = it.get_input_details()[0]

            def one():
                it.set_tensor(i["index"], x)
                it.invoke()

            lat[f"tflite_{name}_{th}t"] = stats(one)
            print("latency", name, th, lat[f"tflite_{name}_{th}t"], flush=True)
    import onnxruntime as ort

    p2 = json.loads(STEP2.read_text(encoding="utf-8"))
    xi = x.transpose(0, 3, 1, 2).copy()
    g0 = np.zeros((1, 17), np.float32)
    for k in ("final_s17_fp32", "final_s17_int8"):
        for th in (1, 2, 4):
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = th, 1
            se = ort.InferenceSession(str(HERE / p2["onnx"][k]["path"]), so, providers=["CPUExecutionProvider"])
            lat[f"onnx_{k}_full_head_{th}t"] = stats(lambda: se.run(None, {"img": xi, "geom": g0}))
    res["latency_desktop_cpu"] = dict(
        note="backbone only for tflite_* (the float MLP adds ~0.05 ms in numpy-free C); onnx_* = full head (backbone + MLP); one crop per call; same machine, same run",
        cpu=os.environ.get("PROCESSOR_IDENTIFIER", ""), logical_cpus=os.cpu_count(), **lat,
    )
    (run / "eval.json").write_text(json.dumps(res, indent=1))
    (run / "results.json").write_text((run / "eval.json").read_text())
    (run / "results.md").write_text(render_md(res))
    # assets + manifest
    if a.assets:
        assets = Path(a.assets)
        assets.mkdir(parents=True, exist_ok=True)
        man = dict(
            name="v11 FUc+R residual head, TFLite backbone + float MLP",
            built_by="Distance_TTC_v2/scripts/96_v11_export_tflite.py",
            protocol="protocols/protocol_v11_step2.json",
            input=dict(
                img="float32 [1,128,128,3] NHWC, RGB, (x/255 - mean)/std",
                mean=MEAN.tolist(),
                std=STD.tolist(),
                geom="17 floats, dtt.v11.head.geom_vector",
            ),
            output="backbone: float32 [1,1280] pooled features; MLP (head_mlp_s*.bin) -> [r_hat, log_sigma]",
            shipped_variant=chosen,
            gate=res["gate"],
            converter=conv,
            files={},
        )
        suffix = [k for k, v in VARIANTS.items() if v == chosen][0]
        for seed in SEEDS_ALL:
            src = run / f"tf_s{seed}" / f"backbone_s{seed}_{suffix}.tflite"
            for s, dst in (
                (src, f"head_backbone_s{seed}.tflite"),
                (run / f"head_mlp_s{seed}.bin", f"head_mlp_s{seed}.bin"),
            ):
                shutil.copyfile(s, assets / dst)
                man["files"][dst] = dict(
                    sha256=sha256(assets / dst), bytes=(assets / dst).stat().st_size
                )
        (assets / "head_manifest.json").write_text(json.dumps(man, indent=1))
        print("assets ->", assets, flush=True)
    print(json.dumps(res["gate"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["export", "convert", "eval"])
    ap.add_argument(
        "--run",
        help="working dir (outputs/<utc>_v11_tflite); created by export if omitted",
    )
    ap.add_argument(
        "--assets",
        help="app assets dir that receives the shipped .tflite/.bin + head_manifest.json",
    )
    a = ap.parse_args()
    {"export": stage_export, "convert": stage_convert, "eval": stage_eval}[a.stage](a)


if __name__ == "__main__":
    main()
