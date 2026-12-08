"""v13 (user request 2026-11-21: 'model' mode = best model on Argoverse 2 = L1): export the v11 FUc+R head as evaluated in v12/v13 —
the 3-seed ensemble (protocols/protocol_v11_step2.json 'main' checkpoints: r_hat = mean, sigma = sqrt(mean sigma_k^2 + var r_hat_k)) —
to ONE ONNX (fp32 + int8 with the backbones quantised, geometry/MLP fp32 as the v11 recipe), plus the FUc base fit as JSON for the
online module (dtt.v13.online, depth model 'l1').

  /d/adas_work/.venv/Scripts/python.exe scripts/139_v13_export_l1_ensemble.py [--n-calib 300] [--n-check 600]

Calibration / check rows: KITTI Object TRAIN (head population, GT boxes; the head was trained on them, so the check measures the
export / quantisation delta, not accuracy). Output: outputs/<utc>_l1ens_export/{l1_ens_fp32.onnx, l1_ens_int8.onnx, fuc_fit_near.json, meta.json}."""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, write_json  # noqa: E402
from dtt.v11 import head as HD  # noqa: E402


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, PROJECT_DIR / "scripts" / rel)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def quantize_backbones(fp32, int8, cal_img, cal_geom, reader, method="MinMax"):
    """v11 recipe (static QDQ, per-channel S8 weights, U8 MinMax activations) on every node of the 3 BACKBONES (names contain
    '/backbone' under the ensemble prefix /m.<i>/); geometry embedding + MLP + ensemble maths stay fp32."""
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    keep = [n.name for n in onnx.load(str(fp32)).graph.node if "/backbone" not in n.name]
    quantize_static(model_input=str(fp32), model_output=str(int8), calibration_data_reader=reader(cal_img, cal_geom), nodes_to_exclude=keep,
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=getattr(CalibrationMethod, method))
    return len(keep)


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.m = nn.ModuleList(models)

    def forward(self, img, geom):
        outs = [m(img, geom) for m in self.m]
        r = torch.stack([o[:, 0] for o in outs])
        s = torch.exp(
            torch.stack([o[:, 1].clamp(HD.LOGSIG_MIN, HD.LOGSIG_MAX) for o in outs])
        )
        sig = torch.sqrt((s**2).mean(0) + r.var(0, unbiased=False))
        return torch.stack([r.mean(0), torch.log(sig)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--n-check", type=int, default=600)
    a = ap.parse_args()
    S95 = _load("s95", "95_v11_ttc_depth.py")
    T93, E94 = S95.T93, S95.E94
    cfg = load_config()
    S = T93.setup(need_fit=False)
    fuc = S95.load_fuc_fit(S)
    p2 = json.loads(S95.STEP2.read_text(encoding="utf-8"))
    S95.verify_weights(p2)
    mods = E94.load_models(p2, "cpu")["main"]
    assert all(c["crop"] == HD.CROP_STORE for _, c in mods), (
        "crop size differs from the stored 128 crops"
    )
    ens = Ensemble([m.float().eval() for m, _ in mods]).eval()
    pop = T93.head_pop(S["df"][S["df"].split == "train"].reset_index(drop=True))
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(pop), a.n_calib + a.n_check, replace=False)
    rows = pop.iloc[idx].reset_index(drop=True)
    box = rows[["x1", "y1", "x2", "y2"]].assign(cls=rows.type.to_numpy())
    E = T93.build_eval_arrays(S, rows, box, dict(near=fuc), cfg)
    img = T93.prep_np(E["crops"], HD.CROP_STORE)
    geom = E["geom"].astype(np.float32)
    run = out_dir(cfg, "l1ens_export")
    fp32, int8 = run / "l1_ens_fp32.onnx", run / "l1_ens_int8.onnx"
    T93.export_onnx(ens, HD.CROP_STORE, fp32)
    cal, chk = slice(0, a.n_calib), slice(a.n_calib, None)
    with torch.no_grad():
        ref_all = ens(torch.from_numpy(img[chk]), torch.from_numpy(geom[chk])).numpy()
    cands = {}
    for meth in ("MinMax", "Percentile", "Entropy"):  # choose the calibration with the smallest |r_int8 - r_torch| on the check rows
        q = run / f"l1_ens_int8_{meth}.onnx"
        quantize_backbones(fp32, q, img[cal], geom[cal], T93.CalReader, meth)
        o = T93.ort_predict(T93.ort_session(q), img[chk], geom[chk])
        cands[meth] = float(np.abs(o[:, 0] - ref_all[:, 0]).mean())
        print(meth, cands[meth], flush=True)
    best_m = min(cands, key=cands.get)
    (run / f"l1_ens_int8_{best_m}.onnx").replace(int8)
    for m_ in cands:
        (run / f"l1_ens_int8_{m_}.onnx").unlink(missing_ok=True)
    with torch.no_grad():
        ref = ens(torch.from_numpy(img[chk]), torch.from_numpy(geom[chk])).numpy()
    o32 = T93.ort_predict(T93.ort_session(fp32), img[chk], geom[chk])
    o8 = T93.ort_predict(T93.ort_session(int8), img[chk], geom[chk])
    z = E["z"][chk]
    gt = rows.z_near.to_numpy(float)[chk] if "z_near" in rows else None

    def absrel(r):
        return (
            None
            if gt is None
            else float(np.mean(np.abs(HD.apply_residual(z, r) - gt) / gt))
        )

    s = T93.ort_session(int8)
    x, g = img[:1], geom[:1]
    for _ in range(20):
        s.run(None, {"img": x, "geom": g})
    t = []
    for _ in range(200):
        t0 = time.perf_counter()
        s.run(None, {"img": x, "geom": g})
        t.append((time.perf_counter() - t0) * 1e3)
    (run / "fuc_fit_near.json").write_text(json.dumps(fuc, indent=1), encoding="utf-8")
    meta = dict(
        calib_candidates_mean_abs_r=cands,
        calib_chosen=best_m,
        checkpoints={
            k: v for k, v in p2["checkpoints"].items() if k.startswith("main_")
        },
        n_calib=a.n_calib,
        n_check=a.n_check,
        max_abs_r_fp32_vs_torch=float(np.abs(o32[:, 0] - ref[:, 0]).max()),
        mean_abs_r_int8_vs_torch=float(np.abs(o8[:, 0] - ref[:, 0]).mean()),
        absrel_check_train_rows=dict(
            torch=absrel(ref[:, 0]), fp32=absrel(o32[:, 0]), int8=absrel(o8[:, 0])
        ),
        latency_ms_1thread_per_object=dict(
            median=float(np.median(t)),
            mean=float(np.mean(t)),
            p95=float(np.percentile(t, 95)),
        ),
        size_mb=dict(
            fp32=fp32.stat().st_size / 2**20, int8=int8.stat().st_size / 2**20
        ),
        note="check rows = KITTI Object TRAIN (in-sample for the head): export / quantisation delta only",
    )
    write_json(run / "meta.json", meta, cfg)
    print(json.dumps(meta, indent=1, default=str))
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
