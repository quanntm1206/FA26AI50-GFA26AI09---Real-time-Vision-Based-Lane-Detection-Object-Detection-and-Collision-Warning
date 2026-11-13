"""E1c: lateral rule of the fixed corridor with near-face priors (protocols/protocol_e1c_corridor.json).

  python scripts/21_e1c_corridor.py [--rows outputs/<..._e1near>] [--reuse outputs/<..._e1>]

Re-scores the per-object rows of an E1-near run: the TTC level does not depend on the prior, so only X_hat changes.
"""

import argparse
import datetime
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402

PROTOCOL = HERE / "protocols" / "protocol_e1c_corridor.json"
DEFAULT_ROWS = "outputs/20261030T104806Z_e1near"
DEFAULT_E1 = "outputs/20261028T130305Z_e1"
NEAR_CSV, OLD_CSV = "frames_near_V2M.csv", "frames_old_H_eff_center.csv"
MAX_LATERAL_Z_M, MAX_LATERAL_X_M = (
    40.0,
    5.25,
)  # scoring band of the lateral MAE (protocol)
N_BOOT, SEED = 2000, 17


def load_e1near():
    spec = importlib.util.spec_from_file_location(
        "e1near", HERE / "scripts" / "20_e1_near_reference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_rows(path, seqs):
    df = pd.read_csv(path, dtype={"seq": str})
    return df[df["seq"].isin(seqs)].reset_index(drop=True)


def f1(r):
    p, c = r["precision"], r["recall"]
    return 2 * p * c / (p + c) if p and c else 0.0


def lateral_stats(df):
    d = df[(df["z_near"] <= MAX_LATERAL_Z_M) & (df["X"].abs() <= MAX_LATERAL_X_M)]
    return {
        "n": int(len(d)),
        "mae_m": float((d["lateral_hat"] - d["X"]).abs().mean()),
        "signed_abs_m": float((d["lateral_hat"].abs() - d["X"].abs()).mean()),
    }


def score(df, half_w, minutes, fcw):
    """FCW against both references + lateral error; sequence column drives the bootstrap."""
    return {
        "half_width_m": half_w,
        "fcw": fcw(df, half_w, minutes),
        "lateral": lateral_stats(df),
    }


def primary(df, half_w, minutes, fcw):
    r = fcw(df, half_w, minutes)["gt_near"]
    return np.array(
        [r["precision"] or 0.0, r["recall"] or 0.0, r["false_alerts_per_min"]]
        + [lateral_stats(df)["mae_m"]]
    )


def boot(tabs, widths, frames, fcw, fps):
    """Sequence bootstrap of P, R, false alerts/min, lateral MAE per candidate + paired differences of L2."""
    seqs = sorted(frames)
    rng = np.random.default_rng(SEED)
    groups = {n: {s: g for s, g in t.groupby("seq")} for n, t in tabs.items()}
    vals = {n: [] for n in tabs}
    for _ in range(N_BOOT):
        pick = rng.choice(seqs, len(seqs), replace=True)
        minutes = sum(frames[s] for s in pick) / fps / 60.0
        for n in tabs:
            # same frame/seq keys may repeat across draws: tag the draw so frame-level grouping stays per copy
            d = pd.concat(
                [
                    groups[n][s].assign(seq=f"{s}#{i}")
                    for i, s in enumerate(pick)
                    if s in groups[n]
                ]
            )
            vals[n].append(primary(d, widths[n], minutes, fcw))
    arr = {n: np.array(v) for n, v in vals.items()}
    names = ["precision", "recall", "false_alerts_per_min", "lateral_mae_m"]

    def ci(a):
        return {
            m: [float(np.percentile(a[:, i], 2.5)), float(np.percentile(a[:, i], 97.5))]
            for i, m in enumerate(names)
        }

    out = {n: ci(a) for n, a in arr.items()}
    out["L2_minus_L0"] = ci(arr["L2"] - arr["L0"])
    out["L2_minus_L1"] = ci(arr["L2"] - arr["L1"])
    out["L1_minus_L0_posthoc"] = ci(arr["L1"] - arr["L0"])
    return out


def loso_width(df, grid, frames, fps, fcw):
    """Leave-one-sequence-out: width from the other sequences (max F1 vs gt_near), then pool the held-out rows."""
    held = []
    chosen = {}
    for s in sorted(frames):
        rest = df[df["seq"] != s]
        minutes = sum(n for k, n in frames.items() if k != s) / fps / 60.0
        best = max(grid, key=lambda w: (f1(fcw(rest, w, minutes)["gt_near"]), w))
        chosen[s] = best
        d = df[df["seq"] == s].copy()
        d["_in"] = d["lateral_hat"].abs() <= best
        held.append(d)
    return chosen, pd.concat(held, ignore_index=True)


def fcw_with_flag(df, half_w, minutes):
    """fcw_metrics of script 20 at a per-row corridor flag: widths differ between held-out sequences."""
    d = df[df["X"].notna()].copy()
    d["pred"] = (d["lvl_sc"] >= 1) & d["_in"]
    gt = (d["lvl_gt_near"] >= 1) & (d["X"].abs() <= half_w)
    npred = int(d["pred"].sum())
    tp = int((d["pred"] & gt).sum())
    return {
        "precision": tp / npred if npred else None,
        "recall": tp / int(gt.sum()) if gt.sum() else None,
        "false_alerts_per_min": int((d["pred"] & ~gt).sum()) / minutes,
        "pred_alert_object_frames": npred,
        "tp": tp,
    }


def code_path_flags(cfg, near, fx_cx):
    """in_path through the pipeline classes (RangeTTC + EgoCorridor), to compare with the L1 flags computed above."""
    from adas.corridor import EgoCorridor
    from adas.range_ttc import RangeTTC

    to_det = {"Car": "car", "Truck": "truck", "Pedestrian": "pedestrian", "Cyclist": "rider"}
    flags = {}
    for seq, g in near.groupby("seq", sort=False):
        fx, cx = fx_cx[seq]
        rt, ec = RangeTTC(cfg, fx), EgoCorridor(cfg, fx, cx)
        for f, fr in g.groupby("frame", sort=False):
            objs = [
                {"idx": i, "track_id": r.track_id, "cls": to_det[r.cls], "box": [r.x1, r.y1, r.x2, r.y2]}
                for i, r in zip(fr.index, fr.itertuples())
            ]
            rt.update(int(f), objs)
            ec.tag(objs, None)
            flags.update({o["idx"]: o["in_path"] for o in objs})
    return pd.Series(flags).sort_index()


def decide(res, proto):
    l0, l1, l2 = (res["candidates"][k] for k in ("L0", "L1", "L2"))
    a, b, c = (x["fcw"]["gt_near"] for x in (l0, l1, l2))
    checks = {
        "false_alerts_le_L0": c["false_alerts_per_min"] <= a["false_alerts_per_min"],
        "recall_ge_L1_minus_0.02": c["recall"] >= b["recall"] - 0.02,
        "lateral_mae_le_L1": l2["lateral"]["mae_m"] <= l1["lateral"]["mae_m"],
    }
    choice = "L2" if all(checks.values()) else "L1"
    base = res["candidates"][choice]["fcw"]["gt_near"]
    w = res["candidates"]["W"]["loso"]
    w_checks = {
        "false_alerts_le_0.8x": w["false_alerts_per_min"]
        <= 0.8 * base["false_alerts_per_min"],
        "recall_ge_minus_0.02": w["recall"] >= base["recall"] - 0.02,
    }
    if all(w_checks.values()):
        choice = "W"
    return {"L2_checks": checks, "W_checks": w_checks, "choice": choice}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", default=str(HERE / DEFAULT_ROWS))
    ap.add_argument("--reuse", default=str(HERE / DEFAULT_E1))
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    from dtt import tracking_io as tio

    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    seqs = proto["data"]["sequences"]
    assert not set(seqs) & set(proto["data"]["excluded"]["sequences"])
    m = load_e1near()
    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    fps = float(dcfg["ttc"]["fps"])
    half = float(cfg["corridor"]["half_width_m"])
    fcw = m.fcw_metrics
    stats = json.loads((Path(args.reuse) / "lane_stats.json").read_text())
    frames = {s: stats[s]["frames"] for s in seqs}
    minutes = sum(frames.values()) / fps / 60.0

    near = read_rows(Path(args.rows) / NEAR_CSV, seqs)
    old = read_rows(Path(args.rows) / OLD_CSV, seqs)
    key = ["seq", "frame", "track_id"]
    assert near[key].equals(old[key]), "rows differ between priors"
    assert near["cls"].isin(proto["d_by_class_m"]["values"]).all(), near["cls"].unique()

    fx_cx = {s: m.calib_fx_cx(dcfg, tio, s) for s in seqs}
    u = 0.5 * (near["x1"] + near["x2"])
    norm = (u - near["seq"].map(lambda s: fx_cx[s][1])) / near["seq"].map(
        lambda s: fx_cx[s][0]
    )
    d = near["cls"].map(proto["d_by_class_m"]["values"])
    tabs = {
        "L0": near.assign(lateral_hat=norm * near["z_hat"]),
        "L1": near.assign(lateral_hat=norm * old["z_hat"]),
        "L2": near.assign(lateral_hat=norm * (near["z_hat"] + d)),
    }
    res = {"video_minutes": minutes, "n_rows": int(len(near)), "candidates": {}}
    for name, t in tabs.items():
        res["candidates"][name] = score(t, half, minutes, fcw)
    # the corridor flag of the old prior must come back exactly under L1
    of = fcw(old, half, minutes)["gt_near"]
    lf = res["candidates"]["L1"]["fcw"]["gt_near"]
    res["sanity_L1_equals_old_prior"] = {
        "old": [of["tp"], of["false_alert_object_frames"]],
        "L1": [lf["tp"], lf["false_alert_object_frames"]],
    }
    assert (
        res["sanity_L1_equals_old_prior"]["old"]
        == res["sanity_L1_equals_old_prior"]["L1"]
    )

    grid = proto["width_grid_m"]
    res["width_grid_L0"] = {
        str(w): fcw(tabs["L0"], w, minutes)["gt_near"] for w in grid
    }
    chosen, held = loso_width(tabs["L0"], grid, frames, fps, fcw)
    res["candidates"]["W"] = {
        "chosen_by_heldout_seq": chosen,
        "loso": fcw_with_flag(held, half, minutes),
    }
    res["bootstrap_ci95"] = boot(tabs, {n: half for n in tabs}, frames, fcw, fps)
    res["decision"] = decide(res, proto)
    mismatch = code_path_flags(cfg, near, fx_cx) != (tabs["L1"]["lateral_hat"].abs() <= half)
    res["code_path_check"] = {"rows": int(len(mismatch)), "in_path_mismatches": int(mismatch.sum())}

    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1c_corridor"
    out.mkdir(parents=True)
    res["_meta"] = {
        "argv": sys.argv,
        "utc": utc,
        "rows": str(args.rows),
        "config_sha256": config_sha256(),
        "protocol": str(PROTOCOL),
    }
    (out / "e1c_corridor.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: res[k] for k in ("sanity_L1_equals_old_prior", "decision", "code_path_check")}, indent=1
        )
    )
    for n in ("L0", "L1", "L2"):
        r = res["candidates"][n]
        print(
            n,
            {
                k: r["fcw"]["gt_near"][k]
                for k in (
                    "precision",
                    "recall",
                    "false_alerts_per_min",
                    "tp",
                    "false_alert_object_frames",
                )
            },
            r["lateral"],
        )
    print("W", res["candidates"]["W"]["loso"], sorted(set(chosen.values())))
    print(json.dumps(res["bootstrap_ci95"], indent=0))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
