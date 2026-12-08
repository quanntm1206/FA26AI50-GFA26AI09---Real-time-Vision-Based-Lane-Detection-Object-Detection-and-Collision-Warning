"""E1d: compare re-run policies with the old E1b and measure THW with near priors (protocols/protocol_e1d_policies.json).

python scripts/22_e1d_policies_thw.py --new-e1b outputs/<..._e1b>
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402

PROTOCOL = HERE / "protocols" / "protocol_e1d_policies.json"
OLD_E1B = "outputs/20261028T144708Z_e1b"
ROWS = "outputs/20261030T104806Z_e1near"
E2_SUMMARY = "outputs/20261029T111145Z_e2_summary.json"
EXCLUDE = {"0018", "0019"}
N_BOOT, SEED = 2000, 17
THW_MONITOR_KEY, THW_RED_KEY = "thw_monitor_s", "thw_red_s"


def ratio(a, b):
    return a / b if b else None


def fcw_sum(per_seq, seqs, key):
    tp, fp, fn, fr = (
        sum(per_seq[s][key][k] for s in seqs) for k in ("tp", "fp", "fn", "frames")
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "false_alerts_per_min": fp / (fr / 600.0),
    }


def boot_seq(seqs, fn):
    rng = np.random.default_rng(SEED)
    vals = [fn(list(rng.choice(seqs, len(seqs), replace=True))) for _ in range(N_BOOT)]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cutin_sum(ev, al):
    det = int(ev["detected"].sum())
    true = int(al["true"].sum())
    return {
        "gt_events": int(len(ev)),
        "detected": det,
        "recall": ratio(det, len(ev)),
        "alerts": int(len(al)),
        "true_alerts": true,
        "precision": ratio(true, len(al)),
        "lead_time_median_s": float(ev["lead_s"].dropna().median()),
    }


def policies(old_dir, new_dir, seqs16):
    old = json.loads((old_dir / "e1b_metrics.json").read_text())
    new = json.loads((new_dir / "e1b_metrics.json").read_text())
    po, pn = old["per_sequence_fcw"], new["per_sequence_fcw"]
    out = {
        "check_in_path_vs_e1_mismatch_rows": new["check_in_path_vs_e1_mismatch_rows"]
    }
    for name, sq in (("seq16", seqs16), ("seq18", sorted(pn))):
        block = {}
        for label, per in (("old", po), ("new", pn)):
            block[label] = {k: fcw_sum(per, sq, k) for k in ("P0", "P1")}
            d = lambda s, per=per: (
                (  # noqa: E731
                    fcw_sum(per, s, "P1")["precision"] or 0
                )
                - (fcw_sum(per, s, "P0")["precision"] or 0)
            )
            block[label]["P1_minus_P0_precision_ci95"] = boot_seq(sq, d)
            block[label]["decision"] = (
                "P1 better than P0"
                if block[label]["P1_minus_P0_precision_ci95"][0] > 0
                and block[label]["P1"]["recall"] >= 0.9 * block[label]["P0"]["recall"]
                else "not shown"
            )
        for label, d_ in (("old", old_dir), ("new", new_dir)):
            ev = pd.read_csv(d_ / "cutin_events.csv", dtype={"seq": str})
            al = pd.read_csv(d_ / "cutin_alerts.csv", dtype={"seq": str})
            block[label]["cutin"] = cutin_sum(
                ev[ev["seq"].isin(sq)], al[al["seq"].isin(sq)]
            )
        out[name] = block
    b = out["seq16"]
    out["no_regression"] = {
        "P1_precision": b["new"]["P1"]["precision"]
        >= b["old"]["P1"]["precision"] - 0.02,
        "P1_recall": b["new"]["P1"]["recall"] >= b["old"]["P1"]["recall"] - 0.02,
        "cutin_recall": b["new"]["cutin"]["recall"]
        >= b["old"]["cutin"]["recall"] - 0.02,
        "cutin_alerts": b["new"]["cutin"]["alerts"]
        <= b["old"]["cutin"]["alerts"] * 1.05,
    }
    return out


def lead_rows(df):
    return df.loc[df.groupby(["seq", "frame"])["z_hat"].idxmin()]


def thw_kitti(cfg, rows_dir, seqs16):
    """Lead per frame among matched in-corridor rows; v cancels, so relative THW error = relative Z error."""
    from dtt import tracking_io as tio

    half = float(cfg["corridor"]["half_width_m"])
    near = pd.read_csv(rows_dir / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(rows_dir / "frames_old_H_eff_center.csv", dtype={"seq": str})
    assert near[["seq", "frame", "track_id"]].equals(old[["seq", "frame", "track_id"]])
    keep = near["seq"].isin(seqs16) & (old["lateral_hat"].abs() <= half)
    n, o = lead_rows(near[keep]), lead_rows(old[keep])
    assert n[["seq", "frame"]].values.tolist() == o[["seq", "frame"]].values.tolist()
    t = pd.DataFrame(
        {
            "seq": n["seq"].values,
            "err_new": (n["z_hat"] / n["z_near"] - 1).values,
            "err_old": (o["z_hat"] / o["z_near"] - 1).values,
            "same_lead": n["track_id"].values == o["track_id"].values,
        }
    )
    groups = {s: g for s, g in t.groupby("seq")}
    keys = sorted(groups)

    def stat(sq):
        d = pd.concat([groups[s] for s in sq])
        return d["err_new"].abs().mean() - d["err_old"].abs().mean()

    ci = boot_seq(keys, stat)
    return {
        "lead_frames": int(len(t)),
        "share_same_lead": float(t["same_lead"].mean()),
        "old": {
            "absrel": float(t["err_old"].abs().mean()),
            "bias": float(t["err_old"].mean()),
        },
        "new": {
            "absrel": float(t["err_new"].abs().mean()),
            "bias": float(t["err_new"].mean()),
        },
        "absrel_new_minus_old": float(stat(keys)),
        "absrel_new_minus_old_ci95": ci,
        "accepted": ci[1] < 0,
    }


def thw_a73(cfg, summary_path):
    """Replay THW of the E2 M1 phone runs: same boxes, tracks, in_path and speed; only z_m is rescaled by class."""
    from adas.ego_speed import thw_s
    from adas.range_ttc import load_priors

    near, old = load_priors(cfg), load_priors(cfg, "lateral_priors_json")
    vmin = float(cfg["ego"].get("thw_min_speed_mps", 1.0))
    mon, red = float(cfg["ego"][THW_MONITOR_KEY]), float(cfg["ego"][THW_RED_KEY])
    outs = Path(cfg["paths"]["outputs"])
    res, old_all, new_all = {}, [], []
    summary = json.loads(Path(summary_path).read_text())
    for fold in [m["folder"] for m in summary["m1"]]:
        olds, news, mism = [], [], 0
        for line in (
            (outs / fold / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            r = json.loads(line)
            cands = [o for o in r["objects"] if o.get("in_path")]
            v = r.get("ego_speed_mps")
            if not cands or v is None:
                continue
            a = min(cands, key=lambda o: o["z_m"])
            b = min(cands, key=lambda o: o["z_m"] * near[o["cls"]] / old[o["cls"]])
            ta = thw_s(a["z_m"], v, vmin)
            tb = thw_s(b["z_m"] * near[b["cls"]] / old[b["cls"]], v, vmin)
            if ta is None or tb is None:
                continue
            mism += r.get("thw_s") is None or abs(ta - r["thw_s"]) > 1e-6
            olds.append(ta)
            news.append(tb)
        res[fold] = {"frames": len(olds), "stored_thw_mismatches": int(mism)}
        old_all += olds
        new_all += news

    def block(x):
        x = np.array(x)
        return {
            "median_s": float(np.median(x)),
            f"below_{mon}s": int((x < mon).sum()),
            f"below_{red}s": int((x < red).sum()),
        }

    res["all"] = {"frames": len(old_all), "old": block(old_all), "new": block(new_all)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new-e1b", required=True)
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    assert PROTOCOL.exists()
    new_dir = Path(args.new_e1b)
    new = json.loads((new_dir / "e1b_metrics.json").read_text())
    seqs16 = sorted(set(new["per_sequence_fcw"]) - EXCLUDE)
    res = {
        "policies": policies(HERE / OLD_E1B, new_dir, seqs16),
        "thw_kitti": thw_kitti(cfg, HERE / ROWS, seqs16),
        "thw_a73_replay": thw_a73(cfg, HERE / E2_SUMMARY),
    }
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1d"
    out.mkdir(parents=True)
    res["_meta"] = {
        "argv": sys.argv,
        "utc": utc,
        "config_sha256": config_sha256(),
        "new_e1b": str(new_dir),
    }
    (out / "e1d.json").write_text(
        json.dumps(res, indent=2, default=bool), encoding="utf-8"
    )
    print(json.dumps(res, indent=1, default=bool))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
