"""E1e: FUc (V2-M + self-calibrated ground plane) on the D1 tracks of E1, versus V2-M (protocols/protocol_e1e_fuc.json).

  python scripts/24_e1e_fuc.py [--rows outputs/<..._e1near>] [--reuse outputs/<..._e1>]

GroundFusion runs online over every tracked detection of a sequence (frame order), exactly as in the pipeline; the
matched rows of the E1-near run are then scored against the nearest-face GT."""

import argparse
import datetime
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402

PROTOCOL = HERE / "protocols" / "protocol_e1e_fuc.json"
DEFAULT_ROWS, DEFAULT_E1 = (
    "outputs/20261030T104806Z_e1near",
    "outputs/20261028T130305Z_e1",
)
EXCLUDE = {"0018", "0019"}
N_BOOT, SEED = 2000, 17
BINS = [0, 20, 40, 60, 1e9]


def p2(tdir, seq):
    for line in (tdir / "calib" / f"{seq}.txt").read_text().splitlines():
        if line.startswith("P2:"):
            p = [float(x) for x in line.split()[1:]]
            return p[5], p[6]  # f_y, c_y
    raise ValueError(seq)


def img_h(tdir, seq):
    png = sorted((tdir / "image_02" / seq).glob("*.png"))[0]
    with open(png, "rb") as f:
        return struct.unpack(">II", f.read(24)[16:24])[1]


def fuse_sequence(cfg, seq, cache, near_priors, cls_map, tdir):
    """FUc for every cached detection of `seq` (online, frame order). Returns {(frame, yolo_id): (z_v2m, z_fuc)}."""
    from adas.range_fusion import GroundFusion

    fy, cy = p2(tdir, seq)
    H = img_h(tdir, seq)
    gf = GroundFusion(cfg, fy, cy)
    d = pd.read_csv(next(cache.glob(f"yolo_tracks_{seq}_*.csv")))
    out = {}
    for f, g in d.sort_values("frame").groupby("frame"):
        objs = [
            dict(
                box=[r.x1, r.y1, r.x2, r.y2],
                z_m=fy * near_priors[cls_map.get(r.cls, r.cls)] / max(r.y2 - r.y1, 1.0),
                key=(int(f), int(r.yolo_id)),
            )
            for r in g.itertuples()
        ]
        gf.update(objs, H)
        out.update({o["key"]: (o["z_v2m_m"], o["z_m"]) for o in objs})
    return out


def boot(df, fn):
    rng = np.random.default_rng(SEED)
    groups = {s: g for s, g in df.groupby("seq")}
    keys = sorted(groups)
    vals = [
        fn(pd.concat([groups[k] for k in rng.choice(keys, len(keys))]))
        for _ in range(N_BOOT)
    ]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", default=str(HERE / DEFAULT_ROWS))
    ap.add_argument("--reuse", default=str(HERE / DEFAULT_E1))
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    cfg["range"]["fusion_gp"]["enabled"] = True
    assert PROTOCOL.exists()
    tdir = Path(cfg["paths"]["kitti_tracking"])
    near = pd.read_csv(Path(args.rows) / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(
        Path(args.rows) / "frames_old_H_eff_center.csv", dtype={"seq": str}
    )
    keep = ~near.seq.isin(EXCLUDE)
    near, old = near[keep].reset_index(drop=True), old[keep].reset_index(drop=True)
    pri = json.loads(Path(cfg["range"]["priors_json"]).read_text())["priors"]
    fused = {}
    for seq in sorted(near.seq.unique()):
        fz = fuse_sequence(cfg, seq, Path(args.reuse) / "track_cache", pri, {}, tdir)
        fused.update({(seq,) + k: v for k, v in fz.items()})
    zz = np.array(
        [
            fused[(s, int(f), int(y))]
            for s, f, y in zip(near.seq, near.frame, near.yolo_id)
        ]
    )
    near["z_v2m"], near["z_fuc"] = zz[:, 0], zz[:, 1]
    assert np.allclose(near.z_v2m, near.z_hat, rtol=2e-4), (
        "V2-M of the cache differs from the E1-near rows"
    )
    for k in ("v2m", "fuc"):
        near[f"ar_{k}"] = (near[f"z_{k}"] - near.z_near).abs() / near.z_near
        near[f"e_{k}"] = near[f"z_{k}"] / near.z_near - 1
    near["bin"] = pd.cut(
        near.z_near, BINS, right=False, labels=["0-20", "20-40", "40-60", ">60"]
    )
    res = dict(
        n=int(len(near)),
        sequences=sorted(near.seq.unique()),
        absrel=dict(V2M=float(near.ar_v2m.mean()), FUc=float(near.ar_fuc.mean())),
        bias=dict(V2M=float(near.e_v2m.mean()), FUc=float(near.e_fuc.mean())),
        fuc_minus_v2m=float(near.ar_fuc.mean() - near.ar_v2m.mean()),
        fuc_minus_v2m_ci95=boot(near, lambda d: d.ar_fuc.mean() - d.ar_v2m.mean()),
        by_bin={
            str(b): dict(
                n=int(len(g)), V2M=float(g.ar_v2m.mean()), FUc=float(g.ar_fuc.mean())
            )
            for b, g in near.groupby("bin", observed=True)
        },
        share_fused=float((near.z_fuc != near.z_v2m).mean()),
    )
    # THW of the lead (L1 lateral = old-prior lateral_hat, as E1d); with the same v the relative THW error = that of Z
    lead_in = old.lateral_hat.abs() <= cfg["corridor"]["half_width_m"]
    lead = near[lead_in].loc[lambda d: d.groupby(["seq", "frame"]).z_v2m.idxmin()]
    res["thw_lead"] = dict(
        frames=int(len(lead)),
        V2M=float(lead.ar_v2m.mean()),
        FUc=float(lead.ar_fuc.mean()),
        diff_ci95=boot(lead, lambda d: d.ar_fuc.mean() - d.ar_v2m.mean()),
    )
    res["fcw_level_untouched"] = (
        "TTC level is set before the fusion in RangeTTC.update; this script does not change lvl_sc"
    )
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1e_fuc"
    out.mkdir(parents=True)
    res["_meta"] = dict(
        argv=sys.argv,
        utc=utc,
        config_sha256=config_sha256(),
        protocol=str(PROTOCOL),
        rows=args.rows,
    )
    (out / "e1e_fuc.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "_meta"}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
