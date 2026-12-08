"""E1f: pipeline TTC filter ls5 vs ekf_h (Distance_TTC_v2 protocol_v8_ttc_kf.json) on the D1 tracks of E1.

  python scripts/25_e1f_ttc_filter.py [--rows outputs/<..._e1near>] [--reuse outputs/<..._e1>]

adas.range_ttc.RangeTTC runs online over every tracked detection of a sequence (frame order), exactly as in the
pipeline, once per ttc.filter; the matched rows of the E1-near run are then scored against the nearest-face GT TTC
(same metrics as 20_e1_near_reference.py) plus TTC jitter (SD of the frame-to-frame change of 1/TTC) and warning
flicker (level changes per track). Sanity: ls5 must reproduce lvl_sc of the E1-near rows. 0018/0019 excluded."""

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

DEFAULT_ROWS, DEFAULT_E1 = (
    "outputs/20261030T104806Z_e1near",
    "outputs/20261028T130305Z_e1",
)
EXCLUDE = {"0018", "0019"}
FILTERS = ["ls5", "ekf_h"]


def e1near():
    spec = importlib.util.spec_from_file_location(
        "e1near", HERE / "scripts" / "20_e1_near_reference.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fy_of(tdir, seq):
    for line in (tdir / "calib" / f"{seq}.txt").read_text().splitlines():
        if line.startswith("P2:"):
            return [float(x) for x in line.split()[1:]][5]
    raise ValueError(seq)


def run_sequence(cfg, filt, seq, cache, fy):
    from adas.range_ttc import RangeTTC

    c = json.loads(json.dumps(cfg))
    c["ttc"]["filter"] = filt
    rt = RangeTTC(c, fy)
    d = pd.read_csv(next(cache.glob(f"yolo_tracks_{seq}_*.csv")))
    out = []
    for f, g in d.sort_values("frame").groupby("frame"):
        objs = [
            dict(track_id=int(r.yolo_id), cls=r.det_cls, box=[r.x1, r.y1, r.x2, r.y2])
            for r in g.itertuples()
        ]
        for o in rt.update(int(f), objs):
            out.append((int(f), o["track_id"], o["ttc_s"], o["level"]))
    return pd.DataFrame(out, columns=["frame", "yolo_id", "ttc_f", "lvl_f"])


def jitter_flicker(df):
    jit, flick = [], []
    for _, g in df.sort_values("frame").groupby(["seq", "track_id"]):
        r = 1 / g.ttc_f.to_numpy(float)
        r = np.where(np.isfinite(r), r, 0.0)  # no TTC -> rate 0 (Safe), as displayed
        ok = np.diff(g.frame.to_numpy()) == 1
        jit += list(np.diff(r)[ok])
        flick.append(int((np.diff(g.lvl_f.to_numpy()) != 0).sum()))
    return float(np.std(jit)), float(np.mean(flick))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--rows", default=str(HERE / DEFAULT_ROWS))
    ap.add_argument("--reuse", default=str(HERE / DEFAULT_E1))
    args = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    from dtt import tracking_io as tio

    m = e1near()
    dcfg = tio.load_config(Path(cfg["paths"]["dtt_repo"]) / "config.yaml")
    tdir = tio.tracking_dir(dcfg)
    rows = pd.read_csv(Path(args.rows) / "frames_near_V2M.csv", dtype={"seq": str})
    old = pd.read_csv(
        Path(args.rows) / "frames_old_H_eff_center.csv", dtype={"seq": str}
    )
    rows["lateral_hat"] = old[
        "lateral_hat"
    ]  # E1 corridor used the centre-prior lateral offset
    e1 = Path(args.reuse)
    lane_stats = json.loads((e1 / "lane_stats.json").read_text())
    seqs = [s for s in sorted(rows.seq.unique()) if s not in EXCLUDE]
    rows = rows[rows.seq.isin(seqs)]
    minutes = sum(lane_stats[s]["frames"] for s in seqs) / cfg["ttc"]["fps"] / 60.0
    tcfg = dict(dcfg["ttc"])
    res = dict(seqs=seqs, video_minutes=minutes)
    tabs = {}
    for filt in FILTERS:
        parts = []
        for s in seqs:
            r = run_sequence(cfg, filt, s, e1 / "track_cache", fy_of(tdir, s))
            parts.append(
                rows[rows.seq == s].merge(r, on=["frame", "yolo_id"], how="left")
            )
        df = pd.concat(parts, ignore_index=True)
        tabs[filt] = df
        d = df.assign(ttc_sc=df.ttc_f, lvl_sc=df.lvl_f)
        jit, flick = jitter_flicker(df)
        res[filt] = dict(
            ttc=m.ttc_metrics(d, tcfg),
            fcw_fixed_corridor=m.fcw_metrics(
                d, cfg["corridor"]["half_width_m"], minutes
            ),
            jitter_sd_rate=jit,
            level_changes_per_track=flick,
        )
        print(
            filt,
            json.dumps(
                dict(
                    ttc_near=res[filt]["ttc"]["near"],
                    fcw_near=res[filt]["fcw_fixed_corridor"]["gt_near"],
                    jitter=jit,
                    flicker=flick,
                ),
                indent=None,
            ),
            flush=True,
        )
    res["sanity_ls5_vs_e1near_lvl_sc"] = float(
        (tabs["ls5"].lvl_f == tabs["ls5"].lvl_sc).mean()
    )
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(cfg["paths"]["outputs"]) / f"{utc}_e1f"
    out.mkdir(parents=True)
    res["_meta"] = dict(
        argv=sys.argv,
        utc=utc,
        rows=str(args.rows),
        reused_e1=str(e1),
        config_sha256=config_sha256(),
        kf=cfg["ttc"]["kf"],
        protocol="Distance_TTC_v2/protocols/protocol_v8_ttc_kf.json (amendments: EKF-h)",
    )
    (out / "e1f_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        "sanity ls5 level agreement with E1-near lvl_sc:",
        res["sanity_ls5_vs_e1near_lvl_sc"],
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
