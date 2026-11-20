"""v13: run the full pipeline (D1 detector + ByteTrack + CLRNet lane + range/TTC) on KITTI Tracking sequences with a chosen
depth / TTC method family, and dump per-object rows + per-frame latency for scoring (math vs model comparison: Quân).

  python scripts/32_run_methods_kitti.py --range-method math --ttc-method math [--seqs 0000 0001 ...] [--out DIR]
  python scripts/32_run_methods_kitti.py --range-method model --ttc-method model
  python scripts/32_run_methods_kitti.py --range-method v2m --ttc-method filter        # previous pipeline (ekf_h)

Output: <out>/<range>_<ttc>/{rows_<seq>.csv, latency.csv, run.json}. Rows: frame, track_id, det_cls, conf, box, z_m, ttc_s,
ttc_rate, level, in_path, lateral_m. No scoring here (GT matching / metrics: scripts/02_eval_kitti.py score step, or Quân's scorer)."""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas.config import add_import_paths, config_sha256, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range-method", choices=["v2m", "math", "model"], required=True)
    ap.add_argument("--ttc-method", choices=["filter", "math", "model"], required=True)
    ap.add_argument(
        "--seqs", nargs="*", help="KITTI Tracking sequence ids (default: all on disk)"
    )
    ap.add_argument(
        "--max-frames", type=int, default=0, help="debug: frames per sequence"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--deploy", default=None, help="deploy.json to use instead of config v13.deploy_json")
    a = ap.parse_args()
    cfg = load_config()
    add_import_paths(cfg)
    cfg["range"]["method"], cfg["ttc"]["method"] = a.range_method, a.ttc_method
    if a.deploy:
        cfg["v13"]["deploy_json"] = a.deploy
    from adas.detect import Detector
    from adas.lane import LaneModule, load_profile
    from adas.pipeline import Pipeline
    from adas.sources import kitti_source

    seqs = a.seqs or sorted(
        p.name
        for p in (Path(cfg["paths"]["kitti_tracking"]) / "image_02").iterdir()
        if p.is_dir()
    )
    utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (
        Path(a.out or Path(cfg["paths"]["outputs"]) / f"{utc}_v13_methods")
        / f"{a.range_method}_{a.ttc_method}"
    )
    out.mkdir(parents=True, exist_ok=True)
    det = Detector(cfg)
    lat = []
    for seq in seqs:
        src = kitti_source(cfg, seq)
        prof = load_profile(src["profile"], src["width"])
        det.model.predictor = None  # fresh ByteTrack state per sequence
        pipe = Pipeline(
            cfg,
            det,
            LaneModule(cfg, prof),
            prof.fx,
            prof.fy,
            prof.cx,
            parallel=True,
            cy=prof.cy,
        )
        rows = []
        for i, (fid, (bgr, t_ns)) in enumerate(zip(src["frame_ids"], src["frames"])):
            if a.max_frames and i >= a.max_frames:
                break
            t0 = time.perf_counter()
            r = pipe.process(bgr, t_ns)
            lat.append(
                dict(
                    seq=seq,
                    frame=fid,
                    ms_total=(time.perf_counter() - t0) * 1e3,
                    **{f"ms_{k}": v for k, v in r["ms"].items()},
                )
            )
            for o in r["objects"]:
                rows.append(
                    dict(
                        frame=fid,
                        track_id=o["track_id"],
                        det_cls=o["cls"],
                        conf=o["conf"],
                        x1=o["box"][0],
                        y1=o["box"][1],
                        x2=o["box"][2],
                        y2=o["box"][3],
                        z_m=o.get("z_m"),
                        ttc_s=o.get("ttc_s"),
                        ttc_rate=o.get("ttc_rate"),
                        level=o.get("level"),
                        in_path=o.get("in_path"),
                        lateral_m=o.get("lateral_m"),
                    )
                )
        pipe.close()
        pd.DataFrame(rows).to_csv(out / f"rows_{seq}.csv", index=False)
        print(f"seq {seq}: {len(rows)} object rows", flush=True)
    L = pd.DataFrame(lat)
    L.to_csv(out / "latency.csv", index=False)
    info = dict(
        utc=utc,
        range_method=a.range_method,
        ttc_method=a.ttc_method,
        seqs=seqs,
        config_sha256=config_sha256(),
        deploy_json=cfg.get("v13", {}).get("deploy_json"),
        ms_total_median=float(L.ms_total.median()) if len(L) else None,
        ms_range_ttc_corridor_median=float(L["ms_fusion"].median()) if "ms_fusion" in L else None,
    )
    (out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
