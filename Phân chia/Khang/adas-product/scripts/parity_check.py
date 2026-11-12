"""Parity: the product inference engine vs the original ADAS_Pipeline_v1 `scripts/01_run.py` on KITTI Tracking frames.

  python scripts/parity_check.py --seq 0000 --frames 60 [--run-ref]

Environment (no absolute paths in the repo):
  MODELS_DIR, LANE_ARTIFACTS, DATA_DIR   as for the service (DATA_DIR/KITTI/Tracking/training/{image_02,calib})
  ADAS_REF_REPO     a checkout of ADAS_Pipeline_v1 @ c0e7743 (a clean `git archive` is best: a dirty working tree changes the reference)
  ADAS_REF_PYTHON   python of the reference environment (its own venv)
  ADAS_REF_ENV      extra env for the reference run as KEY=VALUE;KEY=VALUE (ADAS_MATERIAL, QUAN_REPO, DTT_REPO, CLRNET_ONNX,
                    KITTI_TRACKING, ADAS_OUT ...)
With --run-ref the reference is executed (frames.jsonl written to its ADAS_OUT); otherwise pass --ref-dir <run dir>.
The reference runs with --fusion (the product enables range.fusion_gp). Output: results/parity_<utc>.json.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "inference"))


def run_reference(seq: str, frames: int) -> Path:
    repo, py = os.environ.get("ADAS_REF_REPO"), os.environ.get("ADAS_REF_PYTHON")
    if not repo or not py:
        sys.exit("--run-ref needs ADAS_REF_REPO and ADAS_REF_PYTHON")
    env = dict(os.environ)
    for kv in filter(None, os.environ.get("ADAS_REF_ENV", "").split(";")):
        k, _, v = kv.partition("=")
        env[k] = v
    out_root = Path(env.get("ADAS_OUT", Path(repo) / "outputs"))
    before = set(out_root.glob("*")) if out_root.exists() else set()
    name = f"parity_{seq}"
    cmd = [py, "scripts/01_run.py", "--kitti-seq", seq, "--max-frames", str(frames), "--fusion", "--no-video",
           "--name", name]
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    new = sorted(set(out_root.glob(f"*_run_{name}")) - before)
    if not new:
        sys.exit(f"reference output not found in {out_root}")
    return new[-1]


def run_engine(seq: str, frames: int) -> tuple[list[dict], dict]:
    from engine import Engine

    eng = Engine()
    try:
        from adas.sources import kitti_source

        src = kitti_source(eng.cfg, seq, frames)
        sess = eng.new_session(camera=src["profile"])  # same intrinsics as the reference run (P2 of this sequence)
        rows = [sess.process(bgr, t_ns) for bgr, t_ns in src["frames"]]
        sess.close()
        return rows, eng.info()
    finally:
        eng.close()


def compare(prod: list[dict], ref: list[dict]) -> dict:
    n = min(len(prod), len(ref))
    same_count = same_level = same_lane = 0
    max_dz = max_dttc = 0.0
    n_pairs = n_ttc_pairs = ttc_null_mismatch = 0
    worst = {"dz": None, "dttc": None}
    for i in range(n):
        p, r = prod[i], ref[i]
        po, ro = p["objects"], r["objects"]
        same_count += len(po) == len(ro)
        same_level += p["fcw_level"] == r["fcw_level"]
        same_lane += (p["lane"] or {}).get("lanes") == (r["lane"] or {}).get("lanes")
        for a, b in zip(po, ro, strict=False):  # same detector + same order; ids may differ, boxes are checked below
            if a["cls"] != b["cls"] or max(abs(x - y) for x, y in zip(a["box"], b["box"], strict=True)) > 1e-3:
                continue
            n_pairs += 1
            dz = abs(a["z_m"] - b["z_m"])
            if dz > max_dz:
                max_dz, worst["dz"] = dz, {"frame": i, "cls": a["cls"], "prod": a["z_m"], "ref": b["z_m"]}
            ta, tb = a["ttc_s"], b["ttc_s"]
            if (ta is None) != (tb is None):
                ttc_null_mismatch += 1
            elif ta is not None:
                n_ttc_pairs += 1
                d = abs(ta - tb)
                if d > max_dttc:
                    max_dttc, worst["dttc"] = d, {"frame": i, "cls": a["cls"], "prod": ta, "ref": tb}
    return {
        "frames_compared": n, "frames_prod": len(prod), "frames_ref": len(ref),
        "frames_same_object_count": same_count, "frames_same_fcw_level": same_level, "frames_same_lanes": same_lane,
        "objects_paired": n_pairs, "ttc_pairs_both_non_null": n_ttc_pairs, "ttc_null_mismatch": ttc_null_mismatch,
        "max_abs_dz_m": max_dz, "max_abs_dttc_s": max_dttc, "worst": worst,
        "all_equal_count_and_level": same_count == n and same_level == n and len(prod) == len(ref),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", default="0000")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--ref-dir", help="existing reference run dir (with frames.jsonl)")
    ap.add_argument("--run-ref", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    if not (a.ref_dir or a.run_ref):
        ap.error("give --ref-dir or --run-ref")
    ref_dir = Path(a.ref_dir) if a.ref_dir else run_reference(a.seq, a.frames)
    ref = [json.loads(line) for line in (ref_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    prod, info = run_engine(a.seq, a.frames)
    cmp = compare(prod, ref)
    run_meta = json.loads((ref_dir / "run.json").read_text(encoding="utf-8")) if (ref_dir / "run.json").exists() else {}
    vend = json.loads((ROOT / "vendor" / "VENDOR.json").read_text(encoding="utf-8"))["files"]
    utc = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    result = {
        "utc": utc, "seq": a.seq, "frames_requested": a.frames, "result": cmp,
        "product": {"engine_info": info, "vendor_commits": sorted({v["commit"] for v in vend}),
                    "config_sha256": hashlib.sha256((ROOT / "configs" / "pipeline.yaml").read_bytes()).hexdigest()},
        "reference": {"run_dir_name": ref_dir.name, "argv": run_meta.get("_meta", {}).get("argv"),
                      "fusion_fuc": run_meta.get("_meta", {}).get("fusion_fuc"),
                      "detector_backend": run_meta.get("detector_backend"),
                      "lane_providers": run_meta.get("_meta", {}).get("lane_providers"),
                      "config_sha256": run_meta.get("_meta", {}).get("config_sha256"),
                      "gpu": run_meta.get("_meta", {}).get("gpu")},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"parity_{utc}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(cmp, indent=1))
    print(f"wrote {path}")
    return 0 if cmp["all_equal_count_and_level"] else 1


if __name__ == "__main__":
    sys.exit(main())
