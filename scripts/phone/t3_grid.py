"""amendment 33 (T3): grid of box smoothing S x warning rule R on the selection set, app warning logic mirrored (warn_rules_replay.py).

Inputs are phone run folders (tracks.csv + headless.json + run.json) of the default config:
  --kitti-dev <dir>          KITTI dev runs (scored with kitti_replay_score.py, DTT_ROOT / --dtt);
  --kitti-dev-m4 <dir>       the same runs re-tracked with ByteTrack Kalman boxes (retrack_bytetrack.py --kalman-box, WSL venv);
  --carla <dir> / --carla-m4 <dir>  optional CARLA runs + their M4 re-track (scored with carla_replay_score.py).
S: M0 raw, M4 (Kalman boxes, EKF sigma_e = their measured jitter), M3_<mc>_<beta> (1-Euro, smooth_replay.py) for the registered grid.
R: none, vru15 / vru20 / vru25 (--vru-range), u1z0.25 / u1z0.5 (U1 variant). One JSON row per (set, S, R) with jitter, TTC MAE, delay p90,
recall, precision, false /min, missed (KITTI) or timely / missed / false (CARLA). Selection is applied by t3_select (in this file).

  python scripts/phone/t3_grid.py --kitti-dev <dir> --kitti-dev-m4 <dir> --dtt D:/FA26AI71_pipe/Distance_TTC_v2 --work E:/week_runs/t3 \
      --out E:/week_runs/t3/grid.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
M3_GRID = [(mc, b) for mc in (1.0, 2.0, 4.0) for b in (0.007, 0.05)]
RULES = {"none": [], "vru15": ["--vru-range", "15"], "vru20": ["--vru-range", "20"], "vru25": ["--vru-range", "25"],
         "u1z0.25": ["U1", "0.25"], "u1z0.5": ["U1", "0.5"]}


def run(*args) -> str:
    return subprocess.run([PY, *map(str, args)], check=True, capture_output=True, text=True).stdout


def jitter_of(d: Path) -> float | None:
    csvs = sorted(str(p) for p in d.rglob("tracks.csv"))
    return json.loads(run(HERE / "box_jitter.py", "--csv", *csvs).strip().splitlines()[-1])["mad"] if csvs else None


def replay(src: Path, out: Path, rule: str, sigma_e: float | None) -> Path:
    r = RULES[rule]
    args = ["--runs", src, "--out", out]
    if r and r[0] == "U1":
        args += ["--variants", "U1", "--u1-z", r[1]]
    else:
        args += ["--variants", "base", *r]
    if sigma_e is not None:
        args += ["--sigma-e", f"{sigma_e:.3f}"]
    run(HERE / "warn_rules_replay.py", *args)
    return out


def score_kitti(d: Path, dtt: str, out: Path) -> dict:
    lead = next((json.loads((p / "run.json").read_text())["settings"]["run_config"]["lead"] for p in d.iterdir() if (p / "run.json").is_file()))
    run(HERE / "kitti_replay_score.py", "--runs", d, "--dtt", dtt, "--base", f"range=v2m,ttc=ekf_h,lead={lead}", "--out", out)
    v = list(json.loads(out.read_text())["variants"].values())[0]["metrics"]
    f, w = v["fcw"], v["fcw"]["first_warning_delay"]
    return {"ttc_mae": v["ttc"]["mae_s"], "delay_p90": w["p90_s"], "recall": f["recall"], "precision": f["precision"],
            "false_per_min": f["false_warnings_per_min"], "missed": w["missed"], "events": w["n_events"],
            "minutes": f.get("minutes")}


def score_carla(d: Path, manifest: str, captures: str, out: Path) -> dict:
    run(HERE / "carla_replay_score.py", "--runs", d, "--manifest", manifest, "--captures", captures, "--out", out)
    caps = list(json.loads(out.read_text()).values())[0]["by_capture"]
    return {k: {kk: caps[k][kk] for kk in ("false_per_min", "false_onsets", "minutes", "recall", "precision", "timely", "missed",
                                              "fcw_episodes")} for k in caps}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--kitti-dev", type=Path, required=True)
    ap.add_argument("--kitti-dev-m4", type=Path, required=True)
    ap.add_argument("--carla", type=Path)
    ap.add_argument("--carla-m4", type=Path)
    ap.add_argument("--carla-manifest", default="E:/adastest_data/carla_replay/kitti_replay_manifest.json")
    ap.add_argument("--carla-captures", default="E:/FA26AI71_Quan/carla_captures")
    ap.add_argument("--dtt", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sets = [("kitti_dev", a.kitti_dev, a.kitti_dev_m4)]
    if a.carla and a.carla_m4:
        sets.append(("carla", a.carla, a.carla_m4))
    rows = []
    for name, raw, m4 in sets:
        smooth = {"M0": (raw, None), "M4": (m4, jitter_of(m4))}
        for mc, b in M3_GRID:
            d = a.work / name / f"in_M3_{mc:g}_{b:g}"
            if not d.exists():
                run(HERE / "smooth_replay.py", "--runs", raw, "--out", d, "--min-cutoff", mc, "--beta", b)
            smooth[f"M3_{mc:g}_{b:g}"] = (d, None)
        for s, (src, se) in smooth.items():
            jit = jitter_of(src)
            for rule in RULES:
                o = a.work / name / f"{s}__{rule}"
                replay(src, o, rule, se)
                res = score_kitti(o, a.dtt, o.with_suffix(".json")) if name == "kitti_dev" else \
                    score_carla(o, a.carla_manifest, a.carla_captures, o.with_suffix(".json"))
                row = {"set": name, "S": s, "R": rule, "jitter": jit, "sigma_e": se, **({"m": res} if name == "carla" else res)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
