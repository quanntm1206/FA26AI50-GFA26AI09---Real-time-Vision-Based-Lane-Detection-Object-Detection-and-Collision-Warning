"""amendment 68 grid driver (WSL): B12 (= S0 + S12:m=2) and every registered arm on top of it -> <out>/<arm>/<point>.

Arms (app_fps_protocol_v1 amendment_68.arms): R13 / R14 / R15 / R16 = "S12:m=2;S1x:..." suppressor grids, RE = B12 + --ettc W, RC = B12 + --camp C,
H1s / H1m = is_lead re-selected by geo_hold_replay.py with the calibrated corridor (per segment / median), then B12. H0 = geo_hold_replay with
the app defaults (cx W/2, cy 0.45 H, cam_h 1.5): mirror check of the lead selection (amendment_68.h1_precondition) and B12 on mirrored leads.
RT (amendment 64 I1 audible rules) needs no replay: it is scored from the B12 replay by tier_eval.

  python scripts/phone/a68_grid.py --out /mnt/e/week_runs/a68/replay [--workers 6] [--only B12,R13,...]
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = "/home/admin_mugen/adas_exp/.venv/bin/python"
REPO = Path(__file__).resolve().parents[2]
RUNS = Path("/mnt/e/week_runs/a58/t11/runs")
CALIB = Path("/mnt/e/week_runs/a58/calib_a73_t11.json")
COMMON = ["--variants", "base", "--ego-dir", "/mnt/e/week_runs/ego", "--calib", str(CALIB), "--road-dir", "/mnt/e/week_runs/a59/road"]
B12 = "S12:m=2"
W, H = 1920, 1080                 # A73 LaneTeach frames
APP_CAM_H = 1.5                   # DepthTtcStage.A73_CAM_H_M (app default when RunConfig cam_h is null)


def grids() -> dict[str, list[tuple[str, list[str]]]]:
    """{arm: [(point, extra warn_rules_replay args)]}; every point already contains the B12 suppressor."""
    sup = lambda s: ["--suppress", f"{B12};{s}"]   # noqa: E731
    return {
        "B12": [("m2", ["--suppress", B12])],
        "R13": [(f"k{k}w{w}r{r}", sup(f"S13:k={k},w={w},rmax={r}")) for k, w, r in itertools.product((3, 5), (0.5, 1.0), (30, 40))],
        "R14": [(f"a{a}", sup(f"S14:a={a}")) for a in (0.3, 0.6)],
        "R15": [(f"a{a}z{z}", sup(f"S15:a={a},z0={z}")) for a, z in itertools.product((1.0, 1.5, 2.0), (10, 15, 20))],
        "R16": [(f"hw{hw}", sup(f"S16:hw={hw}")) for hw in (1.0, 1.25, 1.5, 2.0)],
        "RE": [(f"w{w}", ["--suppress", B12, "--ettc", str(w)]) for w in (0.5, 1.0)],
        "RC": [(c, ["--suppress", B12, "--camp", c]) for c in ("C0", "C1")],
    }


def corridor_sets(calib: dict) -> dict[str, dict[str, tuple[float, float, float]]]:
    """{variant: {segment: (cx, cy, cam_h)}} for H0 (app defaults), H1s (per segment) and H1m (median of the segments)."""
    segs = sorted(calib)
    med = tuple(statistics.median(calib[s][k] for s in segs) for k in ("cx", "v0", "H"))
    return {"H0": {s: (W / 2.0, 0.45 * H, APP_CAM_H) for s in segs},
            "H1s": {s: (calib[s]["cx"], calib[s]["v0"], calib[s]["H"]) for s in segs},
            "H1m": {s: med for s in segs}}


def run(cmd: list[str], log: Path) -> int:
    r = subprocess.run(cmd, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    return r.returncode


def replay(name: str, runs: Path, extra: list[str], out: Path) -> tuple[str, int]:
    dst = out / name
    rc = run([PY, str(REPO / "scripts/phone/warn_rules_replay.py"), "--runs", str(runs), "--out", str(dst), *COMMON, *extra],
             out / (name.replace("/", "_") + ".log"))
    return name, rc


def relead(variant: str, sets: dict, out: Path) -> Path:
    """Lane-aware geo_hold mirror (amendment 68a: geo_hold_lanes_replay.py --a73-layout, the A73 runs had lane = on; the lane-free
    geo_hold_replay.py failed the h1_precondition, recall 0.56) per run with the variant's corridor -> <out>/leads_<variant>/<run name>."""
    dst = out / f"leads_{variant}"
    for run_dir in sorted(p for p in RUNS.iterdir() if (p / "tracks.csv").is_file()):
        seg = run_dir.name.split("_", 1)[1]
        cx, cy, ch = sets[variant][seg]
        rc = run([PY, str(REPO / "scripts/phone/geo_hold_lanes_replay.py"), "--runs", str(run_dir), "--lanes", str(RUNS), "--a73-layout",
                  "--out", str(dst / run_dir.name), "--w", str(W), "--h", str(H), "--cx", str(cx), "--cy", str(cy), "--cam-h", str(ch)],
                 out / f"leads_{variant}_{run_dir.name}.log")
        if rc:
            raise RuntimeError(f"geo_hold_replay failed for {variant} {run_dir.name}")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="", help="comma list of arms (B12,R13,R14,R15,R16,RE,RC,H0,H1s,H1m)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    jobs = [(f"{arm}/{pt}", RUNS, extra) for arm, pts in grids().items() if not only or arm in only for pt, extra in pts]
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    sets = corridor_sets(calib)
    (a.out / "corridor_sets.json").write_text(json.dumps(sets, indent=1), encoding="utf-8")
    for v in ("H0", "H1s", "H1m"):
        if not only or v in only:
            jobs.append((f"{v}/m2", relead(v, sets, a.out), ["--suppress", B12]))
    with ThreadPoolExecutor(a.workers) as ex:
        for name, rc in ex.map(lambda j: replay(*j, a.out), jobs):
            print(name, rc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
