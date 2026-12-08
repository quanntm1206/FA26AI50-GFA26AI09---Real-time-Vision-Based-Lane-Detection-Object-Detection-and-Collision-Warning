"""amendment 78: replays (B12, F78 fusion grid, S19j grid, controls), gap fill, LOSO and gates (app_fps_protocol_v1 amendment_78).

  python scripts/ext78/score78.py --out E:/week_runs/a78
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import compare_score as cs  # noqa: E402
import loso_eval as le  # noqa: E402
import tier_eval as te  # noqa: E402

SEGS = ["20261004_082052", "20261004_084053", "20261004_092055", "20261004_102057", "20261004_105903", "20261004_111903",
        "20261004_113904", "20261004_120654", "20261004_124656", "20261004_130656", "20261004_132657"]
RUNS = Path("E:/week_runs/a78/runs")   # copies of the 11 test-segment runs of E:/week_runs/tier2/T
BASE = ["--variants", "base", "--ego-dir", "E:/week_runs/ego", "--calib", "E:/week_runs/a58/calib_a73_t11.json",
        "--road-dir", "E:/week_runs/a59/road"]
LABELS = [Path("E:/week_runs/label_t11/label_F.csv"), Path("E:/week_runs/label_a59/labels.csv"),
          ROOT / "docs/reports/final_RP_data/a75_labels/labels_a75_new.reviewed_b3.csv"]
TIERS = Path("E:/week_runs/label_tier/labels.csv")
OFFICIAL = Path("F:/a75_runs/_filled/OURS")
W = 10.0

ARMS = {
    "B12": [["--suppress", "S12:m=2"]],
    "F78": [["--suppress", "S12:m=2", "--fuse-z", str(z), "--naive-dir", "E:/week_runs/a78/naive"] for z in (0, 0.5, 1.0)],
    "S19j": [["--suppress", f"S12:m=2;S19j:m=2,j={j}", "--road2-dir", "E:/week_runs/a69/road2"] for j in (30, 60, 100)],
    "C1_F78_empty": [["--suppress", "S12:m=2", "--fuse-z", "0", "--naive-dir", "E:/week_runs/a78/naive_empty"]],
    "C2_S19j_never": [["--suppress", "S12:m=2;S19j:m=1000,j=30", "--road2-dir", "E:/week_runs/a69/road2"]],
}
GRID_NAMES = {"F78": ["z0", "z0.5", "z1"], "S19j": ["j30", "j60", "j100"]}


def run(cmd: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n")
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if r.returncode:
        raise RuntimeError(f"failed ({r.returncode}): {' '.join(cmd)}; see {log}")


def replay(out: Path, arm: str, i: int, args: list[str]) -> Path:
    rep, fil = out / "replay11" / f"{arm}_{i}", out / "filled11" / f"{arm}_{i}"
    if not (fil / "DONE").exists():
        run([sys.executable, "scripts/phone/warn_rules_replay.py", "--runs", str(RUNS), "--out", str(rep), *BASE, *args], out / "replay.log")
        run([sys.executable, "scripts/ext75/fill_gaps.py", "--src", str(rep), "--dst", str(fil)], out / "replay.log")
        (fil / "DONE").write_text("ok")
    return fil


def segs_only(seg: dict) -> dict:
    return {s: v for s, v in seg.items() if s in SEGS}


def ttcs(d: Path, lab_lvl) -> list[float]:
    cls = le.classify(le.load_point(d), lab_lvl)
    return [x for s, c in cls.items() if s in SEGS for x in c["valid"].values() if math.isfinite(x)]


def fold_stats(base: dict, arm: dict, segs: list[str], key: str) -> tuple[float, int]:
    inv = sum(base[s][key] - arm[s][key] for s in segs)
    gain = sum(len(arm[s]["valid_set"]) - len(base[s]["valid_set"]) for s in segs)
    lost = sum(len(set(base[s]["valid_set"]) - set(arm[s]["valid_set"])) for s in segs)
    return inv + W * gain, lost


def loso(base: dict, grid: list[dict], key: str) -> dict[str, int]:
    out = {}
    for s in SEGS:
        train = [t for t in SEGS if t != s]
        out[s] = min(range(len(grid)), key=lambda g: (-fold_stats(base, grid[g], train, key)[0], fold_stats(base, grid[g], train, key)[1], g))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "naive_empty").mkdir(exist_ok=True)
    for r in RUNS.iterdir():
        if (r / "tracks.csv").is_file():
            (a.out / "naive_empty" / r.name).mkdir(exist_ok=True)
            (a.out / "naive_empty" / r.name / "naive.csv").write_text("video_ms,track_id,naive_rate,naive_sigma\n")
    lab_lvl = le.load_labels(LABELS)
    lab_t = te.attach_tiers(te.load_label_table(LABELS), te.load_tiers(TIERS))
    filled = {arm: [replay(a.out, arm, i, args) for i, args in enumerate(lst)] for arm, lst in ARMS.items()}
    seg = {arm: [segs_only(cs.per_segment(d, lab_lvl, lab_t)) for d in ds] for arm, ds in filled.items()}
    off = segs_only(cs.per_segment(OFFICIAL, lab_lvl, lab_t))
    b = seg["B12"][0]
    same = lambda x, y: all(x[s]["l1_invalid"] == y[s]["l1_invalid"] and x[s]["valid_set"] == y[s]["valid_set"] for s in SEGS)  # noqa: E731
    res: dict = {"controls": {"C0_B12_equals_official": same(b, off), "C1_F78_empty_equals_B12": same(seg["C1_F78_empty"][0], b),
                              "C2_S19j_never_equals_B12": same(seg["C2_S19j_never"][0], b),
                              "B12_summary": cs.summary(b), "official_summary": cs.summary(off)}}
    print("controls", json.dumps({k: v for k, v in res["controls"].items() if not k.endswith("summary")}), flush=True)
    if not res["controls"]["C0_B12_equals_official"]:
        res["note"] = "C0 failed: B12 replay differs from the official OURS; stop"
        (a.out / "score.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        return 1
    hours = sum(v["hours"] for v in b.values())
    med_b = float(np.median(ttcs(filled["B12"][0], lab_lvl)))
    for arm in ("F78", "S19j"):
        grid = seg[arm]
        r: dict = {"in_sample": {GRID_NAMES[arm][g]: {"invalid_pess": sum(v["l1_invalid"] for v in grid[g].values()),
                                                      "invalid_opt": sum(v["l1_invalid_opt"] for v in grid[g].values()),
                                                      "threats": sum(len(v["valid_set"]) for v in grid[g].values())} for g in range(len(grid))}}
        gate = {}
        cls_g = [le.classify(le.load_point(d), lab_lvl) for d in filled[arm]]
        for mode, key in (("pess", "l1_invalid"), ("opt", "l1_invalid_opt")):
            ch = loso(b, grid, key)
            held = {s: grid[ch[s]][s] for s in SEGS}
            score, lost = fold_stats(b, held, SEGS, key)
            worst = max(len(set(b[s]["valid_set"]) - set(held[s]["valid_set"])) for s in SEGS)
            # median TTC of the held-out caught threats: per segment from the chosen grid point's filled run
            tt = []
            for s in SEGS:
                tt += [x for x in cls_g[ch[s]][s]["valid"].values() if math.isfinite(x)]
            med = float(np.median(tt)) if tt else None
            inv_h = sum(held[s][key] for s in SEGS) / hours
            gate[mode] = {"chosen": {s: GRID_NAMES[arm][g] for s, g in ch.items()}, "score": score, "threats_lost": lost,
                          "threats_held": sum(len(held[s]["valid_set"]) for s in SEGS), "threats_B12": sum(len(b[s]["valid_set"]) for s in SEGS),
                          "invalid_held": sum(held[s][key] for s in SEGS), "invalid_B12": sum(b[s][key] for s in SEGS),
                          "false_per_h_held": inv_h, "worst_segment_lost": worst, "median_ttc_held": med, "median_ttc_B12": med_b,
                          "pass": bool(score > 0 and worst < 2 and med is not None and med >= med_b - 0.3)}
        r["gate"] = gate
        r["pass"] = gate["pess"]["pass"] and gate["opt"]["pass"]
        res[arm] = r
        print(arm, json.dumps(r, default=str), flush=True)
    res["S20y"] = "stopped: control C3 failed (E:/week_runs/a78/ego/control_c3.json, best |r| 0.51 < 0.7)"
    (a.out / "score.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
