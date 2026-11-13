"""O1 gate (object_week_protocol_v1): score the week INT-01 runs with the official gates.checks int_01 / int_02 and the A-vs-B output parity.

pass = (3/3 measured arm-B runs: int_01 thresholds met [PROVISIONAL on the PC counts, FINAL machine is the RTX 4060 laptop]
        and int_02 PASS) and parity (queue-all, 300 frames: 0 frames differ in track_frames and lane_frames, arm A vs arm B).
The warm-up run is reported, never scored. Prints one JSON object; --out also writes it.
"""
import argparse
import glob
import json
import shutil
import sys
import tempfile
from pathlib import Path

GATES = Path(__file__).resolve().parents[2] / "Phân chia" / "Integration_Triet_Khang" / "gates"
sys.path.insert(0, str(GATES))
import checks  # noqa: E402


def run_dir(outputs: Path, tag: str) -> Path | None:
    d = sorted(glob.glob(str(outputs / f"*_{tag}")))
    return Path(d[-1]) if d else None


def score(d: Path) -> dict:
    par = d / "runtime" / "parallel"
    rep = json.loads((par / "report.json").read_text(encoding="utf-8"))
    x = rep["runs"]["parallel"]
    with tempfile.TemporaryDirectory() as t:
        sub = Path(t) / "parallel"
        sub.mkdir()
        shutil.copy(par / "report.json", sub / "parallel_D.json")
        for f in ("track_frames.jsonl", "track_range_risk.jsonl"):
            if (par / f).exists():
                shutil.copy(par / f, sub / f)
        r1, r2 = checks.int_01(Path(t), "integration"), checks.int_02(Path(t), "integration")
    return {"dir": d.name, "fps": x["throughput_fps"], "dropped": x["dropped_frames"], "offered": x["offered_frames"],
            "e2e_p95": x["e2e_ms_from_capture"]["p95"], "object_p50": x["per_model_infer_ms"]["object"]["p50"],
            "int_01": str(r1.status), "int_01_details": r1.details, "int_02": str(r2.status), "int_02_details": r2.details[:3]}


def sig(stem: str, r: dict):
    if stem == "track_frames":
        return [(d.get("track_id"), d.get("label"), [round(v, 2) for v in d["bbox_xyxy_px"]]) for d in r.get("detections", [])]
    return json.dumps(r.get("lanes") or r.get("lane") or r.get("boundaries"), sort_keys=True, default=str)[:2000]


def parity(a: Path, b: Path) -> dict:
    res = {}
    for stem in ("track_frames", "lane_frames"):
        ia = {r["frame_id"]: r for r in map(json.loads, open(a / "runtime/parallel" / f"{stem}.jsonl", encoding="utf-8"))}
        ib = {r["frame_id"]: r for r in map(json.loads, open(b / "runtime/parallel" / f"{stem}.jsonl", encoding="utf-8"))}
        common = sorted(set(ia) & set(ib))
        diff = [f for f in common if sig(stem, ia[f]) != sig(stem, ib[f])]
        res[stem] = {"A": len(ia), "B": len(ib), "common": len(common), "differ": len(diff), "first_diff": diff[:3]}
    res["ok"] = all(v["differ"] == 0 and v["common"] == v["A"] == v["B"] == 300 for v in res.values() if isinstance(v, dict))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(Path.home() / "week_o1_outputs"))
    ap.add_argument("--out", default="")
    ap.add_argument("--score-only", action="store_true", help="always exit 0 (the job writes the file; the autopilot gate decides)")
    a = ap.parse_args()
    o = Path(a.outputs)
    runs = {t: score(d) for t in ["wk2_warm_B"] + [f"wk2_{arm}_r{k}" for k in (1, 2, 3) for arm in "AB"] if (d := run_dir(o, t)) and (d / "runtime/parallel/report.json").exists()}
    ea, eb = run_dir(o, "wk2_eq_A"), run_dir(o, "wk2_eq_B")
    ok_eq = ea and eb and all((x / "runtime/parallel/track_frames.jsonl").exists() for x in (ea, eb))
    par = parity(ea, eb) if ok_eq else {"ok": False, "note": "equivalence runs missing"}
    meas_b = [runs.get(f"wk2_B_r{k}") for k in (1, 2, 3)]
    ok_b = [bool(r) and r["int_01"] in ("PASS", "PROVISIONAL") and r["int_02"] == "PASS" for r in meas_b]
    fps_b = [r["fps"] for r in meas_b if r]
    out = {"pass": sum(ok_b) == 3 and par["ok"], "metric": "INT-01 arm B (S1 + worker processes) runs meeting int_01 + int_02, of 3",
           "value": sum(ok_b), "threshold": 3, "fps_B": fps_b, "fps_B_mean": round(sum(fps_b) / len(fps_b), 2) if fps_b else None,
           "A_runs_meeting_int01": sum(1 for k in (1, 2, 3) if runs.get(f"wk2_A_r{k}", {}).get("int_01") in ("PASS", "PROVISIONAL")),
           "parity_ok": par["ok"], "parity": par, "runs": runs,
           "machine": "PC desktop RTX 5060 Ti (not the FINAL RTX 4060 laptop)", "note": "PC RTX 5060 Ti: int_01 status is PROVISIONAL by design (final machine = RTX 4060 laptop)"}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pass", "metric", "value", "threshold", "machine", "fps_B", "fps_B_mean", "A_runs_meeting_int01", "parity_ok")}))
    return 0 if (a.score_only or out["pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
