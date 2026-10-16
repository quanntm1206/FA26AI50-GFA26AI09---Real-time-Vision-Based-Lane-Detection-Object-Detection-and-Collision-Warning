"""Score the laptop ABAB runs with the official gates.checks.int_01 (report.json placed as <tmp>/parallel/parallel_D.json)."""
import json, shutil, sys, tempfile
from pathlib import Path
REPO = Path(r"E:\Đồ án\FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance\Phân chia\Integration_Triet_Khang")
sys.path.insert(0, str(REPO / "gates"))
import checks  # noqa: E402

D = Path(__file__).parent / "laptop_abab"
rows = []
for p in sorted(D.glob("*_report.json")):
    tag = p.name.split("_lab_")[1].replace("_report.json", "")
    r = json.loads(p.read_text(encoding="utf-8")); par = r["runs"]["parallel"]
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "parallel").mkdir(); shutil.copy(p, Path(t) / "parallel" / "parallel_D.json")
        res = checks.int_01(Path(t), "integration")
    rows.append({"run": tag, "arm": tag[0], "fps": par["throughput_fps"], "dropped": par["dropped_frames"], "offered": par["offered_frames"],
                 "e2e_p95": par["e2e_ms_from_capture"]["p95"], "object_p50": par["per_model_infer_ms"]["object"]["p50"],
                 "gate_status": str(res.status), "gate_details": res.details})
order = sorted(rows, key=lambda x: (x["run"][-1], x["arm"]))
pairs = [{"pair": k, "fps_B_minus_A": next(x["fps"] for x in rows if x["run"] == f"B_r{k}") - next(x["fps"] for x in rows if x["run"] == f"A_r{k}"),
          "dropped_B_minus_A": next(x["dropped"] for x in rows if x["run"] == f"B_r{k}") - next(x["dropped"] for x in rows if x["run"] == f"A_r{k}")} for k in "123"]
out = {"schema": "int01-laptop-abab-gate-v1", "machine": "RTX 4060 Laptop (FINAL)", "runs": order, "pairs": pairs,
       "A_pass": sum(1 for x in rows if x["arm"] == "A" and "PASS" in x["gate_status"]), "B_pass": sum(1 for x in rows if x["arm"] == "B" and "PASS" in x["gate_status"])}
(Path(__file__).parent / "laptop_abab_gate_v1.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
for x in order:
    print(x["run"], x["fps"], x["dropped"], x["e2e_p95"], round(x["object_p50"], 1), x["gate_status"], [d for d in x["gate_details"] if "max" in d or "min" in d][:3])
print(pairs, "A_pass", out["A_pass"], "B_pass", out["B_pass"])
