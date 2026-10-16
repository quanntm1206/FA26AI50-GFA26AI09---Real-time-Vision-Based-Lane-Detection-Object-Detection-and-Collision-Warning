"""Review R13/N18: for every post-review experiment, file modification times of protocol, SHA lock file and first result file.
Evidence level: filesystem mtimes (not git commits) — protocols live in E:/FA26AI71_Quan/artifacts, outside the repo."""
import json
import sys
from datetime import datetime
from pathlib import Path

A = Path("E:/FA26AI71_Quan/artifacts")
EXP = [
    ("TTC/FCW CARLA (runtime)", A / "t3_ttc_fcw_carla_20261016", "protocol_v1.json", "ttc_fcw_v6.json"),
    ("TTC scale-expansion", A / "t3_ttc_fcw_carla_20261016", "scale_ttc_protocol_v1.json", "scale_ttc_v6_dev.json"),
    ("Range fusion ablation", A / "t3_range_fusion_20261016", "protocol_v1.json", "fusion_ablation_v1.json"),
    ("FT1r4 Town03/Town07", A / "lane/intrusion_next/gd_ft1r4_dev_rescore_20261016", "protocol_v1.json", "town07_metrics_FT1r4_v1.json"),
    ("Detector paired bootstrap", A / "p1_detector_bootstrap_20261016", "bootstrap_detectors.py", "bootstrap_v1.json"),
    ("int8 CLRNet on A73", A / "lane/intrusion_next/gc_int8_clrnet_20261015/phone", "b5_protocol_v1.json", "b5_a73_latency_v1.json"),
    ("INT-01 load ladder", A / "int01_final_rtx4060_20261016", "d1_protocol_v1.json", None),
    ("GMC downscale", A / "t3_gmc_ablation_20261016", "gmc_scale_protocol_v1.json", "gmc_scale_dev_W240.json"),
    ("INT-01 speed-ups S1-S3", A / "int01_final_rtx4060_20261016", "speedup_protocol_v1.json", "speedup_eq_check_v1.json"),
    ("PC deploy on phone set", A / "t3_phone_vs_pc_20261016", "pc_deploy_on_phone_set.py", "pc_deploy_on_phone_set_v1.json"),
]


def mt(p):
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if p and p.exists() else None


rows = []
for name, d, proto, result in EXP:
    lock = next((p for p in (d / "pre_run_lock_sha256.txt", d / "d1_pre_run_lock_sha256.txt", d.parent / "pre_run_lock_sha256.txt") if p.exists()), None)
    rp = d / result if result else None
    rows.append({"experiment": name, "protocol": proto, "protocol_mtime": mt(d / proto), "lock_file": lock.name if lock else None,
                 "lock_mtime": mt(lock), "result": result, "result_mtime": mt(rp) if rp else None,
                 "protocol_before_result": (rp is not None and rp.exists() and (d / proto).stat().st_mtime <= rp.stat().st_mtime)})
out = Path(sys.argv[1])
out.write_text(json.dumps({"schema": "protocol-timeline-v1", "evidence": "filesystem mtime, not git commit; lock files append SHA lines over time",
                           "rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
for r in rows:
    print(r["experiment"], r["protocol_mtime"], r["lock_mtime"], r["result_mtime"], r["protocol_before_result"])
