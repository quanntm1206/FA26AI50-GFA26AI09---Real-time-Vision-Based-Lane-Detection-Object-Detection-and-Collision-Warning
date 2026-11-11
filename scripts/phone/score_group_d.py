"""Group D of app_test_protocol_v1: static parity gates from the push_bench runs, scored with e5_phone_bench.score_det /
score_lane (phone_bench_protocol_v1 gates A/C/D and L_lane = student/RFS G1, all_lanes_match_rate >= 0.95 on culane_val330).

  python scripts/phone/score_group_d.py --runs E:/adastest_data/runs/groupD --sets D:/FA26AI71_d4/phone_e5/sets \
      --replica-det-dd <json> --replica-lane rfs=<json> --replica-lane student=<json> --out docs/reports/app/group_d_v1.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "validation"),
                str(Path(__file__).resolve().parents[2] / "src")]
from e5_phone_bench import score_det, score_lane  # noqa: E402

LANE_RUNS = {"rfs": "culane_acc_clrnet800_rfs", "student": "culane_acc_ufldv2s800_gpu"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--replica-det-dd", type=Path, required=True)
    ap.add_argument("--replica-lane", action="append", default=[], help="name=path, name in rfs / student")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    out = {"protocol": "docs/reports/app/app_test_protocol_v1.json group D", "detector_parity_dd": {}, "lane_parity": {}}
    rd = load(a.replica_det_dd)
    for b in ("gpu", "cpu"):
        run = a.runs / f"bdd_acc_544x960_fp16_dd_{b}" / "results.json"
        if run.is_file():
            r = score_det(load(run), rd, a.sets / "bdd_val330")
            out["detector_parity_dd"][b] = {"phone_mAP50": r["phone"]["mAP50"], "replica_mAP50": r["pc_replica"]["mAP50"], **r["gates"]}
    for spec in a.replica_lane:
        name, path = spec.split("=", 1)
        run = a.runs / LANE_RUNS[name] / "results.json"
        if run.is_file():
            doc = load(run)
            h = doc.get("header", doc)
            out["lane_parity"][name] = {**score_lane(doc, load(path), a.sets / "culane_val330"),
                                        "lane_backend": [x.get("lane_backend") for x in doc["items"] if x.get("lane_backend")][:1] or h.get("lane_backend")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
