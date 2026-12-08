"""v4 EXPLORATORY: KITTI-fitted distance methods on the CARLA rows of the old project (read-only).

  /d/adas_work/.venv_paper/Scripts/python.exe scripts/16_carla_exploratory.py [--dry-run]

Row folders are the ones named in <carla_project>/configs/runs.yaml (v4.carla.rows_keys). Methods are the frozen ones (V2-asis, V2-M,
G, CAND, fitted on KITTI Object, near reference) and are scored per camera against gt_nearest_m with the CARLA GT box and, where a
detection exists, the YOLO box (det_box). If a required column is missing the script writes status 'skipped' and exits 0.
--dry-run stops after reading the rows (counts only, no metric).
EXPLORATORY: these CARLA sets were used many times in the old project and CARLA is synthetic: no claim may rest on them."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.audit import add_cx, assert_no_test_day, fit_set, load_audit_objects
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of, write_json
from dtt.confirm import carla_boxes, frozen_methods
from dtt.metrics import all_metrics

NOTE = (
    "EXPLORATORY. The CARLA dev/test/legacy sets were used many times in the old project (model selection, ablations) and CARLA is "
    "synthetic: nothing here is confirmation evidence. Distances are gt_nearest_m (nearest point of the object). Class mapping: "
    "broad_class -> KITTI prior class with config yolo_to_kitti (car->Car, truck->Truck, bus->Truck, person->Pedestrian, "
    "bicycle->Cyclist, motorcycle->Cyclist); the same class is used for GT-box and YOLO-box rows (CARLA has no separate detector class)."
)


def load_rows(cfg) -> tuple:
    """{name: DataFrame} from the folders named in runs.yaml, plus a list of problems (missing folder/column)."""
    proj = path_of(cfg, "carla_project")
    runs = yaml.safe_load((proj / "configs" / "runs.yaml").read_text(encoding="utf-8"))
    cc, sets, problems = cfg["v4"]["carla"], {}, []
    for key in cc["rows_keys"]:
        f = proj / "outputs" / runs[key] / "rows.jsonl"
        if not f.exists():
            problems.append(f"{key}: {f} not found")
            continue
        df = pd.read_json(f, lines=True)
        miss = [c for c in cc["required_columns"] if c not in df.columns]
        if miss:
            problems.append(f"{key}: missing columns {miss}")
        else:
            sets[key] = df
    return sets, problems, {k: runs[k] for k in cc["rows_keys"] if k in runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    sets, problems, folders = load_rows(cfg)
    run = out_dir(cfg, "carla_exploratory")
    base = dict(status="ok", exploratory=True, note=NOTE, row_folders=folders)
    if problems or not sets:
        write_json(
            run / "carla_exploratory.json",
            dict(
                base,
                status="skipped",
                reason="; ".join(problems) or "no row sets",
                problems=problems,
            ),
            cfg,
        )
        print("skipped:", problems)
        return
    counts = {
        k: {c: int(n) for c, n in d.camera_id.value_counts().items()}
        for k, d in sets.items()
    }
    if args.dry_run:
        write_json(
            run / "carla_exploratory.json",
            dict(base, status="dry-run", camera_row_counts=counts),
            cfg,
        )
        print("dry run:", json.dumps(counts))
        return
    kept, _, info = load_audit_objects(cfg)
    add_cx(kept, cfg)
    assert_no_test_day(kept, cfg)
    protocol = json.loads(
        (PROJECT_DIR / cfg["v4"]["protocol_path"]).read_text(encoding="utf-8")
    )
    meth, minfo, _ = frozen_methods(cfg, protocol, PROJECT_DIR, fit_set(kept))
    methods = meth["near"]  # near reference (gt_nearest_m)
    out = {}
    for key, df in sets.items():
        out[key] = {}
        for boxes in ("gt", "yolo"):
            b, z, cam, n_unmapped = carla_boxes(df, cfg, boxes)
            pred = {k: methods[k](b) for k in ("V2-asis", "V2-M", "G", "CAND")}
            blk = dict(
                n=len(z),
                n_class_unmapped_dropped=n_unmapped,
                overall={k: all_metrics(p, z) for k, p in pred.items()},
                per_camera={},
            )
            for c in sorted(set(cam)):
                m = cam == c
                blk["per_camera"][c] = {
                    k: dict(
                        n=int(m.sum()),
                        abs_rel=all_metrics(p[m], z[m])["abs_rel"],
                        bias=all_metrics(p[m], z[m])["bias"],
                    )
                    for k, p in pred.items()
                }
            out[key][boxes] = blk
    write_json(
        run / "carla_exploratory.json",
        dict(
            base,
            test_drop=info,
            frozen_methods=minfo,
            camera_row_counts=counts,
            results=out,
        ),
        cfg,
        n_samples=len(kept),
    )
    print("written to", run)


if __name__ == "__main__":
    main()
