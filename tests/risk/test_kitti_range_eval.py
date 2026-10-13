from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "kitti_range_eval",
    Path(__file__).resolve().parents[2] / "scripts/risk/kitti_range_eval.py",
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_gt_longitudinal_ry0_and_ry_pi2():
    # centre (0, 1, 10), h=1.5, w=1.6, l=4.0
    assert mod.gt_longitudinal_m(1.5, 1.6, 4.0, 0.0, 1.0, 10.0, 0.0) == pytest.approx(10.0 - 0.8)
    assert mod.gt_longitudinal_m(1.5, 1.6, 4.0, 0.0, 1.0, 10.0, math.pi / 2) == pytest.approx(10.0 - 2.0)


def test_box_iou_and_match_greedy():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (0.0, 0.0, 10.0, 10.0)
    assert mod.box_iou(a, b) == pytest.approx(1.0)
    c = (20.0, 20.0, 30.0, 30.0)
    assert mod.box_iou(a, c) == 0.0
    preds = [(0, a), (1, c)]
    gts = [(0, (1.0, 1.0, 9.0, 9.0)), (1, (20.0, 20.0, 30.0, 30.0))]
    m = mod.match_greedy(preds, gts)
    assert m[0] == 0 and m[1] == 1


def _label_line(frame, tid, typ, trunc, occ, bbox, hwl, xyz, ry):
    l, t, r, b = bbox
    h, w, length = hwl
    x, y, z = xyz
    return (
        f"{frame} {tid} {typ} {trunc} {occ} 0.0 "
        f"{l} {t} {r} {b} {h} {w} {length} {x} {y} {z} {ry}"
    )


def _write_jsonl(path: Path, rows: list[dict], gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")


def _build_fixture(tmp_path: Path, *, gz: bool = False) -> tuple[Path, Path]:
    """Synthetic KITTI root + one run with a near lead car and a far car."""
    kitti = tmp_path / "KITTI" / "Tracking"
    label_dir = kitti / "training" / "label_02"
    label_dir.mkdir(parents=True)
    # frame 0: lead car at ~10m (bin [0,20)), far car at ~30m (bin [20,40))
    # h=1.5 w=1.6 l=4; ry=0 -> gt_long = z - w/2
    # lead: z=10.8 -> long=10.0, x=0.1; far: z=30.8 -> long=30.0, x=5.0 (not lead)
    lines_lbl = [
        _label_line(0, 1, "Car", 0.0, 0, (100, 200, 200, 300), (1.5, 1.6, 4.0), (0.1, 1.5, 10.8), 0.0),
        _label_line(0, 2, "Car", 0.0, 0, (400, 200, 500, 300), (1.5, 1.6, 4.0), (5.0, 1.5, 30.8), 0.0),
        _label_line(0, -1, "DontCare", -1, -1, (0, 0, 1, 1), (1, 1, 1), (0, 0, 1), 0.0),
    ]
    (label_dir / "0001.txt").write_text(chr(10).join(lines_lbl) + chr(10), encoding="utf-8")

    run = tmp_path / "run_0001"
    parallel = run / "runtime" / "parallel"
    parallel.mkdir(parents=True)
    suffix = ".jsonl.gz" if gz else ".jsonl"
    t = 1_000_000_000
    frame = {
        "frame_id": "0001_000000",
        "timestamp_ns": t,
        "source": {"sequence_id": "0001", "frame_index": 0},
        "detections": [
            {"track_id": "p1", "bbox": {"xmin": 100, "ymin": 200, "xmax": 200, "ymax": 300}},
            {"track_id": "p2", "bbox": {"xmin": 400, "ymin": 200, "xmax": 500, "ymax": 300}},
        ],
    }
    risks = [
        {
            "frame_id": "0001_000000",
            "track_id": "p1",
            "timestamp_ns": t,
            "lane_relation": {"relation": "SAME_LANE"},
            "fused": {"stale": False, "range_longitudinal_m": 11.0, "range_lateral_m": 0.1, "range_sigma_m": 0.2},
        },
        {
            "frame_id": "0001_000000",
            "track_id": "p2",
            "timestamp_ns": t,
            "lane_relation": {"relation": "OUTSIDE_COVERAGE"},
            "fused": {"stale": False, "range_longitudinal_m": 33.0, "range_lateral_m": 5.0, "range_sigma_m": 0.2},
        },
    ]
    corridor = {
        "frame_id": "0001_000000",
        "corridor": {
            "source": "detected",
            "width_m": 4.0,
            "centerline_coeffs": [0.0, 0.0, 0.0],
            "reject_reason": None,
        },
    }
    _write_jsonl(parallel / f"track_frames{suffix}", [frame], gz=gz)
    _write_jsonl(parallel / f"track_range_risk{suffix}", risks, gz=gz)
    _write_jsonl(parallel / f"corridor_frames{suffix}", [corridor], gz=gz)
    return kitti, run


def test_absrel_coverage_bins_and_lead_modes(tmp_path: Path):
    kitti, run = _build_fixture(tmp_path)
    out = tmp_path / "out_same"
    assert mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "same_lane", "--out", str(out)]) == 0
    summary = json.loads((out / "kitti_range_eval.json").read_text(encoding="utf-8"))
    assert (out / "kitti_range_by_bin.png").is_file()
    overall = summary["object_range"]["overall"]
    # 2 eligible GT objects, both matched with range
    assert overall["gt_objects"] == 2
    assert overall["matched_with_range"] == 2
    assert overall["coverage"] == pytest.approx(1.0)
    # AbsRel: |11-10|/10=0.1 and |33-30|/30=0.1
    assert overall["absrel"]["mean"] == pytest.approx(0.1)
    assert overall["absrel"]["p50"] == pytest.approx(0.1)
    b0 = summary["object_range"]["by_bin"]["[0,20)"]
    b1 = summary["object_range"]["by_bin"]["[20,40)"]
    assert b0["gt_objects"] == 1 and b0["coverage"] == pytest.approx(1.0)
    assert b1["gt_objects"] == 1 and b1["coverage"] == pytest.approx(1.0)
    lead = summary["lead"]
    assert lead["gt_lead_frames"] == 1
    assert lead["pred_and_gt_frames"] == 1
    assert lead["coverage"] == pytest.approx(1.0)
    assert lead["identity_accuracy"] == pytest.approx(1.0)
    assert lead["absrel"]["mean"] == pytest.approx(0.1)

    out_h = tmp_path / "out_hybrid"
    assert mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "hybrid", "--out", str(out_h)]) == 0
    hy = json.loads((out_h / "kitti_range_eval.json").read_text(encoding="utf-8"))
    # SAME_LANE hit still wins in hybrid
    assert hy["lead"]["identity_accuracy"] == pytest.approx(1.0)

    out_c = tmp_path / "out_corridor"
    assert mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "corridor", "--out", str(out_c)]) == 0
    co = json.loads((out_c / "kitti_range_eval.json").read_text(encoding="utf-8"))
    assert co["lead"]["pred_and_gt_frames"] == 1


def test_refuse_overwrite(tmp_path: Path):
    kitti, run = _build_fixture(tmp_path)
    out = tmp_path / "out"
    assert mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "same_lane", "--out", str(out)]) == 0
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "same_lane", "--out", str(out)])


def test_gz_inputs(tmp_path: Path):
    kitti, run = _build_fixture(tmp_path, gz=True)
    out = tmp_path / "out_gz"
    assert mod.main(["--kitti-root", str(kitti), "--runs", str(run), "--lead-mode", "same_lane", "--out", str(out)]) == 0
    summary = json.loads((out / "kitti_range_eval.json").read_text(encoding="utf-8"))
    assert summary["object_range"]["overall"]["gt_objects"] == 2
    assert summary["per_sequence"][0]["sequence_id"] == "0001"


def test_plot_by_bin_from_json(tmp_path: Path):
    summary = {
        "object_range": {
            "by_bin": {
                "[0,20)": {"coverage": 0.5, "absrel": {"p50": 0.1}},
                "[20,40)": {"coverage": 0.8, "absrel": {"p50": 0.2}},
                "[40,60)": {"coverage": None, "absrel": {"p50": None}},
                "[60,80)": {"coverage": 0.0, "absrel": {"p50": 0.0}},
            }
        }
    }
    png = tmp_path / "kitti_range_by_bin.png"
    mod.plot_by_bin(summary, png)
    assert png.is_file() and png.stat().st_size > 0



def test_detection_index_uses_track_frame_v1_field():
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location("kre2", _P(__file__).resolve().parents[2] / "scripts/risk/kitti_range_eval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    idx = m.detection_bbox_index({"detections": [{"track_id": "7", "bbox_xyxy_px": [10.0, 20.0, 50.0, 60.0]}]})
    assert idx == {"7": (10.0, 20.0, 50.0, 60.0)}
