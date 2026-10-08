from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

KITTI_CLASSES = ["Car", "Pedestrian"]
LABEL_TO_KITTI = {"car": "Car", "pedestrian": "Pedestrian"}


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def jsonl_to_kitti_txt_lines(jsonl_path: Path, kitti_class: str) -> list[str]:
    """Convert track_frame_v1 JSONL to KITTI result txt lines for one class."""
    label_map = {"Car": {"car"}, "Pedestrian": {"pedestrian"}}
    accepted = label_map.get(kitti_class, set())
    lines: list[str] = []
    for raw_line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        frame_idx = int(row["source"]["frame_index"])
        for det in row.get("detections", []):
            if det.get("label") not in accepted:
                continue
            tid_raw = det.get("track_id")
            tid = int(tid_raw) if tid_raw is not None else -1
            x1, y1, x2, y2 = det["bbox_xyxy_px"]
            conf = float(det.get("confidence", 1.0))
            line = (
                f"{frame_idx} {tid} {kitti_class} -1 -1 -10 "
                f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                f"-1 -1 -1 -1000 -1000 -1000 -10 {conf:.6f}"
            )
            lines.append(line)
    return lines


def build_seqmap(sequences: list[str], gt_dir: Path) -> list[tuple[str, int]]:
    """Return (seq_name, length) tuples from GT label files."""
    result = []
    for seq in sequences:
        gt_file = Path(gt_dir) / f"{seq}.txt"
        if not gt_file.is_file():
            raise SystemExit(f"GT label file not found: {gt_file}")
        frames: set[int] = set()
        for ln in gt_file.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if parts:
                frames.add(int(parts[0]))
        length = max(frames) + 1 if frames else 0
        result.append((seq, length))
    return result


def extract_metrics(te_result: dict, kitti_class: str) -> dict:
    """Pull HOTA/DetA/AssA/MOTA/IDF1 from a TrackEval per-class result."""
    import numpy as np
    out: dict = {}
    for metric_name in ("HOTA", "CLEAR", "Identity"):
        sub = te_result.get(metric_name, {})  # already the COMBINED_SEQ / class level (see run_trackeval)
        if metric_name == "HOTA":
            hota_arr = sub.get("HOTA", None)
            deta_arr = sub.get("DetA", None)
            assa_arr = sub.get("AssA", None)
            out["HOTA"] = float(np.mean(hota_arr)) if hota_arr is not None else None
            out["DetA"] = float(np.mean(deta_arr)) if deta_arr is not None else None
            out["AssA"] = float(np.mean(assa_arr)) if assa_arr is not None else None
        elif metric_name == "CLEAR":
            out["MOTA"] = sub.get("MOTA", None)
        elif metric_name == "Identity":
            out["IDF1"] = sub.get("IDF1", None)
    return out


def _write_gt_layout(kitti: Path, sequences: list[str], gt_root: Path) -> None:
    label_dir = Path(gt_root) / "label_02"
    label_dir.mkdir(parents=True, exist_ok=True)
    src_label_dir = Path(kitti) / "training" / "label_02"
    for seq in sequences:
        src = src_label_dir / f"{seq}.txt"
        dst = label_dir / f"{seq}.txt"
        if not dst.exists():
            shutil.copyfile(src, dst)


def _write_seqmap(sequences: list[str], gt_dir: Path, seq_lengths: list[tuple[str, int]]) -> Path:
    seqmap_path = Path(gt_dir) / "evaluate_tracking.seqmap.training"
    lines = []
    for seq, length in seq_lengths:
        lines.append(f"{seq} empty {seq} {length}")
    seqmap_path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8", newline=chr(10))
    return seqmap_path

def run_trackeval(
    kitti: Path,
    tracks_dir: Path,
    out: Path,
    sequences: list[str] | None = None,
    name: str = "ours",
) -> dict:
    """Run TrackEval KITTI evaluation. Lazy-imports trackeval."""
    out_json = Path(out) / "trackeval.json"
    refuse_overwrite(out_json)
    try:
        import trackeval
    except ImportError as e:
        raise SystemExit(
            "trackeval not installed. Install: "
            "pip install git+https://github.com/JonathonLuiten/TrackEval.git"
            f" | error: {e}"
        ) from e
    from trackeval.datasets import Kitti2DBox
    from trackeval.metrics import HOTA, CLEAR, Identity
    gt_label_dir = Path(kitti) / "training" / "label_02"
    if sequences is None:
        sequences = sorted(p.stem for p in gt_label_dir.glob("*.txt"))
    if not sequences:
        raise SystemExit(f"No sequences found in {gt_label_dir}")
    seq_lengths = build_seqmap(sequences, gt_label_dir)
    te_root = Path(out) / "trackeval_data"
    gt_root = te_root / "gt"
    _write_gt_layout(Path(kitti), sequences, gt_root)
    _write_seqmap(sequences, gt_root, seq_lengths)
    tracker_data_dir = te_root / "trackers" / name / "data"
    tracker_data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir = Path(tracks_dir) / "kitti_tracks"
    for seq in sequences:
        jsonl_path = jsonl_dir / f"{seq}.jsonl"
        if not jsonl_path.is_file():
            raise SystemExit(f"Missing JSONL for sequence {seq}: {jsonl_path}")
        txt_path = tracker_data_dir / f"{seq}.txt"
        if not txt_path.exists():
            all_lines: list[str] = []
            for kls in KITTI_CLASSES:
                all_lines.extend(jsonl_to_kitti_txt_lines(jsonl_path, kls))
            all_lines.sort(key=lambda ln: int(ln.split()[0]))
            txt_path.write_text(chr(10).join(all_lines) + chr(10), encoding="utf-8", newline=chr(10))
    dataset_cfg = {
        "GT_FOLDER": str(gt_root),
        "TRACKERS_FOLDER": str(te_root / "trackers"),
        "SPLIT_TO_EVAL": "training",
        "CLASSES_TO_EVAL": list(KITTI_CLASSES),
        "TRACKER_LIST": [name],
        "USE_PARALLEL": False,
        "NUM_PARALLEL_CORES": 1,
        "PRINT_RESULTS": False,
        "PRINT_ONLY_COMBINED": True,
        "OUTPUT_FOLDER": str(Path(out) / "trackeval_results"),
        "OUTPUT_SUMMARY": False,
        "OUTPUT_EMPTY_CLASSES": False,
    }
    dataset = Kitti2DBox(dataset_cfg)
    metrics_list = [HOTA(), CLEAR(), Identity()]
    evaluator = trackeval.Evaluator({
        "USE_PARALLEL": False, "PRINT_RESULTS": False,
        "PRINT_CONFIG": False, "TIME_PROGRESS": False,
        "DISPLAY_LESS_PROGRESS": True, "OUTPUT_FOLDER": None,
        "OUTPUT_SUMMARY": False, "OUTPUT_EMPTY_CLASSES": False,
    })
    te_result, _ = evaluator.evaluate([dataset], metrics_list)
    per_class: dict[str, dict] = {}
    for kls in KITTI_CLASSES:
        # TrackEval layout: output_res[dataset][tracker][sequence|"COMBINED_SEQ"][class][metric][field]
        per_class[kls] = extract_metrics(te_result[dataset.get_name()][name]["COMBINED_SEQ"][kls.lower()], kls)
    doc = {
        "dataset": "KITTI Tracking",
        "split": "training",
        "sequences": sequences,
        "tracker_name": name,
        "metrics_per_class": per_class,
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2) + chr(10), encoding="utf-8", newline=chr(10))
    print(json.dumps(doc, indent=1))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KITTI Tracking eval via TrackEval")
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--tracks-dir", type=Path, required=True)
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="ours")
    a = ap.parse_args(argv)
    run_trackeval(a.kitti, a.tracks_dir, a.out, a.sequences, a.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
