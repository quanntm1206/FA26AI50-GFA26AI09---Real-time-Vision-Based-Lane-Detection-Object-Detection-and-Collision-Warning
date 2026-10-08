"""Hyperparameter sweep for KITTI tracking (dev / held-out).

Runs track_tools.kitti_eval for each (result, tracker, imgsz, conf) combo.
Writes <out-dir>/<split>/<model>_<tracker>_img<imgsz>_conf<c>/ then sweep_<split>.json/.md.

Dev = sequences 0000-0010 (tune here). Held-out = 0011-0020 (final config only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import track_tools as T

DEV_SEQS = [f"{i:04d}" for i in range(0, 11)]
HELDOUT_SEQS = [f"{i:04d}" for i in range(11, 21)]


def parse_conf(s: str) -> float | None:
    if s.lower() == "none":
        return None
    return float(s)


def conf_tag(conf: float | None) -> str:
    return "none" if conf is None else str(conf)


def combo_dirname(model_id: str, tracker: str, imgsz: int, conf: float | None) -> str:
    safe = model_id.replace("/", "_")
    return f"{safe}_{tracker}_img{imgsz}_conf{conf_tag(conf)}"


def sequences_for(split: str) -> list[str]:
    if split == "dev":
        return list(DEV_SEQS)
    if split == "heldout":
        return list(HELDOUT_SEQS)
    if split == "all":
        return list(DEV_SEQS) + list(HELDOUT_SEQS)
    raise SystemExit(f"unknown split {split!r}")


def _metrics_row(doc: dict) -> dict:
    m = doc.get("metrics") or {}
    d = (doc.get("metrics_detail") or {}).get("overall") or {}
    mf = doc.get("metrics_kitti_filtered") or {}
    return {
        "IDF1": m.get("IDF1"),
        "MOTA": m.get("MOTA"),
        "FN": d.get("FN", mf.get("FN")),
        "FP": d.get("FP", mf.get("FP")),
        "IDSW": m.get("ID_switches"),
        "IDF1_kitti_filtered": mf.get("IDF1"),
        "MOTA_kitti_filtered": mf.get("MOTA"),
        "FN_kitti_filtered": mf.get("FN"),
        "FP_kitti_filtered": mf.get("FP"),
        "IDSW_kitti_filtered": mf.get("ID_switches"),
        "mean_det_track_ms": doc.get("mean_det_track_ms"),
    }


def write_markdown(path: Path, rows: list[dict]) -> None:
    cols = [
        "combo", "IDF1", "MOTA", "FN", "FP", "IDSW",
        "IDF1_kitti_filtered", "MOTA_kitti_filtered", "FN_kitti_filtered",
        "FP_kitti_filtered", "IDSW_kitti_filtered", "mean_det_track_ms",
    ]
    out_lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        out_lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    path.write_text(chr(10).join(out_lines) + chr(10), encoding="utf-8", newline=chr(10))


def run_sweep(
    results: list[Path],
    kitti: Path,
    out_dir: Path,
    split: str,
    imgsz_list: list[int],
    conf_list: list[float | None],
    trackers: list[str],
    device: str = "0",
    confirm_heldout: bool = False,
    kitti_eval_fn=None,
) -> dict:
    if split in ("heldout", "all") and not confirm_heldout:
        raise SystemExit(
            "refusing --split heldout/all without --confirm-heldout "
            "(held-out is only for the final chosen config)"
        )
    eval_fn = kitti_eval_fn or T.kitti_eval
    seqs = sequences_for(split)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    combos: list[dict] = []
    for result_json in results:
        rdoc = json.loads(Path(result_json).read_text(encoding="utf-8"))
        model_id = rdoc["model"]
        for tracker in trackers:
            for imgsz in imgsz_list:
                for conf in conf_list:
                    name = combo_dirname(model_id, tracker, imgsz, conf)
                    combo_dir = split_dir / name
                    metrics_path = combo_dir / "tracking_metrics.json"
                    entry = {
                        "combo": name,
                        "result": str(result_json),
                        "model": model_id,
                        "tracker": tracker,
                        "imgsz": imgsz,
                        "conf": T.effective_conf(conf),
                        "conf_arg": conf,
                        "dir": str(combo_dir),
                        "skipped": False,
                    }
                    if metrics_path.exists():
                        entry["skipped"] = True
                        doc = json.loads(metrics_path.read_text(encoding="utf-8"))
                    else:
                        combo_dir.mkdir(parents=True, exist_ok=True)
                        eval_fn(
                            Path(result_json), Path(kitti), combo_dir, seqs, device,
                            conf=conf, imgsz=imgsz, tracker=tracker,
                        )
                        doc = json.loads(metrics_path.read_text(encoding="utf-8"))
                    row = {"combo": name, **_metrics_row(doc)}
                    rows.append(row)
                    entry["metrics"] = row
                    combos.append(entry)
                    print(f"sweep {name}: skipped={entry['skipped']} IDF1={row.get('IDF1')}", flush=True)
    # Aggregate ALL finished combos under <out-dir>/<split>/ (not only this invocation).
    agg_rows: list[dict] = []
    for metrics_path in sorted(split_dir.glob("*/tracking_metrics.json")):
        doc = json.loads(metrics_path.read_text(encoding="utf-8"))
        agg_rows.append({"combo": metrics_path.parent.name, **_metrics_row(doc)})
    if not agg_rows:
        agg_rows = rows
    summary = {"split": split, "sequences": seqs, "combos": combos, "rows": agg_rows}
    (out_dir / f"sweep_{split}.json").write_text(
        json.dumps(summary, indent=2) + chr(10), encoding="utf-8", newline=chr(10)
    )
    write_markdown(out_dir / f"sweep_{split}.md", agg_rows)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, action="append", required=True, dest="results")
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("dev", "heldout", "all"), required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960, 1280])
    ap.add_argument("--conf", nargs="+", default=["0.25", "none"], help="floats or the word none")
    ap.add_argument("--tracker", nargs="+", default=["bytetrack", "botsort"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--confirm-heldout", action="store_true")
    args = ap.parse_args(argv)
    for tr in args.tracker:
        if tr not in ("bytetrack", "botsort"):
            raise SystemExit(f"tracker must be bytetrack|botsort, got {tr!r}")
    conf_list = [parse_conf(c) for c in args.conf]
    run_sweep(
        args.results, args.kitti, args.out_dir, args.split,
        list(args.imgsz), conf_list, list(args.tracker),
        device=args.device, confirm_heldout=args.confirm_heldout,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
