"""Aggregate result_*.json from the 3 machines (+ optional latency.json) into paper tables and charts.

Usage:
  python compare_results.py --results <collected>\\results_all [--latency latency.json] --out <...>\\comparison
Outputs: comparison.csv, comparison.md, per_class_mAP.csv, fig_map_vs_params.png, fig_map_vs_latency.png (if latency).
Smoke results are ignored. Missing models are listed explicitly, never filled in.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

EXPECTED = ["yolov10n", "yolov10s", "yolo11n", "yolo11s", "yolov8n", "yolov8s"]
FAMILY_COLOR = {"yolov10": "#2a78d6", "yolo11": "#eb6834", "yolov8": "#1baf7a"}  # validated categorical palette


def family(model: str) -> str:
    return model[:-1]


def load_results(folder: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(folder.rglob("result_*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        if j.get("smoke"):
            continue
        if j["model"] in out:
            raise SystemExit(f"duplicate result for {j['model']}: {p}")
        out[j["model"]] = j
    return out


def build_rows(results: dict[str, dict], latency: dict | None) -> list[dict]:
    rows = []
    for m in EXPECTED:
        if m not in results:
            continue
        r = results[m]
        mv = r["metrics_val"]
        lat = (latency or {}).get("models", {}).get(m, {}).get("total", {})
        fused = r.get("params_fused") is not None
        gfl = r.get("gflops_fused") if fused else r.get("gflops")
        rows.append({
            "model": m, "family": family(m), "scale": m[-1],
            "params_M": round((r["params_fused"] if fused else r["params"]) / 1e6, 2),
            "gflops": None if gfl is None else round(gfl, 2), "params_basis": "fused" if fused else "as_loaded",
            "size_MB": round(r["best_pt"]["bytes"] / 1e6, 1),
            "mAP50_95": round(mv["mAP50_95"] * 100, 2), "mAP50": round(mv["mAP50"] * 100, 2),
            "precision": round(mv["precision"] * 100, 2), "recall": round(mv["recall"] * 100, 2),
            "latency_p50_ms": lat.get("p50"), "latency_p95_ms": lat.get("p95"),
            "train_gpu": r["environment"].get("gpu"), "batch_override": bool(r.get("overrides")),
        })
    return rows


def write_outputs(rows: list[dict], results: dict[str, dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    missing = [m for m in EXPECTED if m not in results]
    lines = ["| Model | Params (M) | GFLOPs | mAP50-95 | mAP50 | P | R | p50 ms | p95 ms |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['params_M']} | {r['gflops'] if r['gflops'] is not None else 'n/a'} | {r['mAP50_95']} | {r['mAP50']} | "
                     f"{r['precision']} | {r['recall']} | {r['latency_p50_ms'] if r['latency_p50_ms'] is not None else 'not measured'} | "
                     f"{r['latency_p95_ms'] if r['latency_p95_ms'] is not None else 'not measured'} |")
    lines.append("")
    lines.append(f"Missing models: {', '.join(missing) if missing else 'none'}")
    lines.append("mAP on BDD100K official val (10,000 images); latency only from one common machine (benchmark_latency.py).")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    classes = sorted({c for r in results.values() for c in r["metrics_val"]["per_class_mAP50_95"]})
    with (out / "per_class_mAP.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [m for m in EXPECTED if m in results])
        for c in classes:
            w.writerow([c] + [round(results[m]["metrics_val"]["per_class_mAP50_95"].get(c, float("nan")) * 100, 2)
                              for m in EXPECTED if m in results])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for xkey, xlabel, fname in (("params_M", "Params (M)", "fig_map_vs_params.png"),
                                ("latency_p50_ms", "p50 latency (ms, common machine)", "fig_map_vs_latency.png")):
        pts = [r for r in rows if r[xkey] is not None]
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for fam, col in FAMILY_COLOR.items():
            fr = sorted((r for r in pts if r["family"] == fam), key=lambda r: r[xkey])
            if fr:
                ax.plot([r[xkey] for r in fr], [r["mAP50_95"] for r in fr], "-o", color=col, lw=2, ms=7, label=fam)
                for r in fr:
                    ax.annotate(r["model"], (r[xkey], r["mAP50_95"]), xytext=(5, 4), textcoords="offset points", fontsize=7)
        ax.set_xlabel(xlabel); ax.set_ylabel("mAP50-95 (%) BDD100K val"); ax.grid(alpha=0.3); ax.legend(frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.savefig(out / fname, dpi=200, bbox_inches="tight"); plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--latency", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    results = load_results(a.results)
    latency = json.loads(a.latency.read_text(encoding="utf-8")) if a.latency else None
    rows = build_rows(results, latency)
    write_outputs(rows, results, a.out)
    print((a.out / "comparison.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
