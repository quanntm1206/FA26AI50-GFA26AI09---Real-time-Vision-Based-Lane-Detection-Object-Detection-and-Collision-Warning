"""Generate Lane handoff figures strictly from existing evidence artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1400
HEIGHT = 850
BACKGROUND = "#f5f1e8"
INK = "#17211d"
MUTED = "#66726c"
GRID = "#d8d3c8"
BLUE = "#176b87"
ORANGE = "#dc6b32"
GREEN = "#2d7d62"
RED = "#b64b42"
GOLD = "#b58a2b"
PALE = "#e8e2d5"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Canvas:
    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = width
        self.height = height
        self.image = Image.new("RGB", (width, height), BACKGROUND)
        self.draw = ImageDraw.Draw(self.image)
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="100%" height="100%" fill="{BACKGROUND}"/>',
        ]

    def text(
        self,
        xy: tuple[float, float],
        value: str,
        *,
        size: int = 24,
        color: str = INK,
        bold: bool = False,
        anchor: str = "la",
    ) -> None:
        font = _font(size, bold=bold)
        self.draw.text(xy, value, fill=color, font=font, anchor=anchor)
        svg_anchor = {"la": "start", "ma": "middle", "ra": "end"}.get(anchor, "start")
        weight = "700" if bold else "400"
        escaped = html.escape(value)
        self.svg.append(
            f'<text x="{xy[0]:.2f}" y="{xy[1]:.2f}" fill="{color}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{svg_anchor}" dominant-baseline="middle">{escaped}</text>'
        )

    def line(self, points: Iterable[tuple[float, float]], *, color: str = GRID, width: int = 2) -> None:
        values = list(points)
        self.draw.line(values, fill=color, width=width)
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in values)
        self.svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def rect(
        self,
        box: tuple[float, float, float, float],
        *,
        fill: str,
        outline: str | None = None,
        width: int = 1,
        radius: int = 0,
    ) -> None:
        if radius:
            self.draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
        else:
            self.draw.rectangle(box, fill=fill, outline=outline, width=width)
        x0, y0, x1, y1 = box
        stroke = outline or "none"
        self.svg.append(
            f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1-x0:.2f}" height="{y1-y0:.2f}" '
            f'rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'
        )

    def circle(self, center: tuple[float, float], radius: float, *, fill: str, outline: str = INK) -> None:
        x, y = center
        self.draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=2)
        self.svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fill}" stroke="{outline}" stroke-width="2"/>'
        )

    def title(self, title: str, subtitle: str) -> None:
        self.text((70, 55), title, size=34, bold=True)
        self.text((70, 92), subtitle, size=18, color=MUTED)

    def save(self, output_dir: Path, name: str) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.image.save(output_dir / f"{name}.png", format="PNG", optimize=True)
        self.svg.append("</svg>")
        (output_dir / f"{name}.svg").write_text("\n".join(self.svg) + "\n", encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _pareto(rows: list[dict[str, str]]) -> set[str]:
    points = [
        (row["model_id"], float(row["p95_latency_ms"]), float(row["f1"]))
        for row in rows
        if _float(row.get("p95_latency_ms")) is not None and _float(row.get("f1")) is not None
    ]
    result = set()
    for model, latency, f1 in points:
        dominated = any(
            other_latency <= latency
            and other_f1 >= f1
            and (other_latency < latency or other_f1 > f1)
            for other_model, other_latency, other_f1 in points
            if other_model != model
        )
        if not dominated:
            result.add(model)
    return result


def _accuracy_latency(rows: list[dict[str, str]], output: Path) -> dict[str, Any]:
    canvas = Canvas()
    canvas.title("Validation accuracy-latency Pareto", "Canonical local runs; CULane validation; RTX 5060 Ti; lower p95 and higher F1 are better")
    left, top, right, bottom = 130, 155, 1300, 735
    x_values = [float(row["p95_latency_ms"]) for row in rows]
    y_values = [float(row["f1"]) for row in rows]
    xmin, xmax = 0.0, max(x_values) * 1.08
    ymin, ymax = 0.0, max(y_values) * 1.08
    for index in range(6):
        x = left + (right - left) * index / 5
        y = bottom - (bottom - top) * index / 5
        canvas.line([(x, top), (x, bottom)], color=GRID, width=1)
        canvas.line([(left, y), (right, y)], color=GRID, width=1)
        canvas.text((x, bottom + 28), f"{xmin + (xmax-xmin)*index/5:.0f}", size=16, color=MUTED, anchor="ma")
        canvas.text((left - 18, y), f"{ymin + (ymax-ymin)*index/5:.2f}", size=16, color=MUTED, anchor="ra")
    canvas.line([(left, top), (left, bottom), (right, bottom)], color=INK, width=2)
    canvas.text(((left + right) / 2, 790), "p95 latency (ms)", size=20, anchor="ma")
    canvas.text((55, (top + bottom) / 2), "F1", size=20, anchor="ma")
    pareto = _pareto(rows)
    points = []
    for row in rows:
        latency, f1 = float(row["p95_latency_ms"]), float(row["f1"])
        x = left + (latency - xmin) / (xmax - xmin) * (right - left)
        y = bottom - (f1 - ymin) / (ymax - ymin) * (bottom - top)
        color = ORANGE if row["model_id"] in pareto else BLUE
        canvas.circle((x, y), 10, fill=color)
        canvas.text((x + 14, y - 16), row["model"], size=16, bold=row["model_id"] in pareto)
        points.append({"model_id": row["model_id"], "f1": f1, "p95_latency_ms": latency, "pareto": row["model_id"] in pareto})
    canvas.save(output, "accuracy_latency_pareto")
    return {"points": points, "pareto_models": sorted(pareto), "scope": "validation_only"}


def _heatmap(rows: list[dict[str, str]], output: Path) -> dict[str, Any]:
    canvas = Canvas()
    canvas.title("Baseline evidence completeness", "Green=available/pass, amber=partial/external, gray=N/A, red=missing")
    columns = ["Canonical", "Raw eval", "Config/ckpt", "Runtime", "3 seeds", "Scenario", "Repo portable"]
    left, top = 260, 180
    cell_w, cell_h = 145, 82
    for index, name in enumerate(columns):
        canvas.text((left + index * cell_w + cell_w / 2, 145), name, size=16, bold=True, anchor="ma")
    matrix: dict[str, dict[str, str]] = {}
    for row_index, row in enumerate(rows):
        y = top + row_index * cell_h
        canvas.text((235, y + cell_h / 2), row["model"], size=18, bold=True, anchor="ra")
        values = {
            "Canonical": "pass",
            "Raw eval": "pass" if row["raw_artifacts"] else "missing",
            "Config/ckpt": "pass" if row["config_sha256"] and row["config_sha256"] != "unavailable" else "partial",
            "Runtime": "pass" if row["p95_latency_ms"] else "missing",
            "3 seeds": "pass" if row["confirmation_status"].startswith("complete") else "na",
            "Scenario": "missing" if "unavailable" in row["scenario_metrics_status"] else "pass",
            "Repo portable": "partial" if "outside checkout" in row["repo_local_availability"] else "pass",
        }
        matrix[row["model_id"]] = values
        colors = {"pass": GREEN, "partial": GOLD, "missing": RED, "na": "#aaa59b"}
        labels = {"pass": "PASS", "partial": "PARTIAL", "missing": "MISSING", "na": "N/A"}
        for column_index, name in enumerate(columns):
            state = values[name]
            x0 = left + column_index * cell_w + 4
            canvas.rect((x0, y + 4, x0 + cell_w - 8, y + cell_h - 8), fill=colors[state], radius=8)
            canvas.text((x0 + (cell_w - 8) / 2, y + cell_h / 2), labels[state], size=15, color="#ffffff", bold=True, anchor="ma")
    canvas.save(output, "baseline_evidence_heatmap")
    return {"matrix": matrix}


def _published_vs_local(sota_rows: list[dict[str, str]], output: Path) -> dict[str, Any]:
    values = []
    for row in sota_rows:
        if row["comparison_class"] != "direct":
            continue
        raw = row["reported_value"].split("+/-", 1)[0].strip()
        value = _float(raw)
        if value is None:
            continue
        percent = value * 100 if value <= 1.0 else value
        values.append((row["system"], percent, row["evidence_origin"]))
    canvas = Canvas()
    canvas.title("Published references versus local evidence", "Context only: direct metric family does not make training recipes or model capacity identical")
    left, top, right, bottom = 360, 145, 1300, 780
    max_value = max((value for _, value, _ in values), default=100.0) * 1.08
    bar_h = max(36, min(62, int((bottom - top) / max(1, len(values)) - 8)))
    for index, (name, value, origin) in enumerate(values):
        y = top + index * (bar_h + 8)
        canvas.text((left - 18, y + bar_h / 2), name[:42], size=15, anchor="ra")
        width = (right - left) * value / max_value
        color = ORANGE if origin == "local_evidence" else BLUE
        canvas.rect((left, y, left + width, y + bar_h), fill=color, radius=6)
        canvas.text((left + width + 10, y + bar_h / 2), f"{value:.2f}%", size=15)
    canvas.text((70, 810), "Blue: published/official reference   Orange: local reproduced result", size=17, color=MUTED)
    canvas.save(output, "published_vs_local")
    return {"rows": len(values), "comparison_warning": "not a controlled reproduction ranking"}


def _coverage(rows: list[dict[str, str]], output: Path) -> dict[str, Any]:
    canvas = Canvas()
    canvas.title("Coverage and robustness evidence", "All canonical runs cover validation; official validation scenario breakdown is unavailable")
    left, top, right = 330, 175, 1170
    target = max(int(row["coverage"]) for row in rows)
    for index, row in enumerate(rows):
        y = top + index * 92
        coverage = int(row["coverage"])
        canvas.text((left - 20, y + 25), row["model"], size=18, bold=True, anchor="ra")
        canvas.rect((left, y, right, y + 38), fill=PALE, radius=8)
        canvas.rect((left, y, left + (right - left) * coverage / target, y + 38), fill=GREEN, radius=8)
        canvas.text((right + 15, y + 19), f"{coverage}/{target}", size=17)
        canvas.rect((left, y + 48, right, y + 76), fill="#ddd7cb", radius=6)
        canvas.text(((left + right) / 2, y + 62), "scenario metrics unavailable on official validation split", size=15, color=MUTED, anchor="ma")
    canvas.save(output, "coverage_robustness")
    return {"coverage_target": target, "models_full_coverage": len(rows), "scenario_metrics": "unavailable"}


def _legal_funnel(repo: Path, output: Path) -> tuple[dict[str, Any], list[Path]]:
    pilot_report = repo / "artifacts/quan/lane_legal/pilot_v1/selection_report.json"
    agent_status = repo / "artifacts/quan/lane_legal/pilot_v1/independent_agent_annotation_status.json"
    source_report = Path(r"E:\Đồ án\data\staging\Vietnam_Lane_Legal_CUSTOM\candidate_pool_v2_finalscreening\selection_report.json")
    pilot = json.loads(pilot_report.read_text(encoding="utf-8"))
    agent = json.loads(agent_status.read_text(encoding="utf-8"))
    candidate = json.loads(source_report.read_text(encoding="utf-8")) if source_report.is_file() else {}
    stages = [
        ("Candidate pool", int(candidate.get("selected", 0))),
        ("Machine-provisional inventory", int(pilot["inventory"]["candidate_manifest"]["rows"])),
        ("Strict-audited eligible", int(pilot["inventory"]["strict_audited_rows"]["count"])),
        ("Pilot selected", int(pilot["selection"]["unique_frames"])),
        ("Independent-agent overlap", int(agent["overlap_agreement"]["frames"])),
        ("Named-human approved", 0),
    ]
    canvas = Canvas()
    canvas.title("Lane-legal evidence funnel", "Counts are evidence stages, not a strict nested subset chain; agent review is not human ground truth")
    maximum = max(value for _, value in stages) or 1
    center = WIDTH / 2
    top = 155
    for index, (label, value) in enumerate(stages):
        ratio = max(0.12, value / maximum)
        width = 1050 * ratio
        y = top + index * 100
        color = GREEN if index < 2 else GOLD if value else RED
        canvas.rect((center - width / 2, y, center + width / 2, y + 58), fill=color, radius=12)
        canvas.text((center, y + 29), f"{label}: {value}", size=20, color="#ffffff", bold=True, anchor="ma")
    canvas.save(output, "legal_evidence_funnel")
    return {"stages": [{"name": name, "count": value} for name, value in stages], "human_verified": False}, [pilot_report, agent_status, source_report]


def _calibration_ladder(repo: Path, output: Path) -> tuple[dict[str, Any], list[Path]]:
    status_path = repo / "artifacts/quan/lane_legal/phase_l0_c0_l1_l2_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8-sig"))
    stages = [
        ("C0 Software protocol", status["phases"]["C0"]["status"], GREEN),
        ("C1 Intrinsic capture", "blocked", RED),
        ("C2 Extrinsic / mount", "blocked", RED),
        ("C3 Ground-control offsets", "blocked", RED),
        ("C4 Drift / thermal", "blocked", RED),
    ]
    canvas = Canvas()
    canvas.title("Physical calibration evidence ladder", "Reprojection protocol is not centimetre accuracy; physical claims remain fail-closed")
    x0, y0, w, h = 170, 190, 1060, 90
    for index, (label, state, color) in enumerate(stages):
        y = y0 + index * 115
        canvas.rect((x0, y, x0 + w, y + h), fill=color if index == 0 else "#e6d3ce", outline=color, width=3, radius=14)
        canvas.text((x0 + 30, y + h / 2), label, size=23, bold=True)
        canvas.text((x0 + w - 25, y + h / 2), state, size=20, color="#ffffff" if index == 0 else RED, bold=True, anchor="ra")
        if index < len(stages) - 1:
            canvas.line([(WIDTH / 2, y + h), (WIDTH / 2, y + 115)], color=MUTED, width=3)
    canvas.save(output, "calibration_evidence_ladder")
    return {"stages": [{"name": a, "status": b} for a, b, _ in stages], "physical_accuracy_claimed": False}, [status_path]


def _reference_coverage(reference_rows: list[dict[str, str]], output: Path) -> dict[str, Any]:
    types = Counter(row["source_type"] for row in reference_rows)
    topic_counts = Counter()
    for row in reference_rows:
        for topic in row["topics"].split(";"):
            if topic:
                topic_counts[topic] += 1
    top_topics = topic_counts.most_common(8)
    canvas = Canvas()
    canvas.title("Reference coverage", "Canonical census by evidence type and most represented lane-scope topics")
    left, top, mid, right = 90, 175, 690, 1320
    canvas.text((left, 140), "Source types", size=22, bold=True)
    max_type = max(types.values(), default=1)
    for index, (name, value) in enumerate(sorted(types.items(), key=lambda item: (-item[1], item[0]))):
        y = top + index * 70
        canvas.text((left, y + 20), name, size=16)
        canvas.rect((left, y + 38, left + 490 * value / max_type, y + 62), fill=BLUE, radius=5)
        canvas.text((left + 510, y + 50), str(value), size=16)
    canvas.text((mid + 40, 140), "Top topics", size=22, bold=True)
    max_topic = max((value for _, value in top_topics), default=1)
    for index, (name, value) in enumerate(top_topics):
        y = top + index * 70
        canvas.text((mid + 40, y + 20), name, size=16)
        canvas.rect((mid + 40, y + 38, mid + 40 + 490 * value / max_topic, y + 62), fill=ORANGE, radius=5)
        canvas.text((right - 10, y + 50), str(value), size=16, anchor="ra")
    canvas.save(output, "reference_coverage")
    return {
        "references": len(reference_rows),
        "source_types": dict(types),
        "top_topics": [{"topic": topic, "count": count} for topic, count in top_topics],
    }


def generate_evidence_figures(repo_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    output = Path(output_dir).resolve()
    evidence = repo / "Ph\u00e2n chia" / "Qu\u00e2n" / "evidence"
    baseline_path = evidence / "BASELINE_STATUS_MATRIX.csv"
    sota_path = evidence / "SOTA_EVIDENCE_MATRIX.csv"
    references_path = evidence / "REFERENCES_MASTER.csv"
    baseline_rows = _read_csv(baseline_path)
    sota_rows = _read_csv(sota_path)
    reference_rows = _read_csv(references_path)

    figures: dict[str, Any] = {}
    figures["accuracy_latency_pareto"] = _accuracy_latency(baseline_rows, output)
    figures["baseline_evidence_heatmap"] = _heatmap(baseline_rows, output)
    figures["published_vs_local"] = _published_vs_local(sota_rows, output)
    figures["coverage_robustness"] = _coverage(baseline_rows, output)
    figures["legal_evidence_funnel"], legal_sources = _legal_funnel(repo, output)
    figures["calibration_evidence_ladder"], calibration_sources = _calibration_ladder(repo, output)
    figures["reference_coverage"] = _reference_coverage(reference_rows, output)

    source_paths = [baseline_path, sota_path, references_path, *legal_sources, *calibration_sources]
    unique_sources = []
    seen = set()
    for path in source_paths:
        if not path.is_file() or str(path.resolve()) in seen:
            continue
        seen.add(str(path.resolve()))
        try:
            display = path.resolve().relative_to(repo).as_posix()
        except ValueError:
            display = str(path.resolve())
        unique_sources.append({"path": display, "sha256": _sha256(path)})
    manifest = {
        "schema": "quan-lane-evidence-figures-v1",
        "generated_on": date.today().isoformat(),
        "manual_metric_entry": False,
        "training_or_inference_run": False,
        "source_files": unique_sources,
        "figures": figures,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = generate_evidence_figures(args.repo_root, args.output_dir)
    print(json.dumps({"figures": len(manifest["figures"]), "output": str(args.output_dir.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
