"""Notebook dashboard helpers for UFLD training and official CULane evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from html import escape
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Mapping, Sequence

from .culane import parse_culane_evaluator_output


CULANE_SCENARIOS = (
    "normal",
    "crowd",
    "highlight",
    "shadow",
    "no_line",
    "arrow",
    "curve",
    "crossroad",
    "night",
)

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_PROGRESS_RE = re.compile(
    r"(?P<percent>\d+)%\|.*\|\s*(?P<batch>\d+)/(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[^<\]]+)<(?P<eta>[^,\]]+),\s*(?P<rate>[^,\]]+)"
    r"(?:,\s*(?P<metrics>.*))?\]"
)
_METRIC_RE = re.compile(r"(?P<name>[A-Za-z][A-Za-z0-9_]*)=(?P<value>-?[0-9]+(?:\.[0-9]+)?)")
_CHECKPOINT_RE = re.compile(r"ep(?P<epoch>\d{3})\.pth$")


@dataclass(frozen=True, slots=True)
class TrainingProgress:
    epoch: int
    total_epochs: int
    percent: int
    batch: int
    total_batches: int
    eta: str
    rate: str
    metrics: Mapping[str, float] = field(default_factory=dict)
    learning_rate: float | None = None


class UFLDProgressParser:
    """Turn UFLD/tqdm lines into stable epoch-aware progress records."""

    def __init__(self, *, start_epoch: int, total_epochs: int) -> None:
        if start_epoch < 1 or total_epochs < start_epoch:
            raise ValueError("invalid epoch range")
        self.epoch = start_epoch
        self.total_epochs = total_epochs
        self._previous_batch: int | None = None
        self._previous_total: int | None = None

    def feed(self, line: str) -> TrainingProgress | None:
        clean = _ANSI_RE.sub("", line).strip()
        match = _PROGRESS_RE.search(clean)
        if not match:
            return None

        batch = int(match.group("batch"))
        total = int(match.group("total"))
        if (
            self._previous_batch is not None
            and self._previous_total is not None
            and batch < self._previous_batch
            and self._previous_batch >= self._previous_total - 1
            and self.epoch < self.total_epochs
        ):
            self.epoch += 1

        metric_text = match.group("metrics") or ""
        metrics = {
            item.group("name"): float(item.group("value"))
            for item in _METRIC_RE.finditer(metric_text)
        }
        self._previous_batch = batch
        self._previous_total = total
        return TrainingProgress(
            epoch=self.epoch,
            total_epochs=self.total_epochs,
            percent=int(match.group("percent")),
            batch=batch,
            total_batches=total,
            eta=match.group("eta").strip(),
            rate=match.group("rate").strip(),
            metrics=metrics,
            learning_rate=_ufld_learning_rate(self.epoch, batch, total),
        )


def _ufld_learning_rate(epoch: int, batch: int, batches_per_epoch: int) -> float:
    base = 0.1
    global_step = (epoch - 1) * batches_per_epoch + max(batch - 1, 0)
    if global_step < 695:
        return base * global_step / 695
    if epoch - 1 >= 38:
        return base * 0.01
    if epoch - 1 >= 25:
        return base * 0.1
    return base


def checkpoint_epoch(path: Path) -> int:
    match = _CHECKPOINT_RE.fullmatch(path.name)
    if not match:
        raise ValueError(f"not a UFLD checkpoint name: {path.name}")
    return int(match.group("epoch")) + 1


def find_latest_checkpoint(run_root: str | Path) -> Path | None:
    root = Path(run_root)
    candidates: list[tuple[int, int, Path]] = []
    for path in root.glob("output/**/ep[0-9][0-9][0-9].pth"):
        match = _CHECKPOINT_RE.fullmatch(path.name)
        if match:
            candidates.append((int(match.group("epoch")), path.stat().st_mtime_ns, path))
    return None if not candidates else max(candidates, key=lambda item: (item[0], item[1], str(item[2])))[2]


def _percent(value: float | None) -> str:
    return "Pending official evaluation" if value is None else f"{value * 100:.2f}%"


def _metric(metrics: Mapping[str, float], name: str) -> str:
    value = metrics.get(name)
    return "--" if value is None else f"{value:.3f}"


def _gpu_text(gpu_memory: tuple[int, int] | None) -> str:
    if gpu_memory is None:
        return "Unavailable"
    used, total = gpu_memory
    return f"{used:,} / {total:,} MB"


def _report_value(report: Mapping[str, object] | None, name: str) -> float | None:
    if not report:
        return None
    overall = report.get("overall")
    if not isinstance(overall, Mapping):
        return None
    value = overall.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def render_dashboard_html(
    progress: TrainingProgress,
    *,
    gpu_memory: tuple[int, int] | None = None,
    report: Mapping[str, object] | None = None,
    run_id: str = "ufld",
    recent_events: Sequence[str] = (),
) -> str:
    """Render the live dashboard without presenting proxy metrics as official results."""
    width = max(0, min(progress.percent, 100))
    f1 = _report_value(report, "f1")
    precision = _report_value(report, "precision")
    recall = _report_value(report, "recall")
    events = "".join(f"<li>{escape(item)}</li>" for item in recent_events[-4:])
    return f"""
<div style="font-family:'Aptos Display','Trebuchet MS',sans-serif;max-width:980px;color:#17212b">
  <div style="background:#0b3d2e;color:white;padding:16px 20px;border-radius:12px 12px 0 0">
    <div style="font-size:12px;opacity:.78;text-transform:uppercase;letter-spacing:.08em">UFLD-R18 / CULane / {escape(run_id)}</div>
    <div style="font-size:22px;font-weight:700;margin-top:4px">Epoch {progress.epoch:02d}/{progress.total_epochs} &nbsp; {progress.percent}% &nbsp; {progress.batch}/{progress.total_batches}</div>
    <div style="height:9px;background:#315f52;border-radius:8px;margin:12px 0 8px"><div style="width:{width}%;height:9px;background:#f4c95d;border-radius:8px"></div></div>
    <div style="font-size:13px">ETA {escape(progress.eta)} &nbsp; | &nbsp; {escape(progress.rate)} &nbsp; | &nbsp; LR {progress.learning_rate or 0:.3e}</div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;background:#f5f2e9;padding:16px 20px">
    <div style="background:white;padding:14px;border-radius:10px">
      <div style="font-weight:700;margin-bottom:9px">Training diagnostics</div>
      <table style="width:100%;border-collapse:collapse;font-size:13px">
        <tr><td>Loss (lower is better)</td><td style="text-align:right;font-weight:700">{_metric(progress.metrics, 'loss')}</td></tr>
        <tr><td>Top-1</td><td style="text-align:right">{_metric(progress.metrics, 'top1')}</td></tr>
        <tr><td>Top-2</td><td style="text-align:right">{_metric(progress.metrics, 'top2')}</td></tr>
        <tr><td>Top-3</td><td style="text-align:right">{_metric(progress.metrics, 'top3')}</td></tr>
        <tr><td>Aux mIoU</td><td style="text-align:right">{_metric(progress.metrics, 'iou')}</td></tr>
        <tr><td>GPU memory used</td><td style="text-align:right">{_gpu_text(gpu_memory)}</td></tr>
      </table>
    </div>
    <div style="background:white;padding:14px;border-radius:10px">
      <div style="font-weight:700;margin-bottom:9px">Report metrics (priority order)</div>
      <table style="width:100%;border-collapse:collapse;font-size:13px">
        <tr><td>1. Overall F1</td><td style="text-align:right;font-weight:700">{_percent(f1)}</td></tr>
        <tr><td>2. Precision</td><td style="text-align:right">{_percent(precision)}</td></tr>
        <tr><td>3. Recall</td><td style="text-align:right">{_percent(recall)}</td></tr>
        <tr><td>4. p95 latency</td><td style="text-align:right">Pending runtime benchmark</td></tr>
        <tr><td>5. FPS</td><td style="text-align:right">Pending runtime benchmark</td></tr>
        <tr><td>6. Peak VRAM</td><td style="text-align:right">Pending runtime benchmark</td></tr>
      </table>
    </div>
  </div>
  <div style="background:#ece7d8;padding:10px 20px;border-radius:0 0 12px 12px;font-size:12px">
    Official CULane values remain pending until the evaluator runs. Live Aux mIoU is not CULane F1.
    <ul style="margin:6px 0 0 18px">{events}</ul>
  </div>
</div>
"""


def sample_gpu_memory() -> tuple[int, int] | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        used, total = completed.stdout.splitlines()[0].split(",")
        return int(used.strip()), int(total.strip())
    except (FileNotFoundError, IndexError, ValueError, subprocess.SubprocessError):
        return None


def _display_handle(html: str):
    try:
        from IPython.display import HTML, display

        return display(HTML(html), display_id=True)
    except (ImportError, RuntimeError):
        print(re.sub(r"<[^>]+>", " ", html))
        return None


def _update_handle(handle, html: str) -> None:
    if handle is None:
        return
    from IPython.display import HTML

    handle.update(HTML(html))


def run_training_dashboard(
    command: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    start_epoch: int,
    total_epochs: int,
    run_id: str,
) -> int:
    """Stream a training process into one updating notebook dashboard."""
    parser = UFLDProgressParser(start_epoch=start_epoch, total_epochs=total_epochs)
    progress = TrainingProgress(start_epoch, total_epochs, 0, 0, 0, "--", "--")
    events: deque[str] = deque(maxlen=4)
    gpu = sample_gpu_memory()
    handle = _display_handle(render_dashboard_html(progress, gpu_memory=gpu, run_id=run_id))
    process = subprocess.Popen(
        list(command),
        cwd=Path(cwd),
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=os.name == "posix",
    )
    assert process.stdout is not None
    last_render = 0.0
    last_gpu_sample = 0.0
    try:
        for raw_line in process.stdout:
            line = raw_line.rstrip("\r\n")
            parsed = parser.feed(line)
            now = time.monotonic()
            if parsed is not None:
                progress = parsed
            elif line.strip() and "%|" not in line:
                events.append(_ANSI_RE.sub("", line.strip())[-180:])
            if now - last_gpu_sample >= 10:
                gpu = sample_gpu_memory()
                last_gpu_sample = now
            if parsed is not None and now - last_render >= 0.25:
                _update_handle(
                    handle,
                    render_dashboard_html(
                        progress,
                        gpu_memory=gpu,
                        run_id=run_id,
                        recent_events=tuple(events),
                    ),
                )
                last_render = now
    except KeyboardInterrupt:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGINT)
        else:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.kill()
            process.wait()
        raise
    return_code = process.wait()
    status = "Training completed" if return_code == 0 else f"Training stopped (exit code {return_code})"
    events.append(status)
    _update_handle(
        handle,
        render_dashboard_html(
            progress,
            gpu_memory=sample_gpu_memory(),
            run_id=run_id,
            recent_events=tuple(events),
        ),
    )
    return return_code


def parse_culane_evaluation(output_dir: str | Path) -> dict[str, object]:
    """Parse scenario files and derive aggregate P/R/F1 from official TP/FP/FN."""
    root = Path(output_dir)
    scenario_results: dict[str, dict[str, float | int | None]] = {}
    total_tp = total_fp = total_fn = 0
    for index, scenario in enumerate(CULANE_SCENARIOS):
        files = sorted(root.glob(f"**/out{index}_*.txt"))
        if not files:
            raise FileNotFoundError(f"missing official evaluator output for {scenario} under {root}")
        parsed = parse_culane_evaluator_output(files[-1].read_text(encoding="utf-8", errors="replace"))
        tp = parsed.true_positives or 0
        fp = parsed.false_positives or 0
        fn = parsed.false_negatives or 0
        total_tp += tp
        total_fp += fp
        total_fn += fn
        scenario_results[scenario] = {
            "f1": None if scenario == "crossroad" else parsed.f_measure,
            "precision": parsed.precision,
            "recall": parsed.recall,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "overall": {
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
        "scenarios": scenario_results,
    }


def write_culane_report(report: Mapping[str, object], output_dir: str | Path) -> tuple[Path, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "summary.json"
    csv_path = root / "summary.csv"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    scenarios = report.get("scenarios", {})
    overall = report.get("overall", {})
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("scope", "f1", "precision", "recall", "tp", "fp", "fn"))
        writer.writeheader()
        if isinstance(overall, Mapping):
            writer.writerow({"scope": "overall", **overall})
        if isinstance(scenarios, Mapping):
            for name in CULANE_SCENARIOS:
                value = scenarios.get(name)
                if isinstance(value, Mapping):
                    writer.writerow({"scope": name, **value})
    return json_path, csv_path


def render_official_report_html(
    report: Mapping[str, object], *, checkpoint: str | Path, artifact_dir: str | Path
) -> str:
    overall = report["overall"]
    scenarios = report["scenarios"]
    assert isinstance(overall, Mapping) and isinstance(scenarios, Mapping)
    rows = []
    for scenario in CULANE_SCENARIOS:
        values = scenarios[scenario]
        assert isinstance(values, Mapping)
        if scenario == "crossroad":
            score = f"FP: {int(values['fp'])}"
        else:
            score = _percent(float(values["f1"]) if values.get("f1") is not None else None)
        scenario_precision = values.get("precision")
        scenario_recall = values.get("recall")
        precision_text = (
            "--"
            if scenario == "crossroad"
            else _percent(float(scenario_precision) if scenario_precision is not None else None)
        )
        recall_text = (
            "--"
            if scenario == "crossroad"
            else _percent(float(scenario_recall) if scenario_recall is not None else None)
        )
        rows.append(
            f"<tr><td>{escape(scenario)}</td><td style='text-align:right'>{score}</td>"
            f"<td style='text-align:right'>{precision_text}</td>"
            f"<td style='text-align:right'>{recall_text}</td></tr>"
        )
    return f"""
<div style="font-family:'Aptos Display','Trebuchet MS',sans-serif;max-width:820px;border:1px solid #d8d2c1;border-radius:12px;overflow:hidden">
  <div style="background:#0b3d2e;color:white;padding:16px 20px"><b>Official CULane evaluation</b><br><span style="font-size:12px">IoU threshold 0.50 / lane width 30 px</span></div>
  <div style="padding:16px 20px;background:#fff">
    <table style="width:100%;font-size:14px"><tr><td>1. Overall F1</td><td style="text-align:right;font-weight:700">{_percent(float(overall['f1']))}</td></tr><tr><td>2. Precision</td><td style="text-align:right">{_percent(float(overall['precision']))}</td></tr><tr><td>3. Recall</td><td style="text-align:right">{_percent(float(overall['recall']))}</td></tr><tr><td>4. p95 latency</td><td style="text-align:right">Pending dedicated runtime benchmark</td></tr><tr><td>5. FPS</td><td style="text-align:right">Pending dedicated runtime benchmark</td></tr><tr><td>6. Peak VRAM</td><td style="text-align:right">Pending dedicated runtime benchmark</td></tr></table>
    <h4 style="margin-bottom:4px">Scenario robustness</h4><table style="width:100%;font-size:13px"><thead><tr><th style="text-align:left">Scenario</th><th>F1 / Crossroad FP</th><th>Precision</th><th>Recall</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
    <p style="font-size:12px;color:#566;margin-bottom:0">Checkpoint: {escape(str(checkpoint))}<br>Artifacts: {escape(str(artifact_dir))}</p>
  </div>
</div>
"""


def run_official_evaluation(
    command: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    output_dir: str | Path,
    checkpoint: str | Path,
) -> dict[str, object]:
    """Run the official evaluator, retain its log, and render a notebook summary."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    handle = _display_handle(
        "<div style=\"font-family:'Aptos Display','Trebuchet MS',sans-serif;padding:14px;background:#f5f2e9;"
        "border-left:5px solid #0b3d2e\">Running official CULane evaluation...</div>"
    )
    process = subprocess.Popen(
        list(command),
        cwd=Path(cwd),
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=os.name == "posix",
    )
    assert process.stdout is not None
    log_path = root / "evaluation.log"
    with log_path.open("w", encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"official CULane evaluation failed with exit code {return_code}; see {log_path}")
    report = parse_culane_evaluation(root)
    write_culane_report(report, root)
    _update_handle(handle, render_official_report_html(report, checkpoint=checkpoint, artifact_dir=root))
    return report
