"""Shared live dashboard for LaneATT and CLRNet training notebooks."""

from __future__ import annotations

from collections import deque
from html import escape
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Mapping, Protocol, Sequence

from .training_dashboard import (
    TrainingProgress,
    _display_handle,
    _update_handle,
    sample_gpu_memory,
)


_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TQDM_RE = re.compile(
    r"(?P<percent>\d+)%\|.*\|\s*(?P<batch>\d+)/(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[^<\]]+)<(?P<eta>[^,\]]+),\s*(?P<rate>[^,\]]+)"
    r"(?:,\s*(?P<metrics>.*))?\]"
)
_KEY_VALUE_RE = re.compile(r"(?P<name>[A-Za-z][A-Za-z0-9_]*)[=:]\s*(?P<value>-?[0-9]+(?:\.[0-9]+)?)")
_CLRNET_RE = re.compile(
    r"epoch:\s*(?P<epoch>\d+)\s+step:\s*(?P<step>\d+)\s+lr:\s*(?P<lr>[0-9.eE+-]+)\s+"
    r"(?P<losses>.*?)\s+data:\s*(?P<data>[0-9.]+)\s+batch:\s*(?P<batch_time>[0-9.]+)\s+"
    r"eta:\s*(?P<eta>\S+)"
)
_F1_RE = re.compile(r"(?:metric:\s*|['\"]F1['\"]\s*:\s*)(?P<f1>0(?:\.\d+)?|1(?:\.0+)?)", re.IGNORECASE)
_LANEATT_CHECKPOINT_RE = re.compile(r"model_(?P<epoch>\d+)\.pt$")
_CLRNET_CHECKPOINT_RE = re.compile(r"(?P<epoch>\d+)\.pth$")


class ProgressParser(Protocol):
    def feed(self, line: str) -> TrainingProgress | None: ...


class LaneATTProgressParser:
    """Parse LaneATT's inner tqdm bar and infer epochs from batch rollovers."""

    def __init__(self, *, start_epoch: int, total_epochs: int) -> None:
        self.epoch = start_epoch
        self.total_epochs = total_epochs
        self._previous_batch: int | None = None
        self._previous_total: int | None = None

    def feed(self, line: str) -> TrainingProgress | None:
        match = _TQDM_RE.search(_ANSI_RE.sub("", line))
        if not match:
            return None
        metrics = {
            item.group("name"): float(item.group("value"))
            for item in _KEY_VALUE_RE.finditer(match.group("metrics") or "")
        }
        if "loss" not in metrics:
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
        learning_rate = metrics.pop("lr", None)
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
            learning_rate=learning_rate,
        )


class CLRNetProgressParser:
    """Parse CLRNet recorder lines into epoch-local progress."""

    def __init__(self, *, total_epochs: int, steps_per_epoch: int) -> None:
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch

    def feed(self, line: str) -> TrainingProgress | None:
        match = _CLRNET_RE.search(_ANSI_RE.sub("", line))
        if not match:
            return None
        epoch = int(match.group("epoch")) + 1
        step = int(match.group("step"))
        batch = ((max(step, 1) - 1) % self.steps_per_epoch) + 1
        metrics = {
            item.group("name"): float(item.group("value"))
            for item in _KEY_VALUE_RE.finditer(match.group("losses"))
        }
        batch_time = float(match.group("batch_time"))
        rate = "--" if batch_time <= 0 else f"{1 / batch_time:.2f}it/s"
        return TrainingProgress(
            epoch=epoch,
            total_epochs=self.total_epochs,
            percent=min(100, round(100 * batch / self.steps_per_epoch)),
            batch=batch,
            total_batches=self.steps_per_epoch,
            eta=match.group("eta"),
            rate=rate,
            metrics=metrics,
            learning_rate=float(match.group("lr")),
        )


def find_latest_model_checkpoint(run_root: str | Path, model: str) -> Path | None:
    root = Path(run_root)
    if model == "laneatt":
        pattern = "output/experiments/*/models/model_*.pt"
        regex = _LANEATT_CHECKPOINT_RE
    elif model == "clrnet":
        pattern = "output/**/ckpt/*.pth"
        regex = _CLRNET_CHECKPOINT_RE
    else:
        raise ValueError(f"unsupported lane model: {model}")
    candidates: list[tuple[int, int, Path]] = []
    for path in root.glob(pattern):
        match = regex.fullmatch(path.name)
        if match:
            candidates.append((int(match.group("epoch")), path.stat().st_mtime_ns, path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1], str(item[2])))[2]


def completed_epoch(checkpoint: str | Path, model: str) -> int:
    path = Path(checkpoint)
    regex = _LANEATT_CHECKPOINT_RE if model == "laneatt" else _CLRNET_CHECKPOINT_RE
    match = regex.fullmatch(path.name)
    if not match:
        raise ValueError(f"invalid {model} checkpoint name: {path.name}")
    epoch = int(match.group("epoch"))
    return epoch if model == "laneatt" else epoch + 1


def _metric_rows(metrics: Mapping[str, float]) -> str:
    preferred = (
        "loss",
        "cls_loss",
        "reg_loss",
        "iou_loss",
        "reg_xytl_loss",
        "seg_loss",
        "batch_positives",
        "stage_0_acc",
        "stage_1_acc",
        "stage_2_acc",
    )
    rows = []
    for name in preferred:
        if name in metrics:
            label = name.replace("_", " ").title()
            rows.append(f"<tr><td>{escape(label)}</td><td style='text-align:right'>{metrics[name]:.4f}</td></tr>")
    return "".join(rows) or "<tr><td>Waiting for first training log...</td><td></td></tr>"


def render_lane_model_dashboard_html(
    progress: TrainingProgress,
    *,
    model: str,
    run_id: str,
    gpu_memory: tuple[int, int] | None = None,
    latest_f1: float | None = None,
    recent_events: Sequence[str] = (),
) -> str:
    titles = {"laneatt": "LaneATT-R18", "clrnet": "CLRNet-R18"}
    title = titles.get(model, model)
    used = "Unavailable" if gpu_memory is None else f"{gpu_memory[0]:,} / {gpu_memory[1]:,} MB"
    lr = "--" if progress.learning_rate is None else f"{progress.learning_rate:.3e}"
    evaluator = "Pending evaluator output" if latest_f1 is None else f"{latest_f1 * 100:.2f}%"
    events = "".join(f"<li>{escape(item)}</li>" for item in recent_events[-4:])
    return f"""
<div style="font-family:'Aptos Display','Trebuchet MS',sans-serif;max-width:980px;color:#17212b">
  <div style="background:#173f5f;color:white;padding:16px 20px;border-radius:12px 12px 0 0">
    <div style="font-size:12px;opacity:.8;text-transform:uppercase;letter-spacing:.08em">{escape(title)} / CULane / {escape(run_id)}</div>
    <div style="font-size:22px;font-weight:700;margin-top:4px">Epoch {progress.epoch:02d}/{progress.total_epochs} &nbsp; {progress.percent}% &nbsp; {progress.batch}/{progress.total_batches}</div>
    <div style="height:9px;background:#416984;border-radius:8px;margin:12px 0 8px"><div style="width:{max(0, min(progress.percent, 100))}%;height:9px;background:#f6d55c;border-radius:8px"></div></div>
    <div style="font-size:13px">ETA {escape(progress.eta)} &nbsp; | &nbsp; {escape(progress.rate)} &nbsp; | &nbsp; LR {lr}</div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;background:#eef3f6;padding:16px 20px">
    <div style="background:white;padding:14px;border-radius:10px"><b>Training diagnostics</b><table style="width:100%;margin-top:8px;font-size:13px">{_metric_rows(progress.metrics)}<tr><td>GPU memory used</td><td style="text-align:right">{used}</td></tr></table></div>
    <div style="background:white;padding:14px;border-radius:10px"><b>Research metrics</b><table style="width:100%;margin-top:8px;font-size:13px"><tr><td>Latest upstream evaluator F1</td><td style="text-align:right">{evaluator}</td></tr><tr><td>Official CULane F1</td><td style="text-align:right">Pending shared official evaluation</td></tr><tr><td>Scenario robustness</td><td style="text-align:right">Pending shared official evaluation</td></tr><tr><td>p95 latency / FPS / VRAM</td><td style="text-align:right">Pending runtime benchmark</td></tr></table></div>
  </div>
  <div style="background:#dce7ed;padding:10px 20px;border-radius:0 0 12px 12px;font-size:12px">Training/evaluator output is diagnostic until the shared official evaluation is run.<ul style="margin:6px 0 0 18px">{events}</ul></div>
</div>
"""


def run_lane_model_dashboard(
    command: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    parser: ProgressParser,
    model: str,
    run_id: str,
    start_epoch: int,
    total_epochs: int,
) -> int:
    """Run one lane model and update a compact notebook dashboard."""
    progress = TrainingProgress(start_epoch, total_epochs, 0, 0, 0, "--", "--")
    events: deque[str] = deque(maxlen=4)
    gpu = sample_gpu_memory()
    latest_f1: float | None = None
    handle = _display_handle(
        render_lane_model_dashboard_html(progress, model=model, run_id=run_id, gpu_memory=gpu)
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
    last_render = last_gpu = 0.0
    try:
        for raw_line in process.stdout:
            clean = _ANSI_RE.sub("", raw_line.rstrip("\r\n"))
            parsed = parser.feed(clean)
            metric_match = _F1_RE.search(clean)
            if metric_match:
                latest_f1 = float(metric_match.group("f1"))
            if parsed is not None:
                progress = parsed
            elif clean.strip() and "%|" not in clean:
                events.append(clean.strip()[-180:])
            now = time.monotonic()
            if now - last_gpu >= 10:
                gpu = sample_gpu_memory()
                last_gpu = now
            if (parsed is not None or metric_match) and now - last_render >= 0.25:
                _update_handle(
                    handle,
                    render_lane_model_dashboard_html(
                        progress,
                        model=model,
                        run_id=run_id,
                        gpu_memory=gpu,
                        latest_f1=latest_f1,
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
    events.append("Training completed" if return_code == 0 else f"Training stopped (exit code {return_code})")
    _update_handle(
        handle,
        render_lane_model_dashboard_html(
            progress,
            model=model,
            run_id=run_id,
            gpu_memory=sample_gpu_memory(),
            latest_f1=latest_f1,
            recent_events=tuple(events),
        ),
    )
    return return_code
