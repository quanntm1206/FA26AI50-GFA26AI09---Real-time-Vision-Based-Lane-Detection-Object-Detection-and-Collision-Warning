# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/culane.py
"""Parsers and a subprocess wrapper for the official CULane evaluator.

LOCKED FOR FAIR COMPARISON: do not redefine official splits, scenario names, or
metric interpretation inside one experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import Iterator, Sequence


CULANE_OFFICIAL_TEST_SPLITS = {
    "normal": Path("list/test_split/test0_normal.txt"),
    "crowd": Path("list/test_split/test1_crowd.txt"),
    "highlight": Path("list/test_split/test2_hlight.txt"),
    "shadow": Path("list/test_split/test3_shadow.txt"),
    "no_line": Path("list/test_split/test4_noline.txt"),
    "arrow": Path("list/test_split/test5_arrow.txt"),
    "curve": Path("list/test_split/test6_curve.txt"),
    "crossroad": Path("list/test_split/test7_cross.txt"),
    "night": Path("list/test_split/test8_night.txt"),
}


class CULaneParseError(ValueError):
    """Raised when an official CULane text artifact has an invalid shape."""


@dataclass(frozen=True, slots=True)
class CULaneSample:
    image_path: Path
    segmentation_path: Path | None = None
    lane_presence: tuple[int, ...] = ()


def _dataset_path(value: str, dataset_root: Path | None) -> Path:
    relative = Path(value.lstrip("/\\"))
    return relative if dataset_root is None else dataset_root / relative


@dataclass(frozen=True, slots=True)
class CULaneManifest(Sequence[CULaneSample]):
    samples: tuple[CULaneSample, ...]
    source: Path
    dataset_root: Path | None = None

    @classmethod
    def from_official_list(cls, path: str | Path, *, dataset_root: str | Path | None = None) -> "CULaneManifest":
        source = Path(path)
        root = None if dataset_root is None else Path(dataset_root)
        samples: list[CULaneSample] = []
        for line_number, raw_line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) == 1:
                samples.append(CULaneSample(_dataset_path(fields[0], root)))
                continue
            if len(fields) != 6:
                raise CULaneParseError(
                    f"{source}:{line_number}: expected image, label, and exactly four lane flags"
                )
            try:
                flags = tuple(int(value) for value in fields[2:])
            except ValueError as exc:
                raise CULaneParseError(f"{source}:{line_number}: lane flags must be integers") from exc
            if not flags or any(flag not in (0, 1) for flag in flags):
                raise CULaneParseError(f"{source}:{line_number}: lane flags must be 0 or 1")
            samples.append(
                CULaneSample(
                    image_path=_dataset_path(fields[0], root),
                    segmentation_path=_dataset_path(fields[1], root),
                    lane_presence=flags,
                )
            )
        return cls(tuple(samples), source=source, dataset_root=root)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]

    def __iter__(self) -> Iterator[CULaneSample]:
        return iter(self.samples)


@dataclass(frozen=True, slots=True)
class CULaneEvaluatorResult:
    precision: float | None
    recall: float | None
    f_measure: float | None
    true_positives: int | None
    false_positives: int | None
    false_negatives: int | None
    raw_output: str

    def to_dict(self) -> dict[str, float | int | str | None]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f_measure": self.f_measure,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "raw_output": self.raw_output,
        }


def _float_metric(text: str, labels: str) -> float | None:
    match = re.search(rf"(?:{labels})\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?", text, re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    return value / 100 if match.group(2) else value


def _count_metric(text: str, label: str) -> int | None:
    match = re.search(rf"\b{label}\s*[:=]\s*(\d+)\b", text, re.IGNORECASE)
    return None if not match else int(match.group(1))


def parse_culane_evaluator_output(text: str) -> CULaneEvaluatorResult:
    """Extract values printed by the official evaluator without deriving substitutes."""
    result = CULaneEvaluatorResult(
        precision=_float_metric(text, "precision"),
        recall=_float_metric(text, "recall"),
        f_measure=_float_metric(text, r"F(?:-?measure|1(?:[-_ ]?score)?)"),
        true_positives=_count_metric(text, "tp"),
        false_positives=_count_metric(text, "fp"),
        false_negatives=_count_metric(text, "fn"),
        raw_output=text,
    )
    for name, value in (
        ("precision", result.precision),
        ("recall", result.recall),
        ("f_measure", result.f_measure),
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            raise CULaneParseError(f"{name} must be between 0 and 1")
    if all(
        value is None
        for value in (
            result.precision,
            result.recall,
            result.f_measure,
            result.true_positives,
            result.false_positives,
            result.false_negatives,
        )
    ):
        raise CULaneParseError("text does not contain recognized official CULane evaluator fields")
    return result


@dataclass(frozen=True, slots=True)
class CULaneEvaluationReport:
    """Per-scenario official outputs plus an optional official aggregate."""

    scenarios: dict[str, CULaneEvaluatorResult]
    aggregate: CULaneEvaluatorResult | None = None

    @classmethod
    def from_outputs(cls, outputs: dict[str, str]) -> "CULaneEvaluationReport":
        if not outputs:
            raise CULaneParseError("at least one official CULane evaluator output is required")
        unknown = set(outputs) - set(CULANE_OFFICIAL_TEST_SPLITS) - {"aggregate"}
        if unknown:
            raise CULaneParseError(f"unknown CULane scenario names: {', '.join(sorted(unknown))}")
        aggregate_text = outputs.get("aggregate")
        scenarios = {
            name: parse_culane_evaluator_output(text)
            for name, text in outputs.items()
            if name != "aggregate"
        }
        return cls(
            scenarios=scenarios,
            aggregate=None if aggregate_text is None else parse_culane_evaluator_output(aggregate_text),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "scenarios": {name: result.to_dict() for name, result in self.scenarios.items()},
            "aggregate": None if self.aggregate is None else self.aggregate.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CULaneOfficialEvaluator:
    executable: Path
    command: tuple[str, ...]
    working_directory: Path | None = None

    def build_command(self, **paths: str | Path) -> list[str]:
        values = {name: str(Path(value).resolve()) for name, value in paths.items()}
        values["executable"] = str(self.executable.resolve())
        try:
            return [part.format_map(values) for part in self.command]
        except KeyError as exc:
            raise ValueError(f"missing evaluator command value: {exc.args[0]}") from exc

    def run(self, **paths: str | Path) -> CULaneEvaluatorResult:
        if not self.executable.is_file():
            raise FileNotFoundError(f"CULane evaluator executable not found: {self.executable}")
        completed = subprocess.run(
            self.build_command(**paths),
            cwd=self.working_directory,
            check=True,
            capture_output=True,
            text=True,
        )
        return parse_culane_evaluator_output(completed.stdout + completed.stderr)
