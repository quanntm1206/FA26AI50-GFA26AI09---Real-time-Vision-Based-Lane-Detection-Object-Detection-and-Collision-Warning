"""Discovery helpers for KITTI depth selection packages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True, slots=True)
class KittiDepthSample:
    sample_id: str
    image_path: str
    ground_truth_path: str


def _selection_sample_id(path: Path) -> str:
    actual = re.fullmatch(
        r"(.+_sync)_(?:image|groundtruth_depth)_(\d+)_image_(0[23])",
        path.stem,
    )
    if actual is not None:
        prefix, frame_id, camera_id = actual.groups()
        return f"{prefix}_{frame_id}_{camera_id}"
    return re.sub(r"_(?:image|groundtruth_depth)_(0[23])$", r"_\1", path.stem)


def _index_unique(paths: list[Path], kind: str) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in paths:
        sample_id = _selection_sample_id(path)
        if sample_id in indexed:
            raise ValueError(f"duplicate KITTI {kind} sample id: {sample_id}")
        indexed[sample_id] = path
    return indexed


def discover_kitti_selection(root: str | Path) -> tuple[KittiDepthSample, ...]:
    """Pair RGB and ground-truth PNG files without assuming an absolute data root."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"KITTI selection root does not exist: {base}")
    images = _index_unique(
        [path for path in base.rglob("*.png") if "image" in {part.lower() for part in path.parts}],
        "image",
    )
    depths = _index_unique(
        [path for path in base.rglob("*.png") if any("groundtruth" in part.lower() for part in path.parts)],
        "ground-truth",
    )
    missing_depth = sorted(set(images) - set(depths))
    missing_image = sorted(set(depths) - set(images))
    if missing_depth or missing_image:
        raise ValueError(
            f"unmatched KITTI samples: missing_depth={missing_depth}, missing_image={missing_image}"
        )
    common = sorted(set(images) & set(depths))
    if not common:
        raise ValueError("no paired KITTI RGB and ground-truth depth PNG files found")
    return tuple(
        KittiDepthSample(
            sample_id=sample_id,
            image_path=images[sample_id].relative_to(base).as_posix(),
            ground_truth_path=depths[sample_id].relative_to(base).as_posix(),
        )
        for sample_id in common
    )
