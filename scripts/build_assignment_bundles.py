"""Build self-contained per-member assignment bundles under Phan chia."""

from __future__ import annotations

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Phân chia"

COMMON_FILES = (
    ".gitignore",
    "pyproject.toml",
    "src/adas_baselines/__init__.py",
    "src/adas_baselines/adapters.py",
    "src/adas_baselines/artifacts.py",
    "src/adas_baselines/cli.py",
    "src/adas_baselines/contracts.py",
    "src/adas_baselines/manifests.py",
    "src/adas_baselines/metrics.py",
    "src/adas_baselines/notebook_smoke.py",
    "src/adas_baselines/pipeline.py",
    "src/adas_baselines/lane",
    "src/adas_baselines/detection",
    "src/adas_baselines/depth",
    "tests/test_adapters.py",
    "tests/test_artifacts.py",
    "tests/test_contracts.py",
    "tests/test_manifests_cli.py",
    "tests/test_notebook_smoke.py",
    "tests/test_pipeline.py",
    "tests/lane",
    "tests/detection",
    "tests/depth",
    "notebooks/00_contract_demo.ipynb",
    "notebooks/01_lane_baselines.ipynb",
    "notebooks/02_detection_baselines.ipynb",
    "notebooks/03_depth_ttc_baselines.ipynb",
    "configs/lane",
    "configs/detection",
    "configs/depth",
    "configs/carla",
    "docs/output-contract-v1.md",
    "envs/README.md",
    "envs/lane.yml",
    "envs/detection.yml",
    "envs/depth.yml",
    "envs/carla-windows.yml",
    "scripts/verify.ps1",
    "scripts/verify.sh",
)

BUNDLES = {
    "Triết": {
        "paths": (),
        "readme": "assignment_triet_detection.md",
    },
    "Quân": {
        "paths": (),
        "readme": "assignment_quan_lane.md",
    },
    "Khang": {
        "paths": (),
        "readme": "assignment_khang_depth.md",
    },
}


def copy_path(relative: str, destination: Path) -> None:
    source = ROOT / relative
    target = destination / relative
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    else:
        raise FileNotFoundError(source)


def build_bundles(output_root: Path = OUTPUT) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    template_root = ROOT / "docs" / "assignments"
    shutil.copy2(template_root / "group_integration_guide.md", output_root / "README.md")
    shutil.copy2(
        template_root / "integration_pipeline_selection_protocol.md",
        output_root / "integration_pipeline_selection_protocol.md",
    )
    for name, definition in BUNDLES.items():
        destination = output_root / name
        destination.mkdir(parents=True, exist_ok=True)
        for relative in COMMON_FILES + definition["paths"]:
            copy_path(relative, destination)
        shutil.copy2(template_root / definition["readme"], destination / "README.md")
        shutil.copy2(
            template_root / "integration_pipeline_selection_protocol.md",
            destination / "docs" / "integration_pipeline_selection_protocol.md",
        )
        (destination / "artifacts").mkdir(exist_ok=True)
        (destination / "artifacts" / ".gitkeep").touch()
        (destination / "external").mkdir(exist_ok=True)
        (destination / "external" / "README.md").write_text(
            "# Official repositories\n\nClone repository chính thức vào đây, ghi exact commit/tag, license, checkpoint SHA-256 và command đã kiểm chứng. Không dùng fork hoặc notebook bên thứ ba làm research evidence. Không commit upstream source/checkpoint vào bundle.\n",
            encoding="utf-8",
        )
        if name == "Triết":
            (destination / "manifests").mkdir(exist_ok=True)
            (destination / "manifests" / ".gitkeep").touch()
        print(f"built: {ascii(name)}")


def main() -> int:
    build_bundles()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
