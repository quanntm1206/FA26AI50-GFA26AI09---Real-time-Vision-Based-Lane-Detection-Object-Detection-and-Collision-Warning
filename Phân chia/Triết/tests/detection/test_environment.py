from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_detection_environment_covers_training_tracking_and_notebook_smoke() -> None:
    environment = (ROOT / "envs" / "detection.yml").read_text(encoding="utf-8")
    for dependency in (
        "numpy",
        "pillow",
        "pytorch",
        "torchvision",
        "pytorch-cuda",
        "ultralytics",
        "jupyter",
        "nbconvert",
        "pytest",
    ):
        assert dependency in environment
