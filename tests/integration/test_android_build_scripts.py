from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_windows_android_build_uses_ascii_subst_path_and_gradle_wrapper() -> None:
    script = (PROJECT_ROOT / "scripts/android_build.ps1").read_text(
        encoding="utf-8"
    )

    assert "subst.exe" in script
    assert "gradlew.bat" in script
    assert "testDebugUnitTest" in script
    assert "assembleDebug" in script
    assert "C:\\Users\\" not in script


def test_posix_android_build_uses_repo_wrapper() -> None:
    script = (PROJECT_ROOT / "scripts/android_build.sh").read_text(
        encoding="utf-8"
    )

    assert "./gradlew" in script
    assert "testDebugUnitTest" in script
    assert "assembleDebug" in script


def test_a73_camera_probe_is_fail_closed_and_does_not_require_calibration() -> None:
    script = (PROJECT_ROOT / "scripts/probe_a73_camera_contract.ps1").read_text(
        encoding="utf-8"
    )

    assert "Exactly one authorized adb device is required" in script
    assert "ADAS_CAMERA_CONTRACT" in script
    assert "extract_a73_camera_contract.py" in script
    assert "CalibrationProfile" not in script
