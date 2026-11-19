from pathlib import Path

from scripts import audit_quan_step_d


def test_android_suite_reader_requires_named_zero_failure_suites(tmp_path: Path) -> None:
    for class_name in audit_quan_step_d.REQUIRED_ANDROID_SUITES:
        (tmp_path / f"TEST-{class_name}.xml").write_text(
            f'<testsuite name="{class_name}" tests="1" failures="0" errors="0"></testsuite>',
            encoding="utf-8",
        )

    suites, passed = audit_quan_step_d.read_android_suites(tmp_path)

    assert passed is True
    assert set(suites) == set(audit_quan_step_d.REQUIRED_ANDROID_SUITES)

