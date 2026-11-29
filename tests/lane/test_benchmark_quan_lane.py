from scripts import benchmark_quan_lane


def test_runtime_cli_locks_shared_protocol() -> None:
    args = benchmark_quan_lane.build_parser().parse_args(
        [
            "--model", "ufld",
            "--project-root", "project",
            "--data-root", "data",
            "--artifact-root", "artifacts",
            "--run-id", "ufld_screen_seed17",
            "--checkpoint", "checkpoint.pth",
        ]
    )

    assert args.frames == 200
    assert args.warmup_iterations == 20
    assert args.batch_size == 1


def test_runtime_cli_accepts_clrnet() -> None:
    args = benchmark_quan_lane.build_parser().parse_args(
        [
            "--model", "clrnet",
            "--project-root", "project",
            "--data-root", "data",
            "--artifact-root", "artifacts",
            "--run-id", "clrnet_confirm_seed29",
            "--checkpoint", "checkpoint.pth",
            "--config", "config.py",
        ]
    )

    assert args.model == "clrnet"


def test_evenly_spaced_indices_include_endpoints() -> None:
    assert benchmark_quan_lane.evenly_spaced_indices(10, 4) == [0, 3, 6, 9]


def test_target_gpu_scope_is_exact() -> None:
    assert benchmark_quan_lane.benchmark_scope("NVIDIA GeForce RTX 5060 Ti") == "final_rtx5060_ti"
    assert benchmark_quan_lane.benchmark_scope("NVIDIA GeForce RTX 4060") == "development_non_final_hardware"


def _runtime_report(median: float) -> dict:
    return {
        "batch_size": 1,
        "warmup_iterations": 20,
        "measured_iterations": 200,
        "disk_io_included": False,
        "total_ms": {"median": median, "p95": median * 1.2},
    }


def test_runtime_repeat_consolidation_warns_above_ten_percent() -> None:
    stable = benchmark_quan_lane.consolidate_runtime_reports(
        [_runtime_report(10.0), _runtime_report(10.8)]
    )
    unstable = benchmark_quan_lane.consolidate_runtime_reports(
        [_runtime_report(10.0), _runtime_report(11.1)]
    )

    assert stable["repeat_count"] == 2
    assert stable["stability_warning"] is False
    assert unstable["stability_warning"] is True
