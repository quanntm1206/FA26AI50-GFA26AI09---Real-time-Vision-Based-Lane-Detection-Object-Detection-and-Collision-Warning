import json
from pathlib import Path

from adas_baselines.depth.ttc import TTC_METHODS, classify_warning


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "depth" / "fly_looming.yaml"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_schema_input_and_development_grid_are_frozen() -> None:
    config = load_config()

    assert config["schema"] == "fly_looming_experiment"
    assert config["schema_version"] == 1
    assert config["frozen"] is True
    assert config["status"] == "experimental"
    assert config["input"] == {
        "width_px": 200,
        "height_px": 150,
        "channels": "luminance",
    }
    assert config["development_grid"] == {
        "receptive_field_radii_normalized": [0.04, 0.08, 0.12],
        "gf_decay_seconds": [0.15, 0.30, 0.60],
        "persistence_frames": [2, 3, 5],
        "warning_score_thresholds": [0.50, 0.65, 0.80],
        "minimum_confidence_thresholds": [0.50, 0.70],
    }
    assert config["selected_candidate"] == {
        "selection_status": "not_selected_until_dev_evaluation",
        "selection_split": "dev",
        "freeze_before_split": "val",
        "persistence": {
            "required_positive_frames": 3,
            "window_frames": 5,
        },
    }


def test_conservative_fusion_never_overrides_locked_ttc_safety() -> None:
    fusion = load_config()["fusion"]

    assert fusion["mode"] == "conservative"
    assert fusion["may_change_metric_ttc_thresholds"] is False
    assert fusion["metric_warning_and_looming_high"] == {
        "action": "keep_metric_warning",
        "confidence_effect": "boost_only",
    }
    assert fusion["metric_ttc_null_and_looming_high"] == {
        "action": "qualitative_rapid_approach_only",
        "show_ttc_seconds": False,
        "show_distance_m": False,
    }
    assert fusion["metric_warning_and_looming_low"] == {
        "action": "keep_warning_if_distance_or_emergency_gate_passes",
        "log_cue_disagreement": True,
    }
    assert fusion["looming_high_outside_ego_path"] == {
        "action": "no_forward_collision_warning"
    }
    assert fusion["invalid_camera_or_timestamp"] == {
        "output_state": "unknown",
        "reuse_stale_warning": False,
    }


def test_f0_cases_and_f1_ablations_are_locked() -> None:
    phases = load_config()["phases"]

    f0 = phases["F0"]
    assert f0["mode"] == "offline_only"
    assert [case["id"] for case in f0["synthetic_cases"]] == [
        "approaching_square",
        "approaching_circle",
        "receding_object",
        "lateral_motion",
        "camera_rotation_and_shake",
        "global_brightness_flicker",
        "textured_approach",
        "textureless_approach",
        "two_objects_approaching_different_speeds",
    ]
    assert f0["baselines"] == [
        "bbox_area_growth",
        "optical_flow_divergence",
        "raw_frame_difference",
    ]
    assert f0["baseline_input_resolution"] == {"width_px": 200, "height_px": 150}

    f1 = phases["F1"]
    assert f1["variants"] == [
        {"id": "B0", "ttc": True, "looming": "none", "fusion": "none"},
        {"id": "B1", "ttc": False, "looming": "global", "fusion": "none"},
        {
            "id": "B2",
            "ttc": False,
            "looming": "per_track_ego_path",
            "fusion": "none",
        },
        {
            "id": "B3",
            "ttc": True,
            "looming": "per_track_ego_path",
            "fusion": "conservative",
        },
    ]
    assert f1["split_protocol"] == {
        "tuning_split": "dev",
        "validation_split": "val",
        "validation_evaluations": 1,
        "validation_refit_allowed": False,
        "evaluator_allowed_splits": ["dev", "val"],
        "evaluator_rejected_splits": ["test", "sealed_test"],
    }


def test_f1b_promotion_gates_are_complete_and_frozen() -> None:
    f1b = load_config()["phases"]["F1B"]

    assert f1b["mapping_fit_split"] == "dev"
    assert f1b["evaluation_split"] == "val"
    assert f1b["refit_on_validation"] is False
    assert f1b["minimum_finite_ttc_events"] == 200
    assert f1b["minimum_sequences"] == 10
    assert f1b["required_scenario_coverage"] == {
        "road_geometry": ["straight", "curve"],
        "obstacle_motion": ["static", "moving"],
        "lighting": ["day", "night"],
        "camera_motion": ["rotation", "shake"],
    }
    assert f1b["accuracy_gate"] == {
        "primary": {
            "mae_relative_improvement_min": 0.05,
            "rmse_relative_improvement_min": 0.05,
            "comparison": "best_existing_ttc_method",
            "both_required": True,
        },
        "baseline_null_alternative": {
            "finite_ttc_on_baseline_null_min": 0.20,
            "mae_relative_degradation_max": 0.05,
        },
        "pass_logic": "primary_or_baseline_null_alternative",
    }
    assert f1b["safety_quality_gates"] == {
        "dangerous_event_recall_decrease_max_percentage_points": 1.0,
        "false_warning_relative_increase_max": 0.10,
        "coverage_min": 0.80,
        "subgroup_missed_danger_increase_max_percentage_points": 5.0,
        "calibration_reliability_report_required": True,
        "uncertainty_report_required": True,
        "abstention_report_required": True,
    }


def test_f1c_ablation_matrix_and_outputs_are_frozen() -> None:
    f1c = load_config()["phases"]["F1C"]

    assert f1c["comparator"] == "normal_gated_fusion"
    assert f1c["ablations"] == [
        "no_multiplicative_integration",
        "no_population_voting",
        "no_gf_temporal_accumulation",
        "no_local_surround_normalization",
        "emd_replaced_by_optical_flow_divergence",
        "global_vs_per_track",
        "fusion_without_ego_path_gate",
    ]
    assert f1c["each_ablation_reports"] == [
        "event_recall",
        "false_warnings",
        "lead_time",
        "coverage",
        "latency",
        "failure_cases",
    ]


def test_claims_are_qualitative_without_quantitative_timestamped_ground_truth() -> None:
    f1 = load_config()["phases"]["F1"]

    assert f1["claim_policy"] == {
        "quantitative_requires_timestamped_ground_truth": True,
        "without_quantitative_timestamped_ground_truth": "qualitative_only",
        "numeric_ttc_from_looming_allowed": False,
    }
    assert f1["datasets"]["carla"]["claim_scope"] == "quantitative"
    assert f1["datasets"]["carla"]["ground_truth"] == "timestamped_simulator_oracle"
    assert f1["datasets"]["kitti_tracking"]["claim_scope"] == "conditional"
    assert (
        f1["datasets"]["kitti_tracking"]["without_validated_timestamps"]
        == "qualitative_only"
    )
    assert f1["datasets"]["ccd"] == {
        "claim_scope": "qualitative_only",
        "metric_ttc_ground_truth": False,
    }
    assert (
        f1["datasets"]["integration_replay"]["without_timestamped_ground_truth"]
        == "qualitative_only"
    )


def test_safety_promotion_runtime_and_artifacts_are_locked() -> None:
    config = load_config()

    assert config["gates"]["safety"] == {
        "radial_expansion_must_exceed_translation_and_rotation": True,
        "brightness_flicker_warning_allowed": False,
        "invalid_input_output_state": "unknown",
        "stale_warning_reuse_allowed": False,
        "forward_warning_requires_ego_path": True,
        "unlicensed_source_copy_allowed": False,
    }
    assert config["gates"]["promotion"]["F0_requires_deterministic_tests"] is True
    assert config["gates"]["promotion"]["F1B_requires_all_gates"] is True
    assert config["gates"]["promotion"]["raw_per_sequence_results_required"] is True
    assert config["runtime"] == {
        "warmup_frames": 50,
        "measured_frames": 1000,
        "repeats": 3,
        "total_p95_ms_per_frame_max": 10.0,
        "peak_incremental_rss_mb_max": 100,
        "repeat_median_drift_max_relative": 0.10,
    }
    assert config["artifacts"] == [
        "config.json",
        "data_manifest.json",
        "predictions.jsonl",
        "metrics.json",
        "ablations.json",
        "runtime.json",
        "failure_cases/",
        "final_summary.json",
    ]


def test_sources_require_clean_room_reimplementation() -> None:
    sources = load_config()["sources"]

    assert sources["paper_url"] == "https://doi.org/10.1016/j.isci.2023.106337"
    assert sources["open_full_text_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC10073940/"
    assert sources["reference_repository_url"] == "https://github.com/zhaojunyu01/EMD-LPLC2-GF-model"
    assert sources["reference_repository_license_when_checked"] == "none_declared"
    assert sources["source_code_reuse_allowed"] is False
    assert "clean-room" in sources["implementation_note"].lower()


def test_looming_ttc_candidate_is_experimental_and_current_ttc_contract_is_unchanged() -> None:
    candidate = load_config()["ttc_method_candidate"]

    assert candidate == {
        "id": "looming_time_to_contact_experimental",
        "status": "experimental",
        "registered_in_ttc_methods": False,
        "writes_ttc_seconds": False,
    }
    assert candidate["id"] not in TTC_METHODS
    assert TTC_METHODS == (
        "finite_difference",
        "linear_regression",
        "theil_sen",
        "kalman_constant_velocity",
    )
    assert classify_warning(distance_m=20.0, ttc_seconds=1.5, in_ego_path=True) == "warning"
    assert classify_warning(distance_m=20.0, ttc_seconds=1.500001, in_ego_path=True) == "caution"
    assert classify_warning(distance_m=20.0, ttc_seconds=3.0, in_ego_path=True) == "caution"
    assert classify_warning(distance_m=20.0, ttc_seconds=3.000001, in_ego_path=True) == "safe"
    assert classify_warning(distance_m=20.0, ttc_seconds=None, in_ego_path=True) == "safe"
    assert classify_warning(distance_m=3.0, ttc_seconds=None, in_ego_path=True) == "warning"
    assert classify_warning(distance_m=1.0, ttc_seconds=0.1, in_ego_path=False) == "safe"
