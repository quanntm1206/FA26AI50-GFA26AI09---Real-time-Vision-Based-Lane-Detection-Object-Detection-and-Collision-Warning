import hashlib
import json
import math
from pathlib import Path

from adas_baselines.depth.ttc import TTC_METHODS, classify_warning


ROOT = Path(__file__).resolve().parents[2]
V1_CONFIG_PATH = ROOT / "configs" / "depth" / "fly_looming.yaml"
V2_CONFIG_PATH = ROOT / "configs" / "depth" / "fly_looming_v2.yaml"
V1_CONFIG_SHA256 = "ecf52ff3a240b1465bdcdad4f3296257f76e6a3ad0b94d6fed2f80aa2d0b8a3c"


def load_v2_config() -> dict:
    return json.loads(V2_CONFIG_PATH.read_text(encoding="utf-8"))


def expand_declared_scenarios(config: dict, split_name: str) -> list[dict]:
    synthetic = config["synthetic_v2"]
    expansion = synthetic["scenario_expansion"]
    split = synthetic["splits"][split_name]
    motion_by_role = {item["role"]: item for item in split["camera_motion_sets"]}
    scenarios: list[dict] = []
    ordinal = 0

    for case_id in expansion["case_order"]:
        case = expansion["case_definitions"][case_id]
        for case_index in range(case["scenario_count"]):
            scenario = {
                "id": expansion["sequence_id_template"].format(
                    split=split_name,
                    case=case_id,
                    scenario_index=case_index,
                ),
                "ordinal": ordinal,
                "case": case_id,
                "response_class": case["response_class"],
                "trajectory": dict(case["trajectory"]),
            }
            for dimension in case["applicable_dimensions"]:
                values = split[dimension]
                scenario[dimension] = values[case_index % len(values)]

            texture_selector = case["texture_selector"]
            scenario["texture_id"] = (
                split["texture_ids"][case_index % len(split["texture_ids"])]
                if texture_selector == "split_texture_ids"
                else texture_selector
            )
            scenario["camera_motion"] = motion_by_role[case["camera_motion_role"]]

            trajectory = scenario["trajectory"]
            if trajectory["type"] == "dual_constant_approach":
                base_speed = scenario[trajectory["base_speed_dimension"]]
                scenario["slow_closing_speed_mps"] = base_speed * trajectory["slow_speed_ratio"]
                scenario["fast_closing_speed_mps"] = base_speed * trajectory["fast_speed_ratio"]
            elif trajectory["type"] == "constant_recession":
                scenario["receding_speed_mps"] = scenario[trajectory["speed_dimension"]]
            elif trajectory["type"] == "approach_then_recession":
                approach_speed = scenario[trajectory["approach_speed_dimension"]]
                scenario["receding_speed_mps"] = approach_speed * trajectory["receding_speed_ratio"]
            elif trajectory["type"] == "global_brightness_cycle":
                scenario["brightness_multipliers"] = split[trajectory["multiplier_dimension"]]

            scenarios.append(scenario)
            ordinal += 1
    return scenarios


def test_v2_identity_confidence_model_and_v1_lineage_are_locked() -> None:
    config = load_v2_config()

    assert config["schema"] == "fly_looming_experiment"
    assert config["schema_version"] == 2
    assert config["protocol_version"] == 2
    assert config["frozen"] is True
    assert config["status"] == "experimental"
    assert config["confidence_model"] == {
        "id": "residual_directional_v2",
        "legacy_replay_id": "legacy_v1",
        "inputs": [
            "residual_expansion",
            "directional_dominance",
            "population_support",
        ],
        "forbidden_direct_term": "1_minus_surround_population_vote",
    }
    assert config["lineage"] == {
        "baseline_protocol_version": 1,
        "baseline_outcome": "reject",
        "baseline_config_path": "configs/depth/fly_looming.yaml",
        "baseline_config_sha256": V1_CONFIG_SHA256,
        "baseline_artifacts": [
            "artifacts/depth/looming/fly_looming_synthetic_dev_final_r3_20260928/final_summary.json",
            "artifacts/depth/looming/fly_looming_synthetic_val_final_r3_20260928/final_summary.json",
        ],
    }


def test_v2_development_grid_and_selection_policy_are_exact() -> None:
    config = load_v2_config()

    assert config["development_grid"] == {
        "receptive_field_radii_normalized": [0.04, 0.08, 0.12],
        "gf_decay_seconds": [0.15, 0.30, 0.60],
        "persistence_frames": [2, 3, 5],
        "warning_score_thresholds": [0.08, 0.12, 0.18, 0.25, 0.35],
        "minimum_confidence_thresholds": [0.15, 0.30, 0.50],
    }
    assert config["persistence_policy"] == {
        "window_frames": 5,
        "minimum_fusion_positive_frames": 3,
        "research_only_non_fusible_values": [2],
        "fusible_values": [3, 5],
    }
    assert config["selection_policy"] == {
        "fit_split": "dev",
        "freeze_before_split": "val",
        "validation_evaluations": 1,
        "validation_refit_allowed": False,
        "zero_recall_candidate_fusible": False,
        "ranking": [
            "highest_event_recall_under_false_warning_cap",
            "highest_warning_lead_frames",
            "lowest_p95_latency_ms",
        ],
        "composite_score_allowed": False,
    }


def test_v2_synthetic_protocol_is_physical_and_dev_val_are_disjoint() -> None:
    synthetic = load_v2_config()["synthetic_v2"]

    assert synthetic["frames_per_sequence"] == 24
    assert synthetic["fps"] == 15
    assert synthetic["generator"] == "physical_pinhole_projection_from_distance_and_ttc"
    assert synthetic["projection"] == {
        "model": "pinhole",
        "focal_length_px": 160.0,
        "principal_point_px": [100.0, 75.0],
        "projected_width_formula": "focal_length_px*object_width_m/distance_m",
    }
    assert synthetic["event_onset"] == {
        "source": "synthetic_ground_truth_ttc",
        "ttc_seconds_at_or_below": 3.0,
        "numeric_ttc_promotion_evidence": False,
    }
    expansion = synthetic["scenario_expansion"]
    assert expansion["policy"] == "per_case_indexed_cycle"
    assert expansion["sequence_id_template"] == "{split}:{case}:{scenario_index:02d}"
    assert expansion["deterministic_sequence_count_per_split"] == 26
    assert expansion["case_order"] == [
        "approaching_square",
        "approaching_circle",
        "textured_approach",
        "textureless_approach",
        "two_objects_approaching_different_speeds",
        "receding_object",
        "lateral_translation",
        "camera_rotation_and_shake",
        "global_brightness_flicker",
        "approach_then_recession",
    ]
    assert expansion["randomness"] == "split_seed_plus_sequence_ordinal"
    assert set(expansion["case_definitions"]) == set(expansion["case_order"])
    assert expansion["case_definitions"]["textureless_approach"]["texture_selector"] == (
        "__textureless_uniform__"
    )
    assert expansion["case_definitions"]["textured_approach"]["texture_selector"] == (
        "split_texture_ids"
    )
    assert expansion["case_definitions"]["camera_rotation_and_shake"][
        "camera_motion_role"
    ] == "rotation_shake"
    assert expansion["case_definitions"]["two_objects_approaching_different_speeds"][
        "trajectory"
    ] == {
        "type": "dual_constant_approach",
        "base_speed_dimension": "closing_speed_mps",
        "slow_speed_ratio": 0.5,
        "fast_speed_ratio": 1.0,
        "event_object": "fast",
    }
    assert expansion["case_definitions"]["approach_then_recession"]["trajectory"] == {
        "type": "approach_then_recession",
        "approach_speed_dimension": "closing_speed_mps",
        "reversal_frame": 12,
        "receding_speed_ratio": 1.0,
    }
    assert expansion["case_definitions"]["receding_object"]["trajectory"] == {
        "type": "constant_recession",
        "speed_dimension": "closing_speed_mps",
    }
    assert expansion["case_definitions"]["lateral_translation"]["trajectory"] == {
        "type": "constant_lateral_translation",
        "speed_dimension": "lateral_speed_px_per_frame",
        "depth_change_m": 0.0,
    }
    assert expansion["case_definitions"]["global_brightness_flicker"]["trajectory"] == {
        "type": "global_brightness_cycle",
        "multiplier_dimension": "brightness_multipliers",
        "object_motion": "none",
    }

    dev = synthetic["splits"]["dev"]
    val = synthetic["splits"]["val"]
    assert dev == {
        "seed": 17,
        "initial_distance_m": [18.0, 24.0, 30.0],
        "closing_speed_mps": [4.5, 6.0, 7.5],
        "object_width_m": [1.8, 2.2, 2.0],
        "lateral_speed_px_per_frame": [1.5, 2.0, 2.5],
        "brightness_multipliers": [0.70, 1.30, 1.0],
        "texture_ids": ["dev_checker_8px", "dev_noise_seed_17"],
        "camera_motion_sets": [
            {
                "id": "dev_static",
                "role": "static",
                "rotation_degrees_per_frame": 0.0,
                "shake_amplitude_px": 0.0,
            },
            {
                "id": "dev_rotation_shake",
                "role": "rotation_shake",
                "rotation_degrees_per_frame": 0.35,
                "shake_amplitude_px": 1.0,
            },
        ],
    }
    assert val == {
        "seed": 29,
        "initial_distance_m": [20.0, 26.0, 32.0],
        "closing_speed_mps": [5.0, 6.2, 7.6],
        "object_width_m": [1.9, 2.3, 2.1],
        "lateral_speed_px_per_frame": [1.75, 2.25, 2.75],
        "brightness_multipliers": [0.65, 1.35, 1.0],
        "texture_ids": ["val_checker_11px", "val_noise_seed_29"],
        "camera_motion_sets": [
            {
                "id": "val_static",
                "role": "static",
                "rotation_degrees_per_frame": 0.0,
                "shake_amplitude_px": 0.0,
            },
            {
                "id": "val_rotation_shake",
                "role": "rotation_shake",
                "rotation_degrees_per_frame": 0.50,
                "shake_amplitude_px": 1.5,
            },
        ],
    }
    assert dev["seed"] != val["seed"]
    for field in ("initial_distance_m", "closing_speed_mps", "object_width_m"):
        assert set(dev[field]).isdisjoint(val[field])
    assert set(dev["texture_ids"]).isdisjoint(val["texture_ids"])
    assert {item["id"] for item in dev["camera_motion_sets"]}.isdisjoint(
        item["id"] for item in val["camera_motion_sets"]
    )


def test_v2_declared_operating_domain_is_observable_at_200x150() -> None:
    synthetic = load_v2_config()["synthetic_v2"]

    assert synthetic["operating_domain"] == {
        "input_resolution": [200, 150],
        "minimum_projected_width_px_frame0": 10.0,
        "minimum_projected_width_px_at_event_onset": 14.0,
        "event_ttc_seconds": 3.0,
        "detector_warmup_frames": 1,
        "minimum_pre_onset_frames_after_warmup": 3,
        "constant_approach_event_required_within_sequence": True,
        "approach_then_recession": {
            "event_onset_required": False,
            "minimum_projected_growth_px_before_reversal": 2.0,
            "post_reversal_warning_allowed": False,
        },
    }


def test_v2_scenario_expansion_generates_locked_case_semantics() -> None:
    config = load_v2_config()
    synthetic = config["synthetic_v2"]

    for split_name in ("dev", "val"):
        split = synthetic["splits"][split_name]
        scenarios = expand_declared_scenarios(config, split_name)
        assert len(scenarios) == synthetic["scenario_expansion"][
            "deterministic_sequence_count_per_split"
        ]
        assert len({item["id"] for item in scenarios}) == len(scenarios)
        assert [item["ordinal"] for item in scenarios] == list(range(len(scenarios)))

        textureless = [item for item in scenarios if item["case"] == "textureless_approach"]
        assert {item["texture_id"] for item in textureless} == {"__textureless_uniform__"}
        textured = [
            item
            for item in scenarios
            if item["case"] in {"textured_approach", "two_objects_approaching_different_speeds"}
        ]
        assert {item["texture_id"] for item in textured} <= set(split["texture_ids"])

        rotation = [item for item in scenarios if item["case"] == "camera_rotation_and_shake"]
        assert all(item["camera_motion"]["role"] == "rotation_shake" for item in rotation)
        assert all(item["camera_motion"]["rotation_degrees_per_frame"] > 0 for item in rotation)
        non_rotation = [item for item in scenarios if item["case"] != "camera_rotation_and_shake"]
        assert all(item["camera_motion"]["role"] == "static" for item in non_rotation)

        dual = [
            item
            for item in scenarios
            if item["case"] == "two_objects_approaching_different_speeds"
        ]
        assert all(item["slow_closing_speed_mps"] > 0 for item in dual)
        assert all(
            item["fast_closing_speed_mps"] == 2 * item["slow_closing_speed_mps"]
            for item in dual
        )

        reversal = [item for item in scenarios if item["case"] == "approach_then_recession"]
        assert all(item["trajectory"]["reversal_frame"] == 12 for item in reversal)
        assert all(item["receding_speed_mps"] == item["closing_speed_mps"] for item in reversal)
        receding = [item for item in scenarios if item["case"] == "receding_object"]
        assert all(item["receding_speed_mps"] == item["closing_speed_mps"] for item in receding)
        lateral = [item for item in scenarios if item["case"] == "lateral_translation"]
        assert {item["lateral_speed_px_per_frame"] for item in lateral} == set(
            split["lateral_speed_px_per_frame"]
        )
        flicker = [item for item in scenarios if item["case"] == "global_brightness_flicker"]
        assert flicker[0]["brightness_multipliers"] == split["brightness_multipliers"]


def test_v2_generated_approach_scenarios_meet_observability_and_onset_gates() -> None:
    config = load_v2_config()
    synthetic = config["synthetic_v2"]
    projection = synthetic["projection"]
    domain = synthetic["operating_domain"]
    fps = synthetic["fps"]
    frame_count = synthetic["frames_per_sequence"]

    for split_name in ("dev", "val"):
        scenarios = expand_declared_scenarios(config, split_name)
        constant_approaches = [
            item
            for item in scenarios
            if item["trajectory"]["type"] in {"constant_approach", "dual_constant_approach"}
        ]
        assert constant_approaches
        for scenario in constant_approaches:
            initial_distance = scenario["initial_distance_m"]
            object_width = scenario["object_width_m"]
            speed = (
                scenario["fast_closing_speed_mps"]
                if scenario["trajectory"]["type"] == "dual_constant_approach"
                else scenario["closing_speed_mps"]
            )
            initial_projected_width = (
                projection["focal_length_px"] * object_width / initial_distance
            )
            assert initial_projected_width >= domain["minimum_projected_width_px_frame0"]

            onset_time = initial_distance / speed - domain["event_ttc_seconds"]
            onset_frame = math.ceil(onset_time * fps - 1e-12)
            assert domain["detector_warmup_frames"] + domain[
                "minimum_pre_onset_frames_after_warmup"
            ] <= onset_frame < frame_count
            onset_distance = initial_distance - speed * onset_frame / fps
            onset_projected_width = projection["focal_length_px"] * object_width / onset_distance
            assert onset_projected_width >= domain["minimum_projected_width_px_at_event_onset"]

        transition_cases = [
            item for item in scenarios if item["trajectory"]["type"] == "approach_then_recession"
        ]
        for scenario in transition_cases:
            reversal_frame = scenario["trajectory"]["reversal_frame"]
            initial_width = (
                projection["focal_length_px"]
                * scenario["object_width_m"]
                / scenario["initial_distance_m"]
            )
            reversal_distance = scenario["initial_distance_m"] - (
                scenario["closing_speed_mps"] * reversal_frame / fps
            )
            reversal_width = (
                projection["focal_length_px"] * scenario["object_width_m"] / reversal_distance
            )
            assert initial_width >= domain["minimum_projected_width_px_frame0"]
            assert reversal_width - initial_width >= domain["approach_then_recession"][
                "minimum_projected_growth_px_before_reversal"
            ]


def test_v2_diagnostics_and_validation_gates_are_complete() -> None:
    config = load_v2_config()

    assert config["diagnostics"] == [
        "interior_expansion",
        "interior_contraction",
        "surround_expansion",
        "surround_contraction",
        "residual_expansion",
        "raw_residual_expansion",
        "normalized_drive",
        "normalized_gf_drive",
        "population_support",
        "directional_confidence",
        "gf_accumulator",
        "score_threshold_passed",
        "confidence_threshold_passed",
        "persistence_threshold_passed",
    ]
    assert config["diagnostic_aliases"] == {
        "normalized_gf_drive": "normalized_drive",
        "raw_residual_expansion": "pre_normalization_residual_expansion",
    }
    assert config["validation_gates"] == {
        "approaching_sequence_detection_rate_min": 1.0,
        "control_warning_count_max": 0,
        "post_recession_warning_count_max": 0,
        "post_warmup_coverage_min": 1.0,
        "worst_case_warning_lead_frames_min": 1,
        "median_warning_lead_frames_min": 3,
        "b0_warning_suppression_count_max": 0,
        "detector_total_p95_ms_per_frame_max": 10.0,
        "peak_incremental_rss_mb_max": 100,
        "repeat_median_drift_max_relative": 0.10,
        "failure_conclusion": "reject",
        "pass_conclusion": "qualitative_only",
    }


def test_v2_real_data_and_quantitative_claim_policy_fail_closed() -> None:
    config = load_v2_config()

    assert config["split_policy"] == {
        "allowed": ["dev", "val"],
        "rejected": ["test", "sealed_test"],
    }
    assert config["real_data_stress_test"] == {
        "prerequisite": "frozen_synthetic_validation_passed",
        "integration": {
            "splits": ["dev", "val"],
            "variant": "B1_global_raw_cue",
            "forward_warning_without_ego_path_allowed": False,
            "outputs": [
                "coverage",
                "score_distributions",
                "temporal_stability",
                "frame_domain_results",
            ],
        },
        "ccd": {
            "split": "val",
            "expected_video_count": 720,
            "claim_scope": "global_cue_event_detection_only",
            "metric_ttc_ground_truth": False,
            "outputs": ["event_recall", "false_alarms", "lead_time"],
        },
        "B2_B3_required_evidence": [
            "bbox",
            "track_id",
            "fresh",
            "association_stable",
            "in_ego_path",
            "B0_warning",
        ],
        "B2_B3_missing_required_association_evidence": "incomplete",
    }
    assert config["quantitative_ttc_gate"] == {
        "phase": "F1B",
        "status": "incomplete",
        "requires_timestamped_metric_ground_truth": True,
        "registered_in_ttc_methods": False,
        "writes_ttc_seconds": False,
    }


def test_v2_artifact_contract_is_versioned_and_complete() -> None:
    artifacts = load_v2_config()["artifacts"]

    assert artifacts == {
        "root": "artifacts/depth/looming_v2",
        "run_entries": [
            "config.json",
            "data_manifest.json",
            "predictions.jsonl",
            "metrics.json",
            "ablations.json",
            "runtime.json",
            "diagnostic_distributions.json",
            "failure_cases/",
            "final_summary.json",
        ],
        "comparison_entries": [
            "v1_v2_comparison.json",
            "v1_v2_comparison.md",
        ],
        "diagnostic_distribution_schema": {
            "groupings": ["per_frame", "per_sequence", "response_class"],
            "response_classes": ["approaching", "control"],
            "signals": [
                "interior_score",
                "surround_score",
                "looming_score",
                "confidence",
            ],
            "summary_statistics": ["count", "min", "max", "mean", "p50", "p95"],
            "raw_per_frame_required": True,
        },
        "comparison_metrics": [
            "event_recall",
            "false_warnings",
            "warning_lead_frames",
            "coverage",
            "score_confidence_distributions",
            "latency",
        ],
        "required_provenance_fields": [
            "protocol_version",
            "confidence_model",
            "v1_baseline_config_sha256",
            "v1_baseline_artifacts",
        ],
    }


def test_v2_runtime_protocol_is_locked_to_detector_only_desktop_measurement() -> None:
    assert load_v2_config()["runtime_protocol"] == {
        "scope": "detector_only",
        "processes": 1,
        "batch_size": 1,
        "warmup_frames": 50,
        "measured_frames": 1000,
        "repeats": 3,
        "input_resolution": [200, 150],
        "reports": [
            "mean_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
            "fps",
            "peak_incremental_rss_mb",
            "repeat_median_drift_relative",
        ],
    }


def test_v1_config_bytes_and_locked_ttc_contract_remain_unchanged() -> None:
    assert hashlib.sha256(V1_CONFIG_PATH.read_bytes()).hexdigest() == V1_CONFIG_SHA256
    assert TTC_METHODS == (
        "finite_difference",
        "linear_regression",
        "theil_sen",
        "kalman_constant_velocity",
    )
    assert "looming_time_to_contact_experimental" not in TTC_METHODS

    assert classify_warning(distance_m=20.0, ttc_seconds=1.5, in_ego_path=True) == "warning"
    assert classify_warning(distance_m=20.0, ttc_seconds=1.500001, in_ego_path=True) == "caution"
    assert classify_warning(distance_m=20.0, ttc_seconds=3.0, in_ego_path=True) == "caution"
    assert classify_warning(distance_m=20.0, ttc_seconds=3.000001, in_ego_path=True) == "safe"
    assert classify_warning(distance_m=20.0, ttc_seconds=None, in_ego_path=True) == "safe"
    assert classify_warning(distance_m=3.0, ttc_seconds=None, in_ego_path=True) == "warning"
    assert classify_warning(distance_m=1.0, ttc_seconds=0.1, in_ego_path=False) == "safe"
