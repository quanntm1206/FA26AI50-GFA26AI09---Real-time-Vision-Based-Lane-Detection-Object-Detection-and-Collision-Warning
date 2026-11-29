from scripts import analyze_quan_ego_path


def test_qu09_cli_locks_validation_protocol_defaults() -> None:
    args = analyze_quan_ego_path.build_parser().parse_args(
        [
            "--comparison-json",
            "comparison.json",
            "--output-root",
            "artifacts/qu09",
        ]
    )

    assert args.model_ids == ["clrnet-r18", "laneatt-r18"]
    assert args.required_seeds == [17, 29, 43]
    assert args.image_width == 1640
    assert args.image_height == 590
    assert args.reference_y_ratio == 0.95
    assert args.expected_count == 9675
