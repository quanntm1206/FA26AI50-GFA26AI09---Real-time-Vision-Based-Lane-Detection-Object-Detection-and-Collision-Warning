from scripts.audit_quan_wheel_visual_labels import confusion


def test_confusion_excludes_unknown_and_reports_coverage():
    rows = [
        {"visual_label": "crossed", "oracle": True},
        {"visual_label": "not_crossed", "oracle": False},
        {"visual_label": "unknown", "oracle": True},
        {"visual_label": "crossed", "oracle": None},
    ]
    result = confusion(rows)
    assert result["known_comparable"] == 2
    assert result["coverage"] == 0.5
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 0, 0, 1)
    assert result["unknown_visual"] == 1
