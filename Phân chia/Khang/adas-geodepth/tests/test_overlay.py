import numpy as np

from geodepth.viz.overlay import LEVEL_BGR, draw_frame


def _track():
    return {"frame_id": "0000_000001", "detections": [
        {"track_id": "3", "label": "car", "broad_class": "car", "bbox_xyxy_px": [100, 100, 200, 180],
         "vehicle_type": {"label": "tall", "confidence": 0.9, "model_id": "m"}},
        {"track_id": "4", "label": "person", "broad_class": "person", "bbox_xyxy_px": [400, 90, 430, 170], "vehicle_type": None}]}


def _lane():
    return {"status": "ok", "lanes": [{"ego_side": "ego_left", "points_px": [[300, 370], [350, 250]]},
                                      {"ego_side": "ego_right", "points_px": [[700, 370], [650, 250]]}]}


def test_draws_box_colour_by_level_and_lane():
    img = np.zeros((375, 1242, 3), np.uint8)
    risk = {"3": {"temporal": {"range_m": 12.3, "sigma_m": 0.8}, "fused": {"range_longitudinal_m": 12.0},
                  "ttc": {"ttc_seconds": 1.2}, "risk": {"level": "warning"}}}
    out = draw_frame(img, _track(), _lane(), risk)
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert tuple(out[140, 100]) == LEVEL_BGR["warning"]  # left edge of the warning box
    assert img.sum() == 0  # input not modified


def test_missing_risk_and_lane_do_not_crash():
    img = np.zeros((375, 1242, 3), np.uint8)
    out = draw_frame(img, _track(), None, {})
    assert tuple(out[140, 100]) == LEVEL_BGR[None]


def test_label_boxes_do_not_overlap():
    from geodepth.viz.overlay import place_labels

    wanted = [(100, 50, 200, 16), (150, 52, 200, 16), (160, 49, 150, 16)]  # x, y_bottom, w, h
    placed = place_labels(wanted, image_h=375)
    rects = [(x, y - h, x + w, y) for (x, _, w, h), y in zip(wanted, placed)]
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
    assert all(16 <= y <= 375 for y in placed)
