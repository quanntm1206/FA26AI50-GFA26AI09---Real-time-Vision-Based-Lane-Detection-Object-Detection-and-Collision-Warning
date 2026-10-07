from geodepth.data.kitti_tracking import iou, match_frame, read_tracking_labels

LINE = "0 7 Car 0 0 -1.79 296.74 161.75 455.23 292.25 2.00 1.82 4.43 -4.55 1.65 11.79 -1.74\n"


def test_read_tracking_labels(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text(LINE + "0 -1 DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n"
                 "1 7 Car 0 0 -1.79 300 160 460 295 2.00 1.82 4.43 -4.55 1.65 11.20 -1.74\n")
    fr = read_tracking_labels(p)
    assert set(fr) == {0, 1} and fr[0][0]["track_id"] == "7" and fr[0][0]["gt_nearest_m"] < 11.79
    assert len(fr[0]) == 1


def test_iou_and_greedy_match():
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9
    gts = [{"bbox_xyxy": [0, 0, 10, 10]}, {"bbox_xyxy": [100, 100, 120, 120]}]
    preds = [{"bbox_xyxy_px": [101, 100, 120, 121]}, {"bbox_xyxy_px": [50, 50, 60, 60]}]
    pairs = match_frame(preds, gts, min_iou=0.5)
    assert pairs == [(0, 1)]
