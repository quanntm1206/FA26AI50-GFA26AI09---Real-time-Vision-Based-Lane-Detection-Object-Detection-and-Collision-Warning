import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PKG), str(PKG / "gates")]

from checks import _check_range_risk_rows  # noqa: E402


def test_adapter_hook_emits_valid_rows(tmp_path, monkeypatch):
    prior = json.loads((PKG / "gates/fixtures/example_pass/khang/fusion/size_prior_v1.json").read_text(encoding="utf-8"))
    for sect in ("classes", "vehicle_types"):
        for e in prior[sect].values():
            e.update(height_m=1.6, width_m=1.8, length_m=4.2, sigma_m=0.15)
    (tmp_path / "prior.json").write_text(json.dumps(prior), encoding="utf-8")
    cfg = tmp_path / "hook.yaml"
    import geodepth
    camera = Path(geodepth.__file__).resolve().parents[2] / "configs" / "camera" / "kitti_tracking" / "0000.json"
    cfg.write_text(f"size_prior: {(tmp_path / 'prior.json').as_posix()}\ncamera: {camera.as_posix()}\n", encoding="utf-8")
    monkeypatch.setenv("GEODEPTH_HOOK_CONFIG", str(cfg))
    import geodepth.integration.handoff_hook as hh
    monkeypatch.setattr(hh, "_ENGINE", None)
    from khang.fusion_hook import hook

    rows = []
    for k in range(3):
        ts = 1_000_000_000 + k * 100_000_000
        frame = {"frame_id": f"f{k}", "timestamp_ns": ts, "image_wh": [1242, 375]}
        track = {"detections": [{"track_id": "1", "broad_class": "car", "bbox_xyxy_px": [560, 175, 650, 252],
                                 "contact_point_px": [605, 252], "vehicle_type": None}]}
        rows += hook(frame, track, None, None, None, {"depth": None, "lane": None})
    assert len(rows) == 3 and _check_range_risk_rows(rows) == []
