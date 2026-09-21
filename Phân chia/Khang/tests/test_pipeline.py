from adas_baselines.adapters import BaseAdapter
from adas_baselines.contracts import (
    BBox,
    DepthArtifact,
    Detection,
    FrameRecord,
    LaneEstimate,
    LanePoint,
    RiskAssessment,
    Timing,
)
from adas_baselines.pipeline import IntegratedPipeline


class FixtureAdapter(BaseAdapter):
    def __init__(self, name: str, factory):
        super().__init__()
        self.name = name
        self.factory = factory

    def _load(self) -> None:
        return None

    def _predict(self, frame, *, frame_id: str, timestamp_seconds: float) -> FrameRecord:
        return self.factory(frame_id, timestamp_seconds)


def test_pipeline_merges_all_track_outputs_for_video_replay() -> None:
    lane = FixtureAdapter(
        "lane",
        lambda frame_id, timestamp: FrameRecord(
            frame_id,
            timestamp,
            lanes=LaneEstimate(left=(LanePoint(0.2, 1), LanePoint(0.4, 0.5)), confidence=0.8),
            timing=Timing(1, 2, 1, peak_vram_mb=200),
        ),
    )
    detection = FixtureAdapter(
        "detection-tracking",
        lambda frame_id, timestamp: FrameRecord(
            frame_id,
            timestamp,
            detections=(Detection("car", 0.9, BBox(0, 0, 10, 10), "7", 2),),
            timing=Timing(1, 3, 1, peak_vram_mb=500),
        ),
    )
    depth_risk = FixtureAdapter(
        "depth-ttc",
        lambda frame_id, timestamp: FrameRecord(
            frame_id,
            timestamp,
            depth=DepthArtifact("depth/1.npz", "npz", 10, 10, "a" * 64, units="m", scale_type="metric"),
            risk=RiskAssessment("caution", 0.6, 2.5, distance_m=12, in_ego_path=True, reason_codes=("closing",)),
            timing=Timing(1, 4, 1, peak_vram_mb=300),
        ),
    )

    with IntegratedPipeline((lane, detection, depth_risk)) as pipeline:
        record = pipeline.process(object(), frame_id="1", timestamp_seconds=0.0)

    assert record.lanes is not None
    assert record.detections[0].track_id == "7"
    assert record.depth is not None and record.depth.scale_type == "metric"
    assert record.risk is not None and record.risk.ttc_seconds == 2.5
    assert record.timing.total_ms == 15.0
    assert record.timing.peak_vram_mb == 500.0
