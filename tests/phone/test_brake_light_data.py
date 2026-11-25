"""amendment 69d brake_light_data.lead_box. Synthetic only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phone"))
import brake_light_data as bd  # noqa: E402


def test_lead_box_centre_and_size():
    b = bd.lead_box([10.0, 0.0, 0.0], "car")      # 10 m straight ahead on the optical axis
    assert b is not None
    x1, y1, x2, y2 = b
    assert abs((x1 + x2) / 2 - 640) <= 1 and abs((y1 + y2) / 2 - 360) <= 1
    assert abs((x2 - x1) - 640 * 1.9 / 10 * 1.25) <= 2


def test_subset_keeps_one_kind(tmp_path):
    import pandas as pd
    src, dst = tmp_path / "src", tmp_path / "dst"
    rows = [("train", "on", "car"), ("train", "off", "moto"), ("test", "off", "car")]
    for i, (sp, lab, kind) in enumerate(rows):
        (src / sp / lab).mkdir(parents=True, exist_ok=True)
        (src / sp / lab / f"e{i}.jpg").write_bytes(b"x")
    pd.DataFrame([{"split": sp, "label": lab, "kind": k, "file": f"{sp}/{lab}/e{i}.jpg"} for i, (sp, lab, k) in enumerate(rows)]
                 ).to_csv(src / "index.csv", index=False)
    df = bd.subset(src, dst, "car")
    assert list(df["file"]) == ["train/on/e0.jpg", "test/off/e2.jpg"]
    assert (dst / "train/on/e0.jpg").is_file() and not (dst / "train/off/e1.jpg").exists()


def test_lead_box_limits():
    assert bd.lead_box([2.0, 0.0, 0.0], "car") is None       # too close
    assert bd.lead_box([60.0, 0.0, 0.0], "car") is None      # too far
    assert bd.lead_box([10.0, 20.0, 0.0], "car") is None     # outside the image (far left)
    assert bd.lead_box(None, "moto") is None
