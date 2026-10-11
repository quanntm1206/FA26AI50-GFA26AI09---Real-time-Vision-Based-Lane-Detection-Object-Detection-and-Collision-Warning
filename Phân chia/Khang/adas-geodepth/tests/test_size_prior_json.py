import json
import os
from pathlib import Path

import pytest

from geodepth.integration.size_prior_export import build_size_prior

PKG = Path(os.environ.get("HANDOFF_ROOT", "")) / "Phân chia" / "Integration_Triet_Khang"
pytestmark = pytest.mark.skipif(not PKG.is_dir(), reason="HANDOFF_ROOT not set")


def _p(h, n=50):
    return {"height_m": h, "width_m": 1.6, "length_m": 4.0, "sigma_m": 0.1, "n": n}


def test_all_entries_positive_with_citation_and_merges():
    tmpl = json.loads((PKG / "contracts" / "size_prior_v1.template.json").read_text(encoding="utf-8"))
    cls = {k: _p(1.5) for k in ["car", "truck", "person", "bicycle"]}
    typ = {"car:low": _p(1.5), "car:tall": _p(1.6), "car:pickup": _p(1.7, 30), "car:minibus_van": _p(2.0),
           "truck:work_van": _p(2.4), "truck:pickup": _p(1.9, 10), "truck:articulated_truck": _p(3.5, 30),
           "truck:single_unit_truck": _p(3.1, 10)}
    out = build_size_prior(tmpl, cls, typ, kitti_citation="KITTI https://www.cvlibs.net/datasets/kitti/")
    assert out["status"] == "filled"
    for sect in ("classes", "vehicle_types"):
        for name, e in out[sect].items():
            assert all(e[k] > 0 for k in ("length_m", "width_m", "height_m", "sigma_m")), name
            assert "http" in e["citation"], name
    assert set(out["classes"]) == {"car", "truck", "bus", "person", "bicycle", "motorcycle"}
    assert set(out["vehicle_types"]) == {"low", "tall", "pickup", "minibus_van", "work_van", "heavy_truck"}
    assert abs(out["vehicle_types"]["heavy_truck"]["height_m"] - (3.5 * 30 + 3.1 * 10) / 40) < 1e-9
    assert out["vehicle_types"]["pickup"]["height_m"] == 1.7  # car head only (truck-head pickups are trucks)


def test_pickup_prior_uses_car_head_only():
    tmpl = json.loads((PKG / "contracts" / "size_prior_v1.template.json").read_text(encoding="utf-8"))
    cls = {k: _p(1.5) for k in ["car", "truck", "person", "bicycle"]}
    typ = {"car:low": _p(1.5), "car:tall": _p(1.6), "car:pickup": _p(1.7, 30), "car:minibus_van": _p(2.0),
           "truck:work_van": _p(2.4), "truck:pickup": _p(3.2, 10), "truck:articulated_truck": _p(3.5, 30),
           "truck:single_unit_truck": _p(3.1, 10)}
    out = build_size_prior(tmpl, cls, typ, kitti_citation="KITTI https://www.cvlibs.net/datasets/kitti/")
    assert out["vehicle_types"]["pickup"]["height_m"] == 1.7
