import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/lane/{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_cvat_image_xml_keeps_lane_attributes_and_box_class():
    cvat = module("a73_phase2_cvat")
    lane = {"image_width": 1920, "image_height": 1080,
            "clrnet": [{"points": [[600, 800], [700, 400]]}, {"points": [[1400, 800], [1100, 400]]}],
            "ego_geometry": {"h_m_at_assumed_lane_width_3p6m": 1.4},
            "marking": {"left": {"type": "solid", "multiplicity": "double", "color": "yellow"},
                        "right": {"type": "broken", "multiplicity": "single", "color": "white"}}}
    objects = {"boxes": [{"label": "car", "xyxy": [800, 500, 1000, 900]}]}
    root = cvat.xml_root("test", 1)
    cvat.add_image(root, 0, "00000_A73_test.jpg", lane, objects)
    parsed = ET.fromstring(ET.tostring(root))
    image = parsed.find("image")
    assert image.attrib["name"] == "00000_A73_test.jpg"
    assert image.find("box").attrib["label"] == "car"
    lines = image.findall("polyline")
    assert len(lines) == 2
    assert {a.attrib["name"]: a.text for a in lines[0].findall("attribute")}["type"] == "solid"
    assert {a.attrib["name"]: a.text for a in lines[1].findall("attribute")}["type"] == "broken"


def test_flat_name_is_unique_by_queue_index_and_path_safe():
    cvat = module("a73_phase2_cvat")
    row = {"source": "A73", "session": "session", "frame_file": "session/001_grid.jpg"}
    assert cvat.flat_name(0, row) != cvat.flat_name(1, row)
    assert "/" not in cvat.flat_name(0, row)


def test_temporal_residual_uses_row_inside_selected_crop():
    stats = module("a73_phase2_stats")
    rows = []
    for t, x in ((0, 600), (2000, 610), (4000, 620)):
        rows.append({"source": "A73", "session": "s", "video_ms": str(t), "image_width": 1920,
                     "image_height": 1080, "clrnet": [{"points": [[x, 850], [x + 100, 450]]}]})
    summary = stats.temporal_residual(rows)
    assert summary["n"] == 1
    assert summary["p50"] == 0


def test_osm_nearest_segment_and_conservative_road_proxy():
    osm = module("a73_phase2_osm")
    assert osm.distance_to_way(10.0, 106.0, [{"lat": 10.0, "lon": 105.999},
                                              {"lat": 10.0, "lon": 106.001}]) < 0.01
    assert osm.coarse_group("primary", "QL51") == "national_route_ref_proxy"
    assert osm.coarse_group("primary", "") == "major_road_proxy"
    assert osm.coarse_group("residential", "") == "local_road_proxy"
