"""RV2 research modules read frozen protocols from the artifact tree; skip cleanly on machines without it."""
import pytest

from adas_baselines.lane.rv2.paths import artifacts_root


def pytest_collection_modifyitems(config, items):
    missing = not (artifacts_root() / "dl_marking_v5_20261003" / "marking_v5_protocol_v1.json").is_file()
    try:
        import torch  # noqa: F401
        no_torch = False
    except ImportError:
        no_torch = True
    for item in items:
        if "lane/rv2" in str(item.fspath).replace("\\", "/"):
            if missing:
                item.add_marker(pytest.mark.skip(reason="QUAN_LANE_ARTIFACTS tree not available"))
            elif no_torch and ("marking_v5" in item.nodeid or "marking_v6" in item.nodeid):
                item.add_marker(pytest.mark.skip(reason="torch not installed"))
