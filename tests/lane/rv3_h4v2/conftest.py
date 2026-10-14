from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB_PATH = ROOT / "scripts" / "lane" / "rv3_h4v2" / "h4v2_lib.py"


@pytest.fixture(scope="session")
def h4():
    spec = importlib.util.spec_from_file_location("h4v2_lib", LIB_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod
