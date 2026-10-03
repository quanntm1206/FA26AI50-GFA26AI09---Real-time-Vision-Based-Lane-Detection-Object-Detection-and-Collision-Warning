"""The vendored RV2 package must match its manifest and the vendoring transform (imports + HERE anchor only)."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from adas_baselines.lane.rv2.paths import artifacts_root

PKG = Path(__file__).resolve().parents[3] / "src" / "adas_baselines" / "lane" / "rv2"


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifest_lists_every_vendored_module_with_current_hash():
    man = json.loads((PKG / "MANIFEST.json").read_text(encoding="utf-8"))
    names = {m["module"] for m in man["modules"]}
    on_disk = {p.stem for p in PKG.glob("*.py")} - {"__init__", "paths"}
    assert names == on_disk
    for m in man["modules"]:
        assert _sha(PKG / f"{m['module']}.py") == m["vendored_sha256"], m["module"]


def test_no_sys_path_hacks_to_artifact_dirs_remain():
    for p in PKG.glob("*.py"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if re.match(r"\s*sys\.path\.insert", line):
                assert "REPO" in line, f"{p.name}: {line}"


def test_vendored_sources_unchanged_since_vendoring():
    root = artifacts_root()
    if not root.is_dir():
        pytest.skip("artifact tree not available")
    man = json.loads((PKG / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = [m["source"] for m in man["modules"] if _sha(root / m["source"]) != m["source_sha256"]]
    assert not changed, f"re-run scripts/lane/vendor_rv2.py: {changed}"
