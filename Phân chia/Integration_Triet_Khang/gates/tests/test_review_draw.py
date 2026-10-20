"""Tests for a73_review_draw.inject (synthetic page only)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dataset" / "a73"))
import a73_review_draw as RD  # noqa: E402

PAGE = ("<html><head><style></style></head><body><div id=\"bar\"><button id=\"export\">Export</button>"
        "<button id=\"reset\">Reset</button></div><div class=\"instructions\">x</div><div class=\"card\"></div>"
        "<script>const STORAGE_KEY='k'; function collectItems(){return {};}</script></body></html>")


def test_inject_adds_tool_once_and_keeps_page():
    out = RD.inject(PAGE)
    assert RD.MARKER in out and out.count("<script>") == 2
    assert "STORAGE_KEY + '-drawn'" in out and "items[ff].drawn" in out
    assert "drawn-van" in out and "van: !!b.van" in out
    assert '"traffic sign"' in out and "Vẽ box cho vật bị sót" in out
    assert out.index(RD.MARKER) > out.index("function collectItems")  # runs after the page script
    with pytest.raises(ValueError):
        RD.inject(out)


def test_inject_rejects_other_html():
    with pytest.raises(ValueError):
        RD.inject("<html><body>hello</body></html>")


def test_cli_refuses_overwrite(tmp_path):
    src = tmp_path / "p.html"
    src.write_text(PAGE, encoding="utf-8")
    dst = tmp_path / "out" / "p.html"
    assert RD.main(["--html", str(src), "--out", str(dst)]) == 0
    with pytest.raises(SystemExit):
        RD.main(["--html", str(src), "--out", str(dst)])
