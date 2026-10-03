"""numpy CLRNet decoder == official decoder on the 5 frozen ONNX export fixtures (raw ONNX outputs -> decoded lanes)."""
import json
from pathlib import Path

import numpy as np
import pytest

from adas_baselines.lane.rv3 import clrnet_decode as D

FIX = Path("E:/FA26AI71_Quan/artifacts/lane/export/validation_review1/clrnet_bestval_20260928_r4/fixtures")
if not FIX.exists():
    FIX = Path("/mnt/e/FA26AI71_Quan/artifacts/lane/export/validation_review1/clrnet_bestval_20260928_r4/fixtures")


@pytest.mark.skipif(not FIX.exists(), reason="CLRNet export fixtures not available")
@pytest.mark.parametrize("fid", ["00", "01", "02", "03", "04"])
def test_decoder_matches_official_fixture(fid):
    raw = np.load(FIX / fid / "raw_outputs.npz")
    pred = raw[raw.files[0]][0]
    ref = [np.asarray(l) for l in json.loads((FIX / fid / "decoded_lanes.json").read_text(encoding="utf-8"))["onnx"]]
    got = D.decode(pred)
    assert len(got) == len(ref)
    used = set()
    for r in ref:
        best = None
        for j, g in enumerate(got):
            if j in used:
                continue
            gx = D.at_rows(g, r[:, 1])
            m = np.isfinite(gx)
            if m.sum() < 0.8 * len(r):
                continue
            err = float(np.nanmax(np.abs(gx[m] - r[m, 0])))
            if best is None or err < best[0]:
                best = (err, j)
        assert best is not None and best[0] < 1.0, (fid, best)
        used.add(best[1])
