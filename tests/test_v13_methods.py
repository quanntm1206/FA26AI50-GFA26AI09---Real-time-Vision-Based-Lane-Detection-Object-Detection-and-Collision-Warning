"""v13: range.method / ttc.method. Defaults keep the previous path bit-for-bit; math mode runs dtt.v13.online and yields depth + TTC
on a synthetic approaching car (textured frames zoomed about the object)."""

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adas import config as C  # noqa: E402

CFG = C.load_config()
C.add_import_paths(CFG)
FX = FY = 720.0
CX, CY, W, H = 620.0, 190.0, 1240, 375
DEPLOY = Path(CFG["v13"]["deploy_json"])


def frames(n=25, z0=25.0, v=8.0, fps=10.0):
    rng = np.random.default_rng(1)
    base = cv2.resize(
        rng.integers(0, 255, (40, 60, 3)).astype(np.uint8),
        (W, H),
        interpolation=cv2.INTER_CUBIC,
    )
    out = []
    for i in range(n):
        z = z0 - v * i / fps
        h, w = FY * 1.5 / z, FY * 1.7 / z
        y2 = CY + FY * 1.65 / z
        s = z0 / z
        yc = y2 - h / 2  # zoom about the object centre
        M = np.array([[s, 0, CX * (1 - s)], [0, s, yc * (1 - s)]], np.float32)
        img = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        out.append((img, [CX - w / 2, y2 - h, CX + w / 2, y2], z))
    return out


def run(cfg):
    from adas.range_ttc import RangeTTC

    rt = RangeTTC(cfg, FY, CY, fx=FX, cx=CX)
    res = []
    for f, (img, box, _) in enumerate(frames()):
        res.append(
            rt.update(f, [{"track_id": 1, "cls": "car", "box": list(box)}], H, img)[
                0
            ].copy()
        )
    return res


def test_default_methods_unchanged():
    assert (
        CFG["range"].get("method", "v2m") == "v2m"
        and CFG["ttc"].get("method", "filter") == "filter"
    )
    c = copy.deepcopy(CFG)
    c["range"]["method"], c["ttc"]["method"] = "v2m", "filter"
    a, b = run(CFG), run(c)
    assert [x["z_m"] for x in a] == [x["z_m"] for x in b]
    assert [x["ttc_s"] for x in a] == [x["ttc_s"] for x in b]


@pytest.mark.skipif(not DEPLOY.exists(), reason="v13 deploy bundle not built")
def test_math_mode_runs():
    c = copy.deepcopy(CFG)
    c["range"]["method"], c["ttc"]["method"] = "math", "math"
    r = run(c)
    z_true = [z for _, _, z in frames()]
    z = np.array([x["z_m"] for x in r])
    assert np.all(np.isfinite(z)) and np.median(np.abs(z / np.array(z_true) - 1)) < 0.35
    ttc = [x["ttc_s"] for x in r[-8:] if x["ttc_s"] is not None]
    assert ttc, "no TTC after the warm-up"
    assert all(t > 0 for t in ttc)


@pytest.mark.skipif(not DEPLOY.exists(), reason="v13 deploy bundle not built")
def test_model_mode_runs():
    """Model mode runs end to end and the net cue is formed for every configured gap. The TTC VALUE is not checked here: the nets are
    trained on vehicle crops and are out of domain on the synthetic random texture (the math test checks the TTC path)."""
    from adas.range_ttc import RangeTTC

    c = copy.deepcopy(CFG)
    c["range"]["method"], c["ttc"]["method"] = "model", "model"
    rt = RangeTTC(c, FY, CY, fx=FX, cx=CX)
    gaps = rt.online_ttc.gaps
    seen = set()
    for f, (img, box, _) in enumerate(frames()):
        o = {"track_id": 1, "cls": "car", "box": list(box), "prior_cls": "Car"}
        if f >= max(gaps):
            seen |= {k for (_, k) in rt.online_ttc._cues([o], cv2.cvtColor(img, cv2.COLOR_BGR2RGB))}
        r = rt.update(f, [dict(o)], H, img)[0]
        assert np.isfinite(r["z_m"]) and r["z_m"] > 0
    assert seen == set(gaps)
    assert json.loads(DEPLOY.read_text())["sha256"]
