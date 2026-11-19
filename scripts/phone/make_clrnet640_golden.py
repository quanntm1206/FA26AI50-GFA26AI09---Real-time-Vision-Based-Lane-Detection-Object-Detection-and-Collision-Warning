"""Golden file for the Kotlin CLRNet decoder at the E5 L-a input width (640x256): the numpy decoder
(adas_baselines.lane.rv3.clrnet_decode, img_w=640) on the 5 export fixtures of L-a, checked against the official decoded lanes
the export wrote (< 1 px at the official sample rows). Only network outputs and lane points are written, no image.
  python scripts/phone/make_clrnet640_golden.py --fixtures <L-a/onnx/fixtures> --out apps/android/app/src/test/resources/marking/golden_clrnet640.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from adas_baselines.lane.rv3 import clrnet_decode as CD  # noqa: E402

IMG_W = 640


def max_dx_vs_official(lanes, official):
    """Largest |x| gap between each decoded lane and its official counterpart at the official rows (same order and count)."""
    worst = 0.0
    for got, exp in zip(lanes, official):
        exp = np.asarray(exp, float)
        order = np.argsort(got[:, 1])
        xs = np.interp(exp[:, 1], got[order, 1], got[order, 0], left=np.nan, right=np.nan)
        ok = ~np.isnan(xs)
        if ok.any():
            worst = max(worst, float(np.abs(xs[ok] - exp[ok, 0]).max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fixtures, report = [], []
    for d in sorted(p for p in a.fixtures.iterdir() if p.is_dir()):
        pred = np.load(d / "raw_outputs.npz")["onnx_0"][0]
        lanes = CD.decode(pred, img_w=IMG_W)
        official = json.loads((d / "decoded_lanes.json").read_text())["onnx"]
        if len(lanes) != len(official):
            raise SystemExit(f"{d.name}: {len(lanes)} lanes vs official {len(official)}")
        dx = max_dx_vs_official(lanes, official)
        if dx >= 1.0:
            raise SystemExit(f"{d.name}: max |dx| {dx:.3f} px vs official")
        report.append({"id": d.name, "lanes": len(lanes), "max_dx_px_vs_official": round(dx, 4)})
        fixtures.append({"id": d.name, "pred": pred.astype(float).tolist(), "lanes": [ln.astype(float).tolist() for ln in lanes]})
    doc = {"schema": "quan-clrnet-decode-golden-v1", "img_w": IMG_W,
           "source": "E5 L-a 640x256 export fixtures, numpy decoder img_w 640 == official (<1 px)", "check": report,
           "fixtures": fixtures}
    a.out.write_text(json.dumps(doc), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
