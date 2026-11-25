"""amendment 69d: brake-light crops from the CARLA captures (labels = frames.jsonl lead_brake_light, automatic).

Crop = the lead projected from hazard_cam ([x_fwd, y_left, z_up] of the lead centre in the camera frame; pinhole fx 640, cx 640, cy 360 of
the capture camera) with a box of the lead's size (car 1.9 x 1.5 m, motorcycle 0.8 x 1.4 m) and 25 % margin, resized to 96 x 96.
Rows with x_fwd outside [4, 45] m or a box leaving the image are skipped. Split by episode: test capture -> test, training capture ->
train / val (val = every 7th episode). Output <out>/{train,val,test}/{on,off}/<episode>_<frame>.jpg + index.csv.

  python scripts/phone/brake_light_data.py --train-cap F:/carla_imm/cap_bl_train_v1 --test-cap F:/carla_imm/cap_bl_test_v1 --out F:/a69_bl/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

FX, CX, CY, W, H = 640.0, 640.0, 360.0, 1280, 720
SIZE = {"car": (1.9, 1.5), "moto": (0.8, 1.4)}
MARGIN = 1.25
X_RANGE = (4.0, 45.0)
OUT_PX = 96


def lead_box(hazard_cam, kind: str) -> tuple[int, int, int, int] | None:
    """(x1, y1, x2, y2) pixel box of the lead with margin; None outside the range / image."""
    if hazard_cam is None:
        return None
    x, y, z = (float(v) for v in hazard_cam[:3])
    if not X_RANGE[0] <= x <= X_RANGE[1]:
        return None
    u, v = CX - FX * y / x, CY - FX * z / x
    bw, bh = SIZE[kind]
    hw, hh = FX * bw / x * MARGIN / 2, FX * bh / x * MARGIN / 2
    box = (int(u - hw), int(v - hh), int(u + hw), int(v + hh))
    if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H or box[2] - box[0] < 8:
        return None
    return box


def export(cap: Path, out: Path, split_of) -> list[dict]:
    rows = [json.loads(l) for l in open(cap / "frames.jsonl", encoding="utf-8")]
    eps = sorted({r["episode"] for r in rows})
    idx = {e: i for i, e in enumerate(eps)}
    recs = []
    for r in rows:
        if "lead_brake_light" not in r:
            continue
        kind = "moto" if "MOTO" in r.get("scenario", "") else "car"
        box = lead_box(r.get("hazard_cam"), kind)
        if box is None:
            continue
        img = cv2.imread(str(cap / r["frame_file"]))
        if img is None:
            continue
        crop = cv2.resize(img[box[1]:box[3], box[0]:box[2]], (OUT_PX, OUT_PX), interpolation=cv2.INTER_AREA)
        split = split_of(idx[r["episode"]])
        lab = "on" if r["lead_brake_light"] else "off"
        name = f"{r['episode']}_{Path(r['frame_file']).stem}.jpg"
        d = out / split / lab
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / name), crop)
        recs.append({"split": split, "label": lab, "kind": kind, "episode": r["episode"], "t_s": r["t_s"], "x_fwd": r["hazard_cam"][0],
                     "weather": r.get("weather"), "file": f"{split}/{lab}/{name}"})
    return recs


def subset(src: Path, dst: Path, kind: str) -> pd.DataFrame:
    """Copy the crops of one kind (addendum 69d-b: 'car') from an exported root to dst, same split / label layout + index.csv."""
    import shutil
    df = pd.read_csv(src / "index.csv")
    df = df[df["kind"] == kind]
    for f in df["file"]:
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / f, dst / f)
    df.to_csv(dst / "index.csv", index=False)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--train-cap", type=Path)
    ap.add_argument("--test-cap", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset-from", type=Path, help="exported root to copy one kind from (with --kind), no re-export")
    ap.add_argument("--kind", choices=sorted(SIZE))
    a = ap.parse_args(argv)
    if a.subset_from:
        df = subset(a.subset_from, a.out, a.kind)
        print(df.groupby(["split", "label"]).size().to_string())
        return 0
    recs = export(a.train_cap, a.out, lambda i: "val" if i % 7 == 0 else "train") + export(a.test_cap, a.out, lambda i: "test")
    df = pd.DataFrame(recs)
    df.to_csv(a.out / "index.csv", index=False)
    print(df.groupby(["split", "kind", "label"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
