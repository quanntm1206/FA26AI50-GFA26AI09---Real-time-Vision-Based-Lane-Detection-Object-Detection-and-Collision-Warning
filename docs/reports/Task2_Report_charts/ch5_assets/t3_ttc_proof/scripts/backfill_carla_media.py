# -*- coding: utf-8 -*-
"""Backfill CARLA media: 3 previews/ep + MP4 + montage; upload previews+video only to Drive."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
MEDIA = Path(rf"D:\adas_rtx4060\ttc_proof\media\carla_{RUN_ID}")
DRIVE = Path(rf"G:\My Drive\ADAS\results\ttc_proof_carla_media\{RUN_ID}")
RIE = Path(r"D:\wt_ttc_proof\docs\reports\Task2_Report_charts\ch5_assets\t3_ttc_proof\results\rie_v2")

PACKS = {
    "ped_fail": Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\pass2\crash_test_ped_v1_p2_sys_b1.0\frames"),
    "softrain_fog": Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_fcw_softrain_fog\frames"),
    "ped_heldout": Path(r"D:\adas_rtx4060\ttc_proof\data\crash_v2_20261016\optional\capture_ped_heldout_v1\frames"),
}
PED_ONLY = {
    "ep006_PED_ClearNoon_30kmh_0011",
    "ep014_PED_ClearNoon_50kmh_0011",
    "ep015_PED_ClearNight_50kmh_0011",
}


def list_jpgs(ep_dir: Path):
    return sorted(ep_dir.glob("*.jpg"))


def pick_three(jpgs):
    if not jpgs:
        return []
    if len(jpgs) == 1:
        return jpgs
    idxs = [0, len(jpgs) // 2, len(jpgs) - 1]
    return [jpgs[i] for i in idxs]


def write_mp4(jpgs, out_mp4: Path, fps=10):
    if not jpgs:
        return False
    img0 = cv2.imread(str(jpgs[0]))
    if img0 is None:
        return False
    h, w = img0.shape[:2]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for jp in jpgs:
        im = cv2.imread(str(jp))
        if im is None:
            continue
        if im.shape[0] != h or im.shape[1] != w:
            im = cv2.resize(im, (w, h))
        writer.write(im)
    writer.release()
    return out_mp4.exists() and out_mp4.stat().st_size > 0


def montage(paths, out_path: Path, cols=3, thumb=320):
    if not paths:
        return
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((thumb, thumb))
        imgs.append(im)
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, rows * thumb), (30, 30, 30))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (c * thumb, r * thumb))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "carla-media-upload-v1", "utc": RUN_ID, "run_id": RUN_ID, "mode": "previews_plus_video_only", "packs": {}, "drive": str(DRIVE)}
    all_montage_src = []

    for pack_name, root in PACKS.items():
        pack_out = MEDIA / pack_name
        pack_out.mkdir(parents=True, exist_ok=True)
        eps = sorted([d for d in root.iterdir() if d.is_dir()]) if root.exists() else []
        if pack_name == "ped_fail":
            eps = [d for d in eps if d.name in PED_ONLY]
        pack_info = {"episodes": []}
        for ep_dir in eps:
            jpgs = list_jpgs(ep_dir)
            previews = pick_three(jpgs)
            ep_out = pack_out / ep_dir.name
            ep_out.mkdir(parents=True, exist_ok=True)
            preview_paths = []
            for i, src in enumerate(previews):
                dst = ep_out / f"preview_{i}_{src.name}"
                shutil.copy2(src, dst)
                preview_paths.append(dst)
                all_montage_src.append(dst)
            mp4 = ep_out / f"{ep_dir.name}.mp4"
            ok = write_mp4(jpgs, mp4)
            pack_info["episodes"].append({
                "episode": ep_dir.name,
                "n_jpg_src": len(jpgs),
                "previews": [str(p) for p in preview_paths],
                "mp4": str(mp4) if ok else None,
                "mp4_bytes": mp4.stat().st_size if ok else 0,
            })
            print(pack_name, ep_dir.name, "jpg", len(jpgs), "mp4", ok)
        montage_path = pack_out / f"{pack_name}_montage.jpg"
        # use first preview of each ep
        msrc = []
        for e in pack_info["episodes"]:
            if e["previews"]:
                msrc.append(Path(e["previews"][0]))
        montage(msrc, montage_path)
        pack_info["montage"] = str(montage_path)
        manifest["packs"][pack_name] = pack_info

    # Upload to Drive (plan default: previews+video only)
    DRIVE.mkdir(parents=True, exist_ok=True)
    # copy entire MEDIA tree (already only previews+mp4+montage)
    copied = []
    for src in MEDIA.rglob("*"):
        if src.is_file():
            rel = src.relative_to(MEDIA)
            dst = DRIVE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(str(rel).replace("\\", "/"))
    manifest["n_uploaded_files"] = len(copied)
    manifest["uploaded_files"] = copied
    manifest["local_media"] = str(MEDIA)
    manifest["note"] = "Uploaded previews+video only per plan default; raw frames/ not uploaded"

    out_json = RIE / f"carla_media_upload_{RUN_ID}.json"
    # also stable alias
    alias = RIE / "carla_media_upload_latest.json"
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    out_json.write_text(text, encoding="utf-8")
    alias.write_text(text, encoding="utf-8")
    print("MEDIA", MEDIA)
    print("DRIVE", DRIVE, "files", len(copied))
    print("JSON", out_json)


if __name__ == "__main__":
    main()

