"""Build a mixed YOLO-seg dataset from BDD100K + nuImages training images.

Usage:
  python build_seg_mix.py --bdd-root B --nu-root N --out O
                          [--nu-fraction 1.0 --seed 17]

Output data.yaml: train = BDD train + sampled nuImages train (txt lists),
                  val   = BDD val only.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

NAMES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def _collect_images(img_dir: Path) -> list[str]:
    return sorted(
        str(p) for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def build_seg_mix(
    bdd_root: Path,
    nu_root: Path,
    out: Path,
    nu_fraction: float = 1.0,
    seed: int = 17,
) -> dict:
    """Build mixed data.yaml and image lists."""
    out_yaml = Path(out) / "data.yaml"
    refuse_overwrite(out_yaml)
    bdd_root = Path(bdd_root)
    nu_root = Path(nu_root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # BDD train images
    bdd_train_dir = bdd_root / "images" / "train"
    bdd_val_dir = bdd_root / "images" / "val"
    if not bdd_train_dir.is_dir():
        raise SystemExit(f"BDD train images not found: {bdd_train_dir}")
    bdd_train_imgs = _collect_images(bdd_train_dir)
    bdd_val_imgs = _collect_images(bdd_val_dir)
    # nuImages train images (optional)
    nu_train_dir = nu_root / "images" / "train"
    nu_imgs: list[str] = []
    if nu_train_dir.is_dir():
        all_nu = _collect_images(nu_train_dir)
        if nu_fraction < 1.0:
            rng = random.Random(seed)
            n = max(1, int(len(all_nu) * nu_fraction))
            nu_imgs = rng.sample(all_nu, n)
        else:
            nu_imgs = all_nu
    train_imgs = bdd_train_imgs + nu_imgs
    # Write image list txt files
    train_txt = out / "train_images.txt"
    val_txt = out / "val_images.txt"
    train_txt.write_text(chr(10).join(train_imgs) + chr(10), encoding="utf-8", newline=chr(10))
    val_txt.write_text(chr(10).join(bdd_val_imgs) + chr(10), encoding="utf-8", newline=chr(10))
    # Write data.yaml
    names_str = chr(10).join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    yaml_content = (
        f"train: {train_txt.resolve().as_posix()}" + chr(10)
        + f"val: {val_txt.resolve().as_posix()}" + chr(10)
        + "nc: 8" + chr(10)
        + "names:" + chr(10)
        + names_str + chr(10)
    )
    out_yaml.write_text(yaml_content, encoding="utf-8", newline=chr(10))
    summary = {
        "bdd_train": len(bdd_train_imgs),
        "nu_train": len(nu_imgs),
        "total_train": len(train_imgs),
        "bdd_val": len(bdd_val_imgs),
        "out": str(out_yaml),
    }
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build BDD+nuImages seg mix dataset")
    ap.add_argument("--bdd-root", type=Path, required=True)
    ap.add_argument("--nu-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nu-fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args(argv)
    build_seg_mix(a.bdd_root, a.nu_root, a.out, a.nu_fraction, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
