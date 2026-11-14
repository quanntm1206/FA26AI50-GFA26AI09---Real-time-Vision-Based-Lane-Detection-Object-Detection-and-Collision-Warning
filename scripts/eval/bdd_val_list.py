"""BDD100K val image list + ground truth in the images format of teacher_cache.py (layer A of the phone-vs-teacher study).

Reads the YOLO-format BDD detection dataset (data yaml with `path`, `val`, `names`), keeps the 7 teacher classes by NAME
(pedestrian, rider, car, truck, bus, motorcycle, bicycle; the other names of the yaml, e.g. train / traffic light / traffic sign,
are dropped and counted) and writes

  --out-list  one absolute image path per line (input of teacher_cache.py images --list)
  --out-gt    {"params": {...}, "images": [{"path", "w", "h", "boxes": [{cls, conf 1.0, x1, y1, x2, y2}]}]}, pixels of the original image

Dataset chosen (same one the E5 D1 sanity check, d1_sanity.json, validated on: object_rv2/e5/e5.py BDD_YAML):
  ~/adas_object_work/datasets/bdd100k_det_yolo/data.yaml   (WSL; images/val + labels/val next to it, 10 BDD names, GT filtered to the 7)
The yaml `val` entry may be a directory, a .txt list of images, or a list of those. Labels sit at the image path with the last
`images` directory replaced by `labels` and the suffix replaced by .txt (YOLO convention). A missing label file means no boxes.
Image width/height come from PIL Image.open(...).size (header only, no pixel data is decoded).

Refuses (exit 2) when the split name, the yaml entry for the split, or a directory of the split below the dataset root contains
"test" (case-insensitive). BDD100K test is forbidden data.

Second use, same file: pseudo ground truth from a teacher cache (teacher boxes with conf >= --min-conf, images format in and out):

  python scripts/eval/bdd_val_list.py \
      --data-yaml ~/adas_object_work/datasets/bdd100k_det_yolo/data.yaml --out-list bdd_val_list.txt --out-gt bdd_val_gt.json
  python scripts/eval/bdd_val_list.py --pseudo-gt-from teacher_images.json --min-conf 0.5 --out-gt teacher_pseudo_gt_c05.json

Pure functions (yolo_to_xyxy, parse_label_lines, label_path_for, refuse_test, filter_images_by_conf, build_gt) need no third-party
package. PIL (and PyYAML when installed, else the yaml must be JSON) are imported only where needed.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


class SplitRefused(ValueError):
    """Raised when the requested split looks like a test split."""


# ---------------------------------------------------------------- pure functions

def yolo_to_xyxy(cx, cy, w, h, W, H):
    """Normalized YOLO box (centre x/y, width, height in 0..1) to pixel (x1, y1, x2, y2) of a W x H image."""
    return ((cx - w / 2.0) * W, (cy - h / 2.0) * H, (cx + w / 2.0) * W, (cy + h / 2.0) * H)


def refuse_test(split, *texts):
    """Raise SplitRefused when the split name or any given text (yaml entry, relative directory) contains 'test'."""
    for t in (split,) + tuple(texts):
        if "test" in str(t).lower():
            raise SplitRefused(f"refusing split {split!r}: {str(t)!r} contains 'test' (BDD100K test is forbidden data)")


def label_path_for(image_path):
    """YOLO label path of an image: the last `images` directory becomes `labels`, the suffix becomes .txt."""
    p = Path(image_path)
    parts = list(p.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def names_from_yaml(doc):
    """{class id: lower-case name} from the `names` entry of a yolo yaml (list or dict)."""
    names = doc["names"]
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {int(k): str(v).strip().lower() for k, v in items}


def parse_label_lines(lines, names, W, H):
    """Boxes of one label file as [{cls, conf, x1, y1, x2, y2}] (cls = name, conf 1.0, pixels rounded to 0.1).

    Only classes whose name is one of the 7 CLASSES are kept. Returns (boxes, skipped, malformed): skipped is a Counter of the
    other class names (ids missing from `names` are counted as 'id<k>'), malformed counts non-blank lines that are not 5 numbers.
    """
    boxes, skipped, malformed = [], Counter(), 0
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        try:
            if len(tok) != 5:
                raise ValueError(line)
            k = int(float(tok[0]))
            cx, cy, w, h = (float(t) for t in tok[1:])
        except ValueError:
            malformed += 1
            continue
        name = names.get(k, f"id{k}")
        if name not in CLASSES:
            skipped[name] += 1
            continue
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, W, H)
        boxes.append({"cls": name, "conf": 1.0, "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)})
    return boxes, skipped, malformed


def filter_images_by_conf(doc, min_conf):
    """Copy of an images-format doc keeping only boxes with conf >= min_conf (image entries are all kept)."""
    out = []
    for im in doc["images"]:
        e = dict(im)
        e["boxes"] = [dict(b) for b in im["boxes"] if float(b.get("conf", 1.0)) >= min_conf]
        out.append(e)
    return out


def build_gt(image_paths, names, size_fn, read_lines_fn=None):
    """Images-format entries for the given image paths.

    size_fn(path) -> (W, H). read_lines_fn(label_path) -> list of lines, or None when the label file is missing
    (default: read the file as UTF-8 text). Returns (images, stats) with stats = skipped class Counter, malformed count,
    images without a label file.
    """
    if read_lines_fn is None:
        def read_lines_fn(lp):
            lp = Path(lp)
            return lp.read_text(encoding="utf-8").splitlines() if lp.exists() else None
    images, skipped, malformed, no_label = [], Counter(), 0, 0
    for p in image_paths:
        W, H = size_fn(p)
        lines = read_lines_fn(label_path_for(p))
        if lines is None:
            no_label += 1
            lines = []
        boxes, sk, bad = parse_label_lines(lines, names, W, H)
        skipped.update(sk)
        malformed += bad
        images.append({"path": str(p), "w": int(W), "h": int(H), "boxes": boxes})
    return images, {"skipped_classes": dict(skipped), "malformed_lines": malformed, "images_without_label": no_label}


# ---------------------------------------------------------------- dataset access

def load_yaml(path):
    """The data yaml as a dict. Uses PyYAML when installed, else the file must be JSON (a subset of YAML)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # heavy-ish import, only here
    except ImportError:
        return json.loads(text)
    return yaml.safe_load(text)


def split_entries(doc, yaml_path, split):
    """([(entry as written in the yaml, resolved Path)], dataset root) for the split. Raises SplitRefused or KeyError.

    The root is the yaml `path` (relative paths are taken from the yaml's directory), or the yaml's directory when `path` is absent.
    """
    refuse_test(split)
    if split not in doc or not doc[split]:
        raise KeyError(f"split {split!r} is not in the yaml")
    raw = doc[split]
    raw = [str(r) for r in (raw if isinstance(raw, list) else [raw])]
    refuse_test(split, *raw)
    yaml_dir = Path(yaml_path).parent
    root = Path(str(doc["path"])).expanduser() if doc.get("path") else yaml_dir
    if not root.is_absolute():
        root = yaml_dir / root
    entries = []
    for r in raw:
        p = Path(r).expanduser()
        entries.append((r, p if p.is_absolute() else root / p))
    return entries, root


def list_images(entries, root):
    """Sorted unique image paths of the split entries (directories are scanned, .txt files are read), after the test check.

    Directories below the dataset root that contain 'test' are refused too.
    """
    out = []
    for raw, p in entries:
        if p.is_dir():
            found = [f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT]
        elif p.suffix.lower() == ".txt" and p.is_file():
            found = []
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    q = Path(line)
                    found.append(q if q.is_absolute() else root / q)
        else:
            raise FileNotFoundError(f"split entry {raw!r} resolves to {p}, which is neither a directory nor a .txt list")
        out.extend(found)
    for f in out:
        try:
            rel = f.parent.relative_to(root)
        except ValueError:
            rel = f.parent
        refuse_test("split", str(rel))
    return sorted(set(out))


def read_image_size(path):
    """(W, H) from the image header (PIL Image.open(...).size); pixel data is never decoded."""
    from PIL import Image  # heavy import
    with Image.open(path) as im:
        return im.size


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-yaml", help="YOLO data yaml (default dataset: see the module docstring)")
    ap.add_argument("--split", default="val", help="yaml key of the split; anything containing 'test' is refused (default val)")
    ap.add_argument("--out-list", help="output text file, one image path per line")
    ap.add_argument("--out-gt", required=True, help="output ground-truth json (images format)")
    ap.add_argument("--pseudo-gt-from", help="teacher_cache.py images json: write its boxes with conf >= --min-conf to --out-gt instead")
    ap.add_argument("--min-conf", type=float, default=0.5, help="threshold for --pseudo-gt-from (default 0.5)")
    return ap


def run_pseudo_gt(args):
    with open(args.pseudo_gt_from, encoding="utf-8") as f:
        doc = json.load(f)
    images = filter_images_by_conf(doc, args.min_conf)
    params = {"mode": "pseudo_gt", "source": str(args.pseudo_gt_from), "min_conf": args.min_conf,
              "source_params": doc.get("params", {})}
    write_json(args.out_gt, {"params": params, "images": images})
    return {"mode": "pseudo_gt", "out_gt": str(args.out_gt), "images": len(images),
            "boxes": sum(len(im["boxes"]) for im in images)}


def run_val_list(args):
    doc = load_yaml(args.data_yaml)
    entries, root = split_entries(doc, args.data_yaml, args.split)
    paths = list_images(entries, root)
    if not paths:
        raise SystemExit(f"no images found for split {args.split!r} of {args.data_yaml}")
    names = names_from_yaml(doc)
    images, stats = build_gt(paths, names, read_image_size)
    Path(args.out_list).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_list, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(im["path"] for im in images) + "\n")
    counts = Counter(b["cls"] for im in images for b in im["boxes"])
    params = {"mode": "bdd_val_gt", "data_yaml": str(args.data_yaml), "split": args.split, "root": str(root),
              "classes": CLASSES, "yaml_names": {str(k): v for k, v in sorted(names.items())}, "images": len(images),
              "boxes_per_class": {c: counts.get(c, 0) for c in CLASSES}, **stats}
    write_json(args.out_gt, {"params": params, "images": images})
    return {"mode": "bdd_val_gt", "out_list": str(args.out_list), "out_gt": str(args.out_gt), "images": len(images),
            "boxes": sum(counts.values()), **stats}


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.pseudo_gt_from:
        summary = run_pseudo_gt(args)
    else:
        if not (args.data_yaml and args.out_list):
            ap.error("--data-yaml and --out-list are required (or use --pseudo-gt-from)")
        try:
            summary = run_val_list(args)
        except SplitRefused as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
