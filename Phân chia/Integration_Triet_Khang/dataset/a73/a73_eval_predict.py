"""A73 eval multi-model predict -> preds.jsonl (pooled review input).

Usage:
  python a73_eval_predict.py --a-root A --objects object_frames.jsonl --split eval \
    --model v1=result_a.json --model d1=result_b.json --imgsz 960 --conf 0.25 --half --out preds.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from a73_review_page import load_objects, refuse_overwrite


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yolo(weights_path: Path):
    """Load detector weights. Tests monkeypatch this to avoid GPU/weights."""
    from ultralytics import YOLO  # noqa: WPS433

    return YOLO(str(weights_path))


def _boxes_from_ultralytics(res) -> list[dict]:
    out: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    names = res.names
    for xyxy, conf, cls_i in zip(
        res.boxes.xyxy.tolist(),
        res.boxes.conf.tolist(),
        res.boxes.cls.tolist(),
    ):
        label = names[int(cls_i)]
        out.append({
            "label": str(label),
            "confidence": float(conf),
            "xyxy": [round(float(v), 1) for v in xyxy],
        })
    return out


def _parse_model_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise SystemExit(f"bad --model {raw!r}; expected name=result.json")
    name, path_s = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise SystemExit(f"bad --model {raw!r}; empty name")
    return name, Path(path_s)


def _frames_from_list(frames: list[dict], frames_list: Path, split: str) -> list[dict]:
    """Keep ``frames`` (already split-filtered) named in ``frames_list``, in list order."""
    by_ff: dict[str, dict] = {}
    for rec in frames:
        by_ff.setdefault(str(rec["frame_file"]), rec)
    names: list[str] = []
    for line in Path(frames_list).read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if name:
            names.append(name)
    unknown = [name for name in names if name not in by_ff]
    if unknown:
        print(
            "unknown frame_file for split %s: %s" % (split, ", ".join(unknown)),
            file=sys.stderr,
        )
        raise SystemExit(2)
    return [by_ff[name] for name in names]


def run_predict(
    *,
    a_root: Path,
    objects_path: Path,
    split: str,
    model_specs: list[tuple[str, Path]],
    imgsz: int,
    conf: float,
    half: bool,
    out: Path,
    augment: bool = False,
    frames_list: Path | None = None,
) -> dict:
    out = Path(out)
    refuse_overwrite(out)
    meta_path = Path(str(out) + ".meta.json")
    refuse_overwrite(meta_path)
    a_root = Path(a_root)
    frames = [r for r in load_objects(objects_path) if r.get("split") == split]
    if frames_list is not None:
        frames = _frames_from_list(frames, frames_list, split)
    loaded: list[tuple[str, object, Path, str, Path]] = []
    for name, result_path in model_specs:
        result = json.loads(Path(result_path).read_text(encoding="utf-8"))
        best = result["best_pt"]
        weights = Path(best["path"])
        expected = str(best["sha256"])
        got = sha256_file(weights)
        if got != expected:
            raise SystemExit(2)
        model = load_yolo(weights)
        loaded.append((name, model, result_path, got, weights))

    partial = Path(str(out) + ".partial")
    import cv2  # noqa: WPS433
    import numpy as np  # noqa: WPS433

    with partial.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in frames:
            ff = rec["frame_file"]
            img_path = a_root / ff
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if img is None:
                raise SystemExit(f"unreadable image: {img_path}")
            h, w = int(img.shape[0]), int(img.shape[1])
            models_out: dict[str, list[dict]] = {}
            for name, model, *_rest in loaded:
                predict_kw = {"imgsz": imgsz, "conf": conf, "half": half, "verbose": False}
                if augment:
                    predict_kw["augment"] = True
                res = model.predict(img, **predict_kw)
                if isinstance(res, (list, tuple)):
                    res = res[0]
                models_out[name] = _boxes_from_ultralytics(res)
            row = {"frame_file": ff, "image_wh": [w, h], "models": models_out}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "models": [
            {
                "name": name,
                "result": str(result_path),
                "weights": str(weights),
                "weights_sha256": wsha,
            }
            for name, _m, result_path, wsha, weights in loaded
        ],
        "imgsz": imgsz,
        "conf": conf,
        "half": half,
        "augment": bool(augment),
        "split": split,
        "n_frames": len(frames),
        "frames_list": None if frames_list is None else {
            "path": str(frames_list),
            "sha256": sha256_file(Path(frames_list)),
        },
    }
    meta_partial = Path(str(meta_path) + ".partial")
    meta_partial.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    meta_partial.replace(meta_path)
    partial.replace(out)
    return {"out": str(out), "meta": str(meta_path), "n_frames": len(frames)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--model", action="append", default=[], required=True,
                    help="name=result.json (repeatable)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--augment", action="store_true",
                    help="Ultralytics test-time augmentation (model.predict augment=True)")
    ap.add_argument("--frames-list", type=Path, default=None,
                    help="text file of frame_file names (one per line); predict only these, in this order")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    if not a.model:
        raise SystemExit("at least one --model name=result.json required")
    specs = [_parse_model_arg(m) for m in a.model]
    info = run_predict(
        a_root=a.a_root,
        objects_path=a.objects,
        split=a.split,
        model_specs=specs,
        imgsz=a.imgsz,
        conf=a.conf,
        half=bool(a.half),
        out=a.out,
        augment=bool(a.augment),
        frames_list=a.frames_list,
    )
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
