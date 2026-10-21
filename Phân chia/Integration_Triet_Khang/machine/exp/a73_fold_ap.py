"""Frame-bootstrap of fold APs from score-model JSON (per_frame TP/FP/conf lists).

  python a73_fold_ap.py --scores a.json b.json --group-by fold,model,mask \
      --bootstrap 2000 --seed 17 --results results/d4 results/d1 --out fold_ap.json

Each score file needs schema ``a73-score-model-v1`` and ``per_frame`` (``frame_file``, ``n_obj``,
``conf``, ``tp``, ``label``, ``source``) plus ``fold``, ``model``, ``mask``, ``seed``, and ``remap``
(``on``/``off``). Pooled ``score`` output (``a73-eval-score-v1``) is refused. ``remap`` is kept as its own
split so D1 raw and D1 with ``--remap on`` are not averaged together. The report records
``scoring_method`` ``score-model``.

Decision (fixed rule, not tuned): accept when, for mask-on with remap on, the 95% CI of
mean(AP_D4 - AP_D1remap) is entirely above 0 in both folds, and every D4 mask-on BDD val
mAP50-95 is >= D1 - 0.005. A fold with no D4-versus-D1 pair is named in ``pending_fold``
and the rule does not accept. Mask-off versus D1 and mask-on versus mask-off are paired
the same way. A same-settings file with a top-level ``mAP50_95`` and no model tag counts
as the D1 BDD value.

Per-class AP is stored on every remap group. The written report and stdout also print
``per_class_ap_remap_off`` beside ``per_class_ap_remap_on``. The accept rule stays on
remap on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

A73 = Path(__file__).resolve().parents[2] / "dataset" / "a73"
if str(A73) not in sys.path:
    sys.path.insert(0, str(A73))

import a73_eval_review as ER  # noqa: E402

CLASSES = ("pedestrian", "rider", "motorcycle", "bicycle", "car")
SOURCES = ("A73", "dashcam")
_D1 = {"d1", "d1_rfs"}
_D4 = {"d4"}
_SCORE_MODEL_SCHEMA = "a73-score-model-v1"


def _require_score_model(scores: list[tuple[dict, Path]]) -> None:
    """Fold AP compares D4 and D1 only when both were scored by score-model."""
    for doc, path in scores:
        schema = doc.get("schema")
        if schema == _SCORE_MODEL_SCHEMA:
            continue
        if schema == "a73-eval-score-v1":
            raise SystemExit(
                "refusing %s: pooled score output (schema a73-eval-score-v1) cannot be compared "
                "with D4; every score json must be score-model (%s)"
                % (path, _SCORE_MODEL_SCHEMA)
            )
        raise SystemExit(
            "refusing %s: schema %r is not score-model (%s)"
            % (path, schema, _SCORE_MODEL_SCHEMA)
        )


def _class_truth_denom(frames: list[dict], cls: str) -> int | None:
    """Sum of per-frame truth counts. ``None`` when a frame still lacks ``n_obj_by_class``."""
    if any(not isinstance(fr.get("n_obj_by_class"), dict) for fr in frames):
        return None
    return sum(ER.class_truth_count(fr.get("n_obj_by_class"), cls) for fr in frames)


def _ap(frames: list[dict], cls: str | None = None, *, own_tp_scaled: bool = False) -> float:
    pairs: list[tuple] = []
    n_obj = 0
    for fr in frames:
        confs = list(fr.get("conf") or [])
        tps = list(fr.get("tp") or [])
        labels = list(fr.get("label") or [])
        if cls is None:
            n_obj += int(fr.get("n_obj") or 0)
        for i, conf in enumerate(confs):
            label = labels[i] if i < len(labels) else ""
            if cls is not None and label != cls:
                continue
            is_tp = bool(tps[i]) if i < len(tps) else False
            pairs.append((float(conf), is_tp))
    if cls is None:
        denom: int | None = n_obj
    elif own_tp_scaled:
        denom = None
    else:
        denom = _class_truth_denom(frames, cls)
    ap, _points = ER._average_precision(pairs, denom)
    return float(ap)


def _align(series: list[list[dict]]) -> list[list[dict]]:
    maps = [{str(fr["frame_file"]): fr for fr in frames} for frames in series]
    if not maps:
        return []
    common = sorted(set.intersection(*[set(m) for m in maps]))
    return [[m[ff] for ff in common] for m in maps]


def _ci(samples: list[float]) -> list[float]:
    arr = np.asarray(samples, dtype=float)
    if arr.size == 0:
        return [0.0, 0.0]
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def _boot_mean(aligned_seeds: list[list[dict]], rng: np.random.Generator, draws: int, cls: str | None = None) -> list[float]:
    if not aligned_seeds or not aligned_seeds[0]:
        return []
    n = len(aligned_seeds[0])
    idx = np.arange(n)
    out = []
    for _ in range(draws):
        sample = rng.choice(idx, size=n, replace=True)
        aps = [_ap([frames[i] for i in sample], cls) for frames in aligned_seeds]
        out.append(float(np.mean(aps)))
    return out


def _boot_diff(
    left: list[list[dict]], right: list[list[dict]], rng: np.random.Generator, draws: int,
    cls: str | None = None,
) -> dict:
    aligned = _align(list(left) + list(right))
    n_left = len(left)
    left_a, right_a = aligned[:n_left], aligned[n_left:]
    if not left_a or not left_a[0]:
        return {"mean": None, "ci95": [None, None], "ci_above_zero": False}
    n = len(left_a[0])
    idx = np.arange(n)
    diffs = []
    for _ in range(draws):
        sample = rng.choice(idx, size=n, replace=True)
        l_ap = float(np.mean([_ap([frames[i] for i in sample], cls) for frames in left_a]))
        r_ap = float(np.mean([_ap([frames[i] for i in sample], cls) for frames in right_a]))
        diffs.append(l_ap - r_ap)
    ci = _ci(diffs)
    return {
        "mean": float(np.mean(diffs)),
        "ci95": ci,
        "ci_above_zero": ci[0] > 0,
    }


def _meta(doc: dict) -> tuple[str, str, str, int, str] | None:
    fold = doc.get("fold")
    model = doc.get("model")
    mask = doc.get("mask")
    seed = doc.get("seed")
    if fold is None or model is None or mask is None or seed is None:
        return None
    remap = str(doc.get("remap") or "off")
    return str(fold), str(model), str(mask), int(seed), remap


def _map50_95(doc: dict) -> float | None:
    metrics = doc.get("metrics_val") or {}
    if "mAP50_95" in metrics:
        return float(metrics["mAP50_95"])
    for key, value in metrics.items():
        text = str(key)
        if "mAP50-95" in text or "mAP50_95" in text:
            return float(value)
    raw = doc.get("mAP50_95")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return None


def _load_results(dirs: list[Path]) -> list[dict]:
    docs = []
    for path in dirs:
        path = Path(path)
        files = [path] if path.is_file() else []
        if path.is_dir():
            direct = path / "result.json"
            if direct.is_file():
                files.append(direct)
            files.extend(sorted(path.glob("*/result.json")))
        for item in files:
            docs.append(json.loads(Path(item).read_text(encoding="utf-8")))
    return docs


def _bdd(results: list[dict]) -> dict:
    d1: list[float] = []
    d4_on: list[dict] = []
    for doc in results:
        value = _map50_95(doc)
        if value is None:
            continue
        model = str(doc.get("model") or "").lower()
        exp = doc.get("experiment") or {}
        job = str(exp.get("job") or "")
        mask = exp.get("ignore_mask")
        if mask is None and "mask" in doc:
            mask = doc.get("mask") == "on"
        if model in _D1 or job.startswith("d1"):
            d1.append(value)
        elif not model and not job and isinstance(doc.get("mAP50_95"), (int, float)):
            d1.append(value)
        elif model in _D4 or job.startswith("d4"):
            if mask is True or mask == "on":
                d4_on.append({"map50_95": value, "job": job or model, "fold": exp.get("fold_train")})
    d1_value = float(np.mean(d1)) if d1 else None
    guard = False
    if d1_value is not None and d4_on:
        guard = all(item["map50_95"] >= d1_value - 0.005 for item in d4_on)
    return {"d1_map50_95": d1_value, "d4_mask_on": d4_on, "guard": guard}


def _pick(groups: list[dict], fold: str, mask: str, role: str, remap: str | None) -> dict | None:
    found = []
    for group in groups:
        model = str(group["model"]).lower()
        if group["fold"] != fold or group["mask"] != mask:
            continue
        if role == "d4" and model not in _D4:
            continue
        if role == "d1" and model not in _D1:
            continue
        if remap is not None and group["remap"] != remap:
            continue
        found.append(group)
    if not found:
        return None
    if role == "d4" and remap is None:
        turned_on = [g for g in found if g["remap"] == "on"]
        if turned_on:
            return turned_on[0]
    return found[0]


def per_class_report(groups: list[dict]) -> dict:
    """Per-class AP for remap off, on, and rider-only. Off and on are always present."""
    rows: dict[str, list] = {"off": [], "on": [], "rider-only": []}
    for group in groups:
        remap = group.get("remap")
        if remap not in rows:
            continue
        row = {
            "fold": group.get("fold"),
            "model": group.get("model"),
            "mask": group.get("mask"),
            "seeds": list(group.get("seeds") or []),
            "per_class_ap": dict(group.get("per_class_ap") or {}),
        }
        if group.get("per_class_ap_own_tp_scaled"):
            row["per_class_ap_own_tp_scaled"] = dict(group["per_class_ap_own_tp_scaled"])
        rows[remap].append(row)
    return {
        "per_class_ap_remap_off": rows["off"],
        "per_class_ap_remap_on": rows["on"],
        "per_class_ap_remap_rider_only": rows["rider-only"],
    }


def build_report(scores: list[tuple[dict, Path]], *, group_by: list[str], bootstrap: int, seed: int, results: list[dict]) -> dict:
    _require_score_model(scores)
    buckets: dict[tuple, list] = {}
    skipped = []
    for doc, path in scores:
        meta = _meta(doc)
        if meta is None:
            skipped.append(str(path))
            continue
        fold, model, mask, seed_i, remap = meta
        fields = {"fold": fold, "model": model, "mask": mask, "remap": remap}
        key = tuple(fields[name] for name in group_by if name in fields)
        key = key + (("remap", remap),)
        buckets.setdefault(key, []).append((seed_i, list(doc.get("per_frame") or []), fields))

    groups = []
    rng_groups = np.random.default_rng(seed)
    for key in sorted(buckets, key=lambda item: tuple(str(x) for x in item)):
        items = sorted(buckets[key], key=lambda item: item[0])
        fields = items[0][2]
        seed_frames = [frames for _seed_i, frames, _fields in items]
        aligned = _align(seed_frames)
        aps = [_ap(frames) for frames in seed_frames]
        mean_ap = float(np.mean(aps)) if aps else None
        std_ap = float(np.std(np.asarray(aps, dtype=float))) if aps else None
        boot = _boot_mean(aligned, rng_groups, bootstrap) if aligned and aligned[0] else []
        per_class = {}
        per_class_own = {}
        for cls in CLASSES:
            per_class[cls] = float(np.mean([_ap(frames, cls) for frames in seed_frames])) if seed_frames else None
            per_class_own[cls] = (
                float(np.mean([_ap(frames, cls, own_tp_scaled=True) for frames in seed_frames]))
                if seed_frames else None
            )
        by_source = {}
        for src in SOURCES:
            vals = []
            for frames in seed_frames:
                subset = [fr for fr in frames if fr.get("source") == src]
                vals.append(_ap(subset) if subset else None)
            present = [v for v in vals if v is not None]
            by_source[src] = float(np.mean(present)) if present else None
        groups.append({
            **fields,
            "seeds": [s for s, _f, _fields in items],
            "ap_mean": mean_ap,
            "ap_seed_std": std_ap,
            "ap_ci95": _ci(boot) if boot else [None, None],
            "per_class_ap": per_class,
            "per_class_ap_own_tp_scaled": per_class_own,
            "ap_by_source": by_source,
            "_seeds_frames": seed_frames,
        })

    folds = sorted({g["fold"] for g in groups})
    paired_remap = {}
    paired_raw = {}
    paired_mask_off = {}
    paired_mask_gap = {}

    def empty_pair() -> dict:
        return {"mean": None, "ci95": [None, None], "ci_above_zero": False}

    for fold in ("A", "B"):
        rng = np.random.default_rng(seed)
        d4 = _pick(groups, fold, "on", "d4", None)
        d4_off = _pick(groups, fold, "off", "d4", None)
        d1_on = _pick(groups, fold, "on", "d1", "on")
        d1_off = _pick(groups, fold, "on", "d1", "off")
        if d4 and d1_on:
            paired_remap[fold] = _boot_diff(d4["_seeds_frames"], d1_on["_seeds_frames"], rng, bootstrap)
        else:
            paired_remap[fold] = empty_pair()
        rng_raw = np.random.default_rng(seed)
        if d4 and d1_off:
            paired_raw[fold] = _boot_diff(d4["_seeds_frames"], d1_off["_seeds_frames"], rng_raw, bootstrap)
        else:
            paired_raw[fold] = empty_pair()
        rng_off = np.random.default_rng(seed)
        if d4_off and d1_on:
            paired_mask_off[fold] = _boot_diff(d4_off["_seeds_frames"], d1_on["_seeds_frames"], rng_off, bootstrap)
        else:
            paired_mask_off[fold] = empty_pair()
        rng_gap = np.random.default_rng(seed)
        if d4 and d4_off:
            paired_mask_gap[fold] = _boot_diff(d4["_seeds_frames"], d4_off["_seeds_frames"], rng_gap, bootstrap)
        else:
            paired_mask_gap[fold] = empty_pair()

    pending = [fold for fold in ("A", "B") if paired_remap[fold]["mean"] is None]
    pending_fold = pending[0] if len(pending) == 1 else None

    ablation = {}
    for fold in folds:
        on = _pick(groups, fold, "on", "d4", None)
        off = _pick(groups, fold, "off", "d4", None)
        on_ap = None if on is None else on["ap_mean"]
        off_ap = None if off is None else off["ap_mean"]
        ablation[fold] = {
            "mask_on_ap": on_ap,
            "mask_off_ap": off_ap,
            "mask_on_ge_mask_off": bool(on_ap is not None and off_ap is not None and on_ap >= off_ap),
        }

    bdd = _bdd(results)
    both = all(paired_remap.get(fold, {}).get("ci_above_zero") for fold in ("A", "B"))
    decision = {
        "accept": bool(both and bdd["guard"] and pending_fold is None),
        "pending_fold": pending_fold,
        "mask_on_ci_above_zero": {fold: bool(paired_remap.get(fold, {}).get("ci_above_zero")) for fold in ("A", "B")},
        "paired_d4_minus_d1remap": paired_remap,
        "paired_mask_off_minus_d1": paired_mask_off,
        "paired_mask_on_minus_mask_off": paired_mask_gap,
        "paired_d4_minus_d1raw": paired_raw,
        "bdd_guard": bdd["guard"],
        "bdd_map50_95": {"d1": bdd["d1_map50_95"], "d4_mask_on": bdd["d4_mask_on"]},
        "mask_ablation": ablation,
        "mask_ablation_pass": bool(ablation.get("A", {}).get("mask_on_ge_mask_off") and ablation.get("B", {}).get("mask_on_ge_mask_off")),
    }
    public = []
    for group in groups:
        item = dict(group)
        item.pop("_seeds_frames", None)
        public.append(item)
    classes = per_class_report(public)
    return {
        "schema": "a73-fold-ap-v1",
        "scoring_method": "score-model",
        "group_by": group_by,
        "bootstrap": bootstrap,
        "seed": seed,
        "groups": public,
        "per_class_ap_remap_off": classes["per_class_ap_remap_off"],
        "per_class_ap_remap_on": classes["per_class_ap_remap_on"],
        "per_class_ap_remap_rider_only": classes["per_class_ap_remap_rider_only"],
        "decision": decision,
        "skipped": skipped,
    }


def _bicycle_tp(frames: list[dict]) -> int:
    total = 0
    for fr in frames:
        for lab, flag in zip(fr.get("label") or [], fr.get("tp") or []):
            if lab == "bicycle" and flag:
                total += 1
    return total


def _mean_or_none(values: list) -> float | None:
    if not values or any(value is None for value in values):
        return None
    return float(np.mean(values))


def bicycle_summary(frames_list: list[list[dict]]) -> dict:
    tps: list[int] = []
    fns: list[int | None] = []
    truths: list[int | None] = []
    for frames in frames_list:
        tp = _bicycle_tp(frames)
        n_truth = _class_truth_denom(frames, "bicycle")
        tps.append(tp)
        truths.append(n_truth)
        fns.append(None if n_truth is None else max(0, int(n_truth) - tp))
    return {
        "tp_mean": _mean_or_none(tps),
        "fn_mean": _mean_or_none(fns),
        "n_truth_mean": _mean_or_none(truths),
    }


def _boot_bicycle_diff(
    left: list[list[dict]], right: list[list[dict]], rng: np.random.Generator, draws: int
) -> dict:
    aligned = _align(list(left) + list(right))
    n_left = len(left)
    left_a, right_a = aligned[:n_left], aligned[n_left:]
    empty = {"mean": None, "ci95": [None, None]}
    if not left_a or not left_a[0]:
        return {"tp": empty, "fn": empty}
    n = len(left_a[0])
    idx = np.arange(n)
    tp_diffs: list[float] = []
    fn_diffs: list[float] = []

    def side(groups: list[list[dict]], sample) -> tuple[float, float]:
        tps = []
        fns = []
        for frames in groups:
            sampled = [frames[i] for i in sample]
            tp = _bicycle_tp(sampled)
            denom = _class_truth_denom(sampled, "bicycle")
            tps.append(tp)
            fns.append(0 if denom is None else max(0, int(denom) - tp))
        return float(np.mean(tps)), float(np.mean(fns))

    for _ in range(draws):
        sample = rng.choice(idx, size=n, replace=True)
        left_tp, left_fn = side(left_a, sample)
        right_tp, right_fn = side(right_a, sample)
        tp_diffs.append(left_tp - right_tp)
        fn_diffs.append(left_fn - right_fn)

    def pack(diffs: list[float]) -> dict:
        return {"mean": float(np.mean(diffs)), "ci95": _ci(diffs)}

    return {"tp": pack(tp_diffs), "fn": pack(fn_diffs)}


def paired_series_report(
    tagged_docs: list[dict],
    *,
    left: str,
    rights: list[str],
    bootstrap: int,
    seed: int,
    classes: tuple[str, ...] = CLASSES,
) -> dict:
    """Corrected per-class AP and bicycle TP/FN, with paired bootstrap CIs of left minus each right."""
    buckets: dict[str, list] = {}
    for doc in tagged_docs:
        key = str(doc["tag"])
        buckets.setdefault(key, []).append((int(doc.get("seed") or 0), list(doc.get("per_frame") or [])))
    series: dict[str, list[list[dict]]] = {}
    for key, items in buckets.items():
        items.sort(key=lambda item: item[0])
        series[key] = [frames for _seed_i, frames in items]
    left_frames = series.get(left) or []

    def ap_mean(frames_list: list[list[dict]], cls: str | None = None) -> float | None:
        if not frames_list:
            return None
        return float(np.mean([_ap(frames, cls) for frames in frames_list]))

    overall = {left: {"ap": ap_mean(left_frames)}}
    bicycle = {left: bicycle_summary(left_frames)}
    per_class = {cls: {left: {"ap": ap_mean(left_frames, cls)}} for cls in classes}
    for index, right in enumerate(rights):
        right_frames = series.get(right) or []
        rng = np.random.default_rng(seed + index * 1009)
        overall[right] = {
            "ap": ap_mean(right_frames),
            "left_minus_right": _boot_diff(left_frames, right_frames, rng, bootstrap),
        }
        rng_bike = np.random.default_rng(seed + index * 1009 + 17)
        bicycle[right] = {
            **bicycle_summary(right_frames),
            "left_minus_right": _boot_bicycle_diff(left_frames, right_frames, rng_bike, bootstrap),
        }
        for cls_i, cls in enumerate(classes):
            rng_cls = np.random.default_rng(seed + 50 + index * 1009 + cls_i)
            per_class[cls][right] = {
                "ap": ap_mean(right_frames, cls),
                "left_minus_right": _boot_diff(left_frames, right_frames, rng_cls, bootstrap, cls=cls),
            }
    return {
        "left": left,
        "note": "With D4 weights use rider-only (pedestrian->rider kept, bicycle->motorcycle off).",
        "overall": overall,
        "per_class": per_class,
        "bicycle": bicycle,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, nargs="+", required=True)
    ap.add_argument("--group-by", default="fold,model,mask")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--results", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    ER.refuse_overwrite(args.out)
    group_by = [part.strip() for part in str(args.group_by).split(",") if part.strip()]
    loaded = []
    for path in args.scores:
        loaded.append((json.loads(Path(path).read_text(encoding="utf-8")), Path(path)))
    doc = build_report(
        loaded,
        group_by=group_by,
        bootstrap=int(args.bootstrap),
        seed=int(args.seed),
        results=_load_results(list(args.results)),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(args.out) + ".partial")
    partial.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    partial.replace(args.out)
    print(json.dumps({"wrote": str(args.out), "accept": doc["decision"]["accept"]}))
    print(json.dumps(per_class_report(doc["groups"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
