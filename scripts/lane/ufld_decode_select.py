#!/usr/bin/env python3
"""UFLD decode robustness selection (protocol ufld_decode_protocol_v1).

Subcommands:
  prepare      — sample CULane images + E10/E11 lane_ufld manifest (exclude diagnosis sample)
  pc-logits    — PC replica logits (cv2 INTER_LINEAR, ORT CPU) → npz per item
  score        — parity + F1 selection → selection.json / summary.md
  test-sample  — final parity-gate sample from test (exclude validation v1 ids)

Offline research only — not a safety system.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_LANE_SCRIPTS = Path(__file__).resolve().parent
if str(_LANE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_LANE_SCRIPTS))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phone_pipeline_pc import (  # noqa: E402
    GRID,
    LANES,
    MEAN,
    ROWS,
    STD,
    ufld_decode_logits,
)

def _phone_parity_path() -> Path:
    """validation v1 matcher; env PHONE_PARITY_PY, else the Windows or WSL path of the proto worktree."""
    env = os.environ.get("PHONE_PARITY_PY")
    cands = [Path(env)] if env else []
    cands += [Path("E:/wt_cursor_proto/scripts/validation/phone_parity.py"),
              Path("/mnt/e/wt_cursor_proto/scripts/validation/phone_parity.py")]
    for c in cands:
        if c.is_file():
            return c
    return cands[0]


PHONE_PARITY_PATH = _phone_parity_path()
GATE_TAUS = (0.2, 0.3, 0.4, 0.5)
F1_MARGIN = 0.005
NOTE = "offline research analysis; not a real-vehicle safety system"

# Tie order (simplest first): D0 < D1 < D2 largest-tau … < D2 smallest-tau < R1
TIE_RANK = {
    "D0": 0,
    "D1": 1,
    "D2_0.5": 2,
    "D2_0.4": 3,
    "D2_0.3": 4,
    "D2_0.2": 5,
    "R1": 6,
}


def flat_id(rel_path: str) -> str:
    p = Path(rel_path.replace("\\", "/"))
    stem_path = str(p.with_suffix("")).replace("\\", "/")
    return stem_path.replace("/", "__")


def deterministic_sample(candidates: list[str], n: int, seed: int) -> list[str]:
    """Sort candidates, sample n without replacement, return sorted selection."""
    ids = sorted(candidates)
    if not ids:
        return []
    take = min(int(n), len(ids))
    if take <= 0:
        return []
    if take == len(ids):
        return ids
    rng = np.random.default_rng(int(seed))
    chosen_idx = rng.choice(len(ids), size=take, replace=False)
    return sorted(ids[int(i)] for i in chosen_idx)


def parse_exclude_seed_sample(spec: str) -> tuple[int, int]:
    """Parse ``seed:n`` e.g. ``17:300``."""
    seed_s, n_s = spec.split(":", 1)
    return int(seed_s), int(n_s)


def read_culane_fields(culane_root: Path, split: str) -> list[str]:
    list_path = culane_root / "list" / f"{split}.txt"
    if not list_path.is_file():
        raise FileNotFoundError(list_path)
    fields: list[str] = []
    for raw in list_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip().replace("\\", "/")
        if not stripped or stripped.startswith("#"):
            continue
        fields.append(stripped.split()[0].lstrip("/"))
    if not fields:
        raise ValueError(f"empty list: {list_path}")
    return fields


def sample_excluding_seed_sample(
    candidates: list[str],
    *,
    n: int,
    seed: int,
    exclude_seed: int,
    exclude_n: int,
) -> tuple[list[str], list[str]]:
    """Return (selected, excluded_diagnosis). Selected has no overlap with diagnosis sample."""
    excluded = deterministic_sample(candidates, exclude_n, exclude_seed)
    excluded_set = set(excluded)
    remaining = [c for c in candidates if c not in excluded_set]
    selected = deterministic_sample(remaining, n, seed)
    return selected, excluded


def sample_excluding_ids(
    candidates: list[str],
    *,
    n: int,
    seed: int,
    exclude_rels: set[str],
) -> list[str]:
    remaining = [c for c in candidates if c not in exclude_rels]
    return deterministic_sample(remaining, n, seed)


def candidate_decode(name: str) -> str:
    if name == "D0":
        return "full"
    if name == "D1":
        return "local1"
    if name.startswith("D2_"):
        return f"gate:{name.split('_', 1)[1]}"
    if name == "R1":
        raise ValueError("R1 has no fixed decode; uses best D* decoder")
    raise ValueError(name)


def decoder_candidates() -> list[str]:
    return ["D0", "D1"] + [f"D2_{t}" for t in GATE_TAUS]


def apply_selection_rule(
    rows: list[dict[str, Any]],
    *,
    f1_d0: float,
) -> dict[str, Any]:
    """Highest parity among F1 >= F1(D0)-0.005; ties → simplest (TIE_RANK)."""
    floor = float(f1_d0) - F1_MARGIN
    eligible = [r for r in rows if r.get("f1") is not None and float(r["f1"]) >= floor]
    if not eligible:
        return {
            "selected": None,
            "reason": "no_candidate_meets_f1_floor",
            "f1_floor": floor,
            "eligible": [],
        }
    best_parity = max(float(r["parity"]) for r in eligible)
    tied = [r for r in eligible if float(r["parity"]) == best_parity]
    tied.sort(key=lambda r: TIE_RANK.get(str(r["name"]), 99))
    chosen = tied[0]
    return {
        "selected": chosen["name"],
        "decode": chosen.get("decode"),
        "parity": chosen["parity"],
        "f1": chosen["f1"],
        "f1_floor": floor,
        "eligible": [r["name"] for r in eligible],
        "tie_break": [r["name"] for r in tied],
        "reason": "max_parity_then_simplest",
    }


# --- validation v1 lane matcher, copied verbatim (logic) from wt_cursor_proto scripts/validation/phone_parity.py
# (commit e70dbef): importing that module here collides with this worktree's own `adas_baselines` package.
_LANE_Y_STEP = 10
_LANE_MIN_ROWS = 5
_LANE_MATCH_PX = 2.0


def _lane_x_at_y(points, y: float):
    if len(points) < 2:
        return None
    pts = sorted(((float(p[0]), float(p[1])) for p in points), key=lambda t: t[1])
    if y < pts[0][1] or y > pts[-1][1]:
        return None
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if (y0 <= y <= y1) or (y1 <= y <= y0):
            if y1 == y0:
                return x0
            return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return None


def _lane_pair_cost(phone_lane, replica_lane) -> float:
    import math

    if not len(phone_lane) or not len(replica_lane):
        return float("inf")
    pys = [float(p[1]) for p in phone_lane]
    rys = [float(p[1]) for p in replica_lane]
    y_lo, y_hi = max(min(pys), min(rys)), min(max(pys), max(rys))
    if y_hi < y_lo:
        return float("inf")
    y = int(math.ceil(y_lo / _LANE_Y_STEP) * _LANE_Y_STEP)
    diffs = []
    while y <= y_hi + 1e-9:
        xp, xr = _lane_x_at_y(phone_lane, float(y)), _lane_x_at_y(replica_lane, float(y))
        if xp is not None and xr is not None:
            diffs.append(abs(xp - xr))
        y += _LANE_Y_STEP
    return float(sum(diffs) / len(diffs)) if len(diffs) >= _LANE_MIN_ROWS else float("inf")


def match_lanes_v1(phone_lanes, replica_lanes, match_px: float = _LANE_MATCH_PX) -> dict:
    import math

    from scipy.optimize import linear_sum_assignment

    n_p, n_r = len(phone_lanes), len(replica_lanes)
    if n_r == 0:
        return {"matched": 0, "replica_lanes": 0, "phone_lanes": n_p, "match_rate": 1.0, "mean_abs_dx": []}
    if n_p == 0:
        return {"matched": 0, "replica_lanes": n_r, "phone_lanes": 0, "match_rate": 0.0, "mean_abs_dx": []}
    cost = np.full((n_p, n_r), 1e9, dtype=np.float64)
    for i in range(n_p):
        for j in range(n_r):
            c = _lane_pair_cost(phone_lanes[i], replica_lanes[j])
            cost[i, j] = c if math.isfinite(c) else 1e9
    ri, cj = linear_sum_assignment(cost)
    dxs = [float(cost[i, j]) for i, j in zip(ri, cj) if cost[i, j] <= match_px]
    return {"matched": len(dxs), "replica_lanes": n_r, "phone_lanes": n_p, "match_rate": len(dxs) / n_r, "mean_abs_dx": dxs}


def _load_match_lanes():
    return match_lanes_v1


def lanes_to_lists(lanes: list[dict[str, Any]]) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    for item in lanes:
        pts = np.asarray(item["pts"], dtype=np.float64)
        out.append([[float(x), float(y)] for x, y in pts])
    return out


def decode_logits_to_lane_lists(
    logits: np.ndarray,
    decode: str,
    *,
    top: int = 0,
    ch: int = 590,
    W: int = 1640,
) -> tuple[list[list[list[float]]], int]:
    dropped: list[int] = []
    lanes = ufld_decode_logits(logits, decode, top, ch, W, dropped_out=dropped)
    return lanes_to_lists(lanes), int(dropped[0] if dropped else 0)


def load_phone_logits_bin(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float32)
    expected = (GRID + 1) * ROWS * LANES
    if raw.size != expected:
        raise ValueError(f"{path}: expected {expected} floats, got {raw.size}")
    return raw.reshape(GRID + 1, ROWS, LANES)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# prepare / test-sample
# ---------------------------------------------------------------------------


def cmd_prepare(args: argparse.Namespace) -> int:
    culane_root = Path(args.culane_root)
    out = Path(args.out)
    split = args.split
    fields = read_culane_fields(culane_root, split)
    exclude_seed, exclude_n = parse_exclude_seed_sample(args.exclude_seed_sample)
    selected, excluded = sample_excluding_seed_sample(
        fields,
        n=args.n,
        seed=args.seed,
        exclude_seed=exclude_seed,
        exclude_n=exclude_n,
    )
    set_name = f"culane_{split}_ufld_decode"
    set_dir = out
    img_dir = set_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    sample_ids: dict[str, str] = {}
    for rel in selected:
        src = culane_root / rel
        if not src.is_file():
            raise FileNotFoundError(src)
        fid = flat_id(rel)
        ext = Path(rel).suffix or ".jpg"
        dest_rel = f"img/{fid}{ext}"
        shutil.copy2(src, set_dir / dest_rel)
        sample_ids[fid] = rel
        items.append({"id": fid, "file": dest_rel, "tasks": ["lane_ufld"]})
    manifest = {"set": set_name, "items": items}
    write_json(set_dir / "manifest.json", manifest)
    write_json(set_dir / "sample_ids.json", sample_ids)
    write_json(
        set_dir / "sample_meta.json",
        {
            "split": split,
            "n": len(selected),
            "seed": args.seed,
            "exclude_seed_sample": args.exclude_seed_sample,
            "excluded_n": len(excluded),
            "note": NOTE,
        },
    )
    print(json.dumps({"out": str(set_dir), "n": len(items), "excluded_n": len(excluded)}, indent=2))
    return 0


def cmd_test_sample(args: argparse.Namespace) -> int:
    culane_root = Path(args.culane_root)
    out = Path(args.out)
    split = args.split
    fields = read_culane_fields(culane_root, split)
    exclude_payload = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
    # sample_ids.json: id -> rel path
    if isinstance(exclude_payload, dict):
        exclude_rels = {str(v).replace("\\", "/").lstrip("/") for v in exclude_payload.values()}
    else:
        exclude_rels = {str(x).replace("\\", "/").lstrip("/") for x in exclude_payload}
    selected = sample_excluding_ids(fields, n=args.n, seed=args.seed, exclude_rels=exclude_rels)
    set_name = f"culane_{split}_ufld_decode_gate"
    set_dir = out
    img_dir = set_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    sample_ids: dict[str, str] = {}
    for rel in selected:
        src = culane_root / rel
        if not src.is_file():
            raise FileNotFoundError(src)
        fid = flat_id(rel)
        ext = Path(rel).suffix or ".jpg"
        dest_rel = f"img/{fid}{ext}"
        shutil.copy2(src, set_dir / dest_rel)
        sample_ids[fid] = rel
        items.append({"id": fid, "file": dest_rel, "tasks": ["lane_ufld"]})
    write_json(set_dir / "manifest.json", {"set": set_name, "items": items})
    write_json(set_dir / "sample_ids.json", sample_ids)
    write_json(
        set_dir / "sample_meta.json",
        {
            "split": split,
            "n": len(selected),
            "seed": args.seed,
            "exclude": str(args.exclude),
            "excluded_n": len(exclude_rels),
            "note": NOTE,
        },
    )
    print(json.dumps({"out": str(set_dir), "n": len(items)}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# pc-logits
# ---------------------------------------------------------------------------


def cmd_pc_logits(args: argparse.Namespace) -> int:
    import cv2
    import onnxruntime as ort

    work = Path(args.dir)
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    onnx_path = Path(args.onnx)
    out_dir = work / "pc_logits"
    out_dir.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    for item in manifest["items"]:
        iid = item["id"]
        img_path = work / item["file"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"failed to decode image: {img_path}")
        h, w = img.shape[:2]
        top, ch = 0, h
        crop = img[top : top + ch]
        x = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (800, 288), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        ) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = sess.run(None, {"images": x})[0].reshape(GRID + 1, ROWS, LANES)
        np.savez_compressed(out_dir / f"{iid}.npz", logits=logits.astype(np.float32))
    print(json.dumps({"pc_logits": str(out_dir), "n": len(manifest["items"])}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def _parse_f1_json_args(values: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in values or []:
        name, path_s = spec.split("=", 1)
        path = Path(path_s)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "f_measure" in payload:
            f1 = float(payload["f_measure"])
        elif isinstance(payload, dict) and "f1" in payload:
            f1 = float(payload["f1"])
        elif isinstance(payload, dict) and "overall" in payload:
            overall = payload["overall"]
            f1 = float(overall["f_measure"] if isinstance(overall, dict) else overall)
        else:
            f1 = float(payload)
        out[name] = f1
    return out


def _load_pc_logits(work: Path, iid: str) -> np.ndarray:
    path = work / "pc_logits" / f"{iid}.npz"
    data = np.load(path)
    return np.asarray(data["logits"], dtype=np.float32)


def _phone_logit_path(logits_dir: Path, iid: str) -> Path:
    for name in (f"{iid}.bin", f"{iid}.npz"):
        p = logits_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"missing phone logits for {iid} under {logits_dir}")


def _load_any_logits(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        return np.asarray(np.load(path)["logits"], dtype=np.float32)
    return load_phone_logits_bin(path)


def _score_pair(
    *,
    match_lanes,
    pc_logits: np.ndarray,
    phone_logits: np.ndarray,
    decode: str,
    top: int,
    ch: int,
    W: int,
) -> dict[str, Any]:
    pc_lanes, pc_drop = decode_logits_to_lane_lists(pc_logits, decode, top=top, ch=ch, W=W)
    ph_lanes, ph_drop = decode_logits_to_lane_lists(phone_logits, decode, top=top, ch=ch, W=W)
    m = match_lanes(ph_lanes, pc_lanes)
    return {
        "matched": m["matched"],
        "replica_lanes": m["replica_lanes"],
        "phone_lanes": m["phone_lanes"],
        "match_rate": m["match_rate"],
        "rows_dropped_pc": pc_drop,
        "rows_dropped_phone": ph_drop,
    }


def cmd_score(args: argparse.Namespace) -> int:
    work = Path(args.dir)
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    phone_results = json.loads(Path(args.phone_results).read_text(encoding="utf-8"))
    phone_by_id = {it["id"]: it for it in phone_results.get("items", phone_results if isinstance(phone_results, list) else [])}
    phone_logits_dir = Path(args.phone_logits)
    f1_map = _parse_f1_json_args(args.f1_json)
    match_lanes = _load_match_lanes()

    # Optional cv2 phone results/logits for R1
    phone_results_cv2 = None
    phone_logits_cv2 = None
    if args.phone_results_cv2:
        phone_results_cv2 = json.loads(Path(args.phone_results_cv2).read_text(encoding="utf-8"))
    if args.phone_logits_cv2:
        phone_logits_cv2 = Path(args.phone_logits_cv2)

    items = manifest["items"]
    # Infer geometry from first image size if present in results; CULane default otherwise
    top, ch, W = 0, 590, 1640

    def aggregate(decode: str, logits_dir: Path, results_blob: dict[str, Any] | None) -> dict[str, Any]:
        matched = 0
        replica = 0
        rows_pc = 0
        rows_ph = 0
        n = 0
        by_id = {}
        if results_blob is not None:
            by_id = {it["id"]: it for it in results_blob.get("items", [])}
        for item in items:
            iid = item["id"]
            pc = _load_pc_logits(work, iid)
            ph = _load_any_logits(_phone_logit_path(logits_dir, iid))
            # Prefer dumped logits; results only used for presence checks
            _ = by_id.get(iid) or phone_by_id.get(iid)
            one = _score_pair(
                match_lanes=match_lanes,
                pc_logits=pc,
                phone_logits=ph,
                decode=decode,
                top=top,
                ch=ch,
                W=W,
            )
            matched += int(one["matched"])
            replica += int(one["replica_lanes"])
            rows_pc += int(one["rows_dropped_pc"])
            rows_ph += int(one["rows_dropped_phone"])
            n += 1
        rate = (matched / replica) if replica else 1.0
        return {
            "parity": rate,
            "matched": matched,
            "replica_lanes": replica,
            "n_images": n,
            "rows_dropped_pc": rows_pc,
            "rows_dropped_phone": rows_ph,
        }

    rows: list[dict[str, Any]] = []
    for name in decoder_candidates():
        decode = candidate_decode(name)
        stats = aggregate(decode, phone_logits_dir, phone_results)
        rows.append(
            {
                "name": name,
                "decode": decode,
                "parity": stats["parity"],
                "f1": f1_map.get(name),
                "matched": stats["matched"],
                "replica_lanes": stats["replica_lanes"],
                "n_images": stats["n_images"],
                "rows_dropped_pc": stats["rows_dropped_pc"],
                "rows_dropped_phone": stats["rows_dropped_phone"],
            }
        )

    f1_d0 = f1_map.get("D0")
    if f1_d0 is None:
        raise ValueError("--f1-json must include D0=… for the F1 floor")

    pre = apply_selection_rule(rows, f1_d0=float(f1_d0))
    best_name = pre["selected"]
    if best_name is None:
        raise RuntimeError("no eligible decoder before R1")
    best_decode = candidate_decode(best_name)

    # R1: phone cv2-resize logits + best decoder
    if phone_logits_cv2 is not None:
        r1_stats = aggregate(best_decode, phone_logits_cv2, phone_results_cv2)
        rows.append(
            {
                "name": "R1",
                "decode": best_decode,
                "parity": r1_stats["parity"],
                "f1": f1_map.get("R1", f1_map.get(best_name)),
                "matched": r1_stats["matched"],
                "replica_lanes": r1_stats["replica_lanes"],
                "n_images": r1_stats["n_images"],
                "rows_dropped_pc": r1_stats["rows_dropped_pc"],
                "rows_dropped_phone": r1_stats["rows_dropped_phone"],
                "best_decoder_for_r1": best_name,
            }
        )

    selection = apply_selection_rule(rows, f1_d0=float(f1_d0))
    payload = {
        "schema": "quan-ufld-decode-selection-v1",
        "protocol": "ufld_decode_protocol_v1",
        "candidates": rows,
        "pre_r1_selection": pre,
        "selection": selection,
        "f1": f1_map,
        "note": NOTE,
    }
    write_json(work / "selection.json", payload)

    lines = [
        "# UFLD decode selection",
        "",
        f"Selected: **{selection.get('selected')}** (decode `{selection.get('decode')}`)",
        "",
        f"- F1 floor: F1(D0) - {F1_MARGIN} = {selection.get('f1_floor')}",
        f"- Eligible: {selection.get('eligible')}",
        f"- Tie order among max parity: {selection.get('tie_break')}",
        "",
        "| name | decode | parity | F1 | rows_dropped_phone |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        f1 = r.get("f1")
        f1_s = f"{f1:.4f}" if f1 is not None else "—"
        lines.append(
            f"| {r['name']} | `{r.get('decode')}` | {float(r['parity']):.4f} | {f1_s} | {r.get('rows_dropped_phone')} |"
        )
    lines.extend(["", f"_{NOTE}_", ""])
    (work / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"selection": selection, "out": str(work / "selection.json")}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Sample CULane + E10/E11 lane_ufld manifest")
    prep.add_argument("--culane-root", type=Path, required=True)
    prep.add_argument("--split", choices=("val", "test"), default="val")
    prep.add_argument("--n", type=int, default=200)
    prep.add_argument("--seed", type=int, default=18)
    prep.add_argument("--exclude-seed-sample", default="17:300", help="seed:n diagnosis sample to exclude")
    prep.add_argument("--out", type=Path, required=True)

    pc = sub.add_parser("pc-logits", help="Write PC replica logits npz")
    pc.add_argument("--onnx", type=Path, required=True)
    pc.add_argument("--dir", type=Path, required=True)

    sc = sub.add_parser("score", help="Score candidates and apply selection rule")
    sc.add_argument("--dir", type=Path, required=True)
    sc.add_argument("--phone-results", type=Path, required=True)
    sc.add_argument("--phone-logits", type=Path, required=True)
    sc.add_argument("--phone-results-cv2", type=Path, default=None)
    sc.add_argument("--phone-logits-cv2", type=Path, default=None)
    sc.add_argument(
        "--f1-json",
        action="append",
        default=[],
        help="name=path (repeatable); path JSON with f_measure/f1 or a bare float",
    )

    ts = sub.add_parser("test-sample", help="Sample test images excluding validation v1 ids")
    ts.add_argument("--culane-root", type=Path, required=True)
    ts.add_argument("--split", choices=("test", "val"), default="test")
    ts.add_argument("--n", type=int, default=200)
    ts.add_argument("--seed", type=int, default=19)
    ts.add_argument("--exclude", type=Path, required=True, help="validation v1 sample_ids.json")
    ts.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "pc-logits":
        return cmd_pc_logits(args)
    if args.cmd == "score":
        return cmd_score(args)
    if args.cmd == "test-sample":
        return cmd_test_sample(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
