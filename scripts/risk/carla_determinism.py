"""Compare two FCW capture dirs on the pre-ego_braking prefix (no CARLA).

Checks gap, ego speed, target speed, and ped_lateral_m with absolute tolerance 1e-3.
Usable for pass1-vs-pass1 and pass1-vs-pass2 (prefix before braking must match).

  python scripts/risk/carla_determinism.py --a <dir> --b <dir> --out <report.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


FIELDS = ("gt_gap_m", "gt_speed_mps", "lead_speed_mps", "ped_lateral_m")
DEFAULT_TOL = 1e-3


def load_frames_by_episode(capture_dir: Path) -> dict[str, list[dict]]:
    path = Path(capture_dir) / "frames.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing frames.jsonl in {capture_dir}")
    out: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out.setdefault(str(row["episode"]), []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: (float(r.get("t_s", 0.0)), str(r.get("frame_id", ""))))
    return out


def prefix_before_ego_braking(rows: list[dict]) -> list[dict]:
    """Rows until (not including) the first frame with ego_braking true."""
    out: list[dict] = []
    for row in rows:
        if row.get("ego_braking"):
            break
        out.append(row)
    return out


def _close(a, b, tol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def compare_capture_dirs(
    dir_a: Path,
    dir_b: Path,
    tol: float = DEFAULT_TOL,
) -> dict:
    """Compare pre-ego_braking prefixes; return a JSON-serialisable report."""
    eps_a = load_frames_by_episode(dir_a)
    eps_b = load_frames_by_episode(dir_b)
    names = sorted(set(eps_a) | set(eps_b))
    episodes: list[dict] = []
    n_mismatch = 0
    n_ok = 0

    for name in names:
        if name not in eps_a or name not in eps_b:
            episodes.append({
                "episode": name,
                "ok": False,
                "error": "missing_episode",
                "in_a": name in eps_a,
                "in_b": name in eps_b,
            })
            n_mismatch += 1
            continue
        pa = prefix_before_ego_braking(eps_a[name])
        pb = prefix_before_ego_braking(eps_b[name])
        if len(pa) != len(pb):
            episodes.append({
                "episode": name,
                "ok": False,
                "error": "prefix_length",
                "len_a": len(pa),
                "len_b": len(pb),
            })
            n_mismatch += 1
            continue
        diffs: list[dict] = []
        for i, (ra, rb) in enumerate(zip(pa, pb)):
            for field in FIELDS:
                if field not in ra and field not in rb:
                    continue
                va, vb = ra.get(field), rb.get(field)
                if not _close(va, vb, tol):
                    diffs.append({
                        "i": i,
                        "t_s": ra.get("t_s"),
                        "field": field,
                        "a": va,
                        "b": vb,
                    })
        ok = not diffs
        episodes.append({
            "episode": name,
            "ok": ok,
            "prefix_len": len(pa),
            "n_diffs": len(diffs),
            "diffs": diffs[:20],
        })
        if ok:
            n_ok += 1
        else:
            n_mismatch += 1

    return {
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "tol": float(tol),
        "fields": list(FIELDS),
        "n_episodes": len(names),
        "n_ok": n_ok,
        "n_mismatch": n_mismatch,
        "ok": n_mismatch == 0,
        "episodes": episodes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True, help="first capture directory")
    ap.add_argument("--b", type=Path, required=True, help="second capture directory")
    ap.add_argument("--out", type=Path, required=True, help="JSON report path")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    args = ap.parse_args(argv)
    report = compare_capture_dirs(args.a, args.b, tol=float(args.tol))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({"out": str(args.out), "ok": report["ok"], "n_mismatch": report["n_mismatch"]}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
