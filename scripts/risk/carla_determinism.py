"""Compare two FCW capture dirs on the pre-crash / pre-ego_braking prefix (no CARLA).

Checks gap, ego speed, target speed, and ped_lateral_m with absolute tolerance 1e-3.
Usable for pass1-vs-pass1 and pass1-vs-pass2 (prefix before braking / crash must match).

Compare window: only up to the first crash criterion (gt_gap_m <= 0.5) of EITHER run,
and only before ego_braking. Contact physics diverges after that.

  python scripts/risk/carla_determinism.py --a <dir> --b <dir> --out <report.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


FIELDS = (
    "gt_gap_m",
    "gt_speed_mps",
    "lead_speed_mps",
    "ped_lateral_m",
    "ego_lateral_m",
    "lead_lateral_offset_m",
)
DEFAULT_TOL = 1e-3
CRASH_GAP_M = 0.5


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


def prefix_before_crash(rows: list[dict]) -> list[dict]:
    """Rows until (not including) the first crash-criterion tick.

    Crash ticks: gt_gap_m <= 0.5 m, or PED geometric bbox contact (ped_bbox_contact).
    Contact physics diverges after either.
    """
    out: list[dict] = []
    for row in rows:
        g = row.get("gt_gap_m")
        if g is not None and float(g) <= CRASH_GAP_M + 1e-12:
            break
        if row.get("ped_bbox_contact"):
            break
        out.append(row)
    return out


def compare_window(rows: list[dict]) -> list[dict]:
    """Pre-ego_braking and pre-crash prefix for one run."""
    return prefix_before_crash(prefix_before_ego_braking(rows))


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
    """Compare pre-crash / pre-ego_braking prefixes; return a JSON-serialisable report."""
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
        # Braking-only prefixes (for late-brake detection on pass-2).
        pa_brake = prefix_before_ego_braking(eps_a[name])
        pb_brake = prefix_before_ego_braking(eps_b[name])
        # Compare only up to the first crash of EITHER run, and only before ego_braking.
        pa_crash = prefix_before_crash(eps_a[name])
        pb_crash = prefix_before_crash(eps_b[name])
        # Error when the pass-2 braking prefix is *longer* than pass 1
        # (braking started later than scheduled).
        if len(pb_brake) > len(pa_brake):
            episodes.append({
                "episode": name,
                "ok": False,
                "error": "prefix_length",
                "len_a": len(pa_brake),
                "len_b": len(pb_brake),
                "window_len": min(len(pa_brake), len(pb_brake), len(pa_crash), len(pb_crash)),
            })
            n_mismatch += 1
            continue
        n_window = min(len(pa_brake), len(pb_brake), len(pa_crash), len(pb_crash))
        pa_c = compare_window(eps_a[name])[:n_window]
        pb_c = compare_window(eps_b[name])[:n_window]
        diffs: list[dict] = []
        exact_diffs: list[dict] = []
        max_abs = {f: 0.0 for f in FIELDS}
        for i, (ra, rb) in enumerate(zip(pa_c, pb_c)):
            for field in FIELDS:
                if field not in ra and field not in rb:
                    continue
                va, vb = ra.get(field), rb.get(field)
                if va is None and vb is None:
                    continue
                if va is None or vb is None:
                    d = float("inf")
                else:
                    d = abs(float(va) - float(vb))
                    if d > max_abs[field]:
                        max_abs[field] = d
                if not _close(va, vb, tol):
                    diffs.append({
                        "i": i,
                        "t_s": ra.get("t_s"),
                        "field": field,
                        "a": va,
                        "b": vb,
                    })
                if not _close(va, vb, 0.0):
                    exact_diffs.append({
                        "i": i,
                        "t_s": ra.get("t_s"),
                        "field": field,
                        "a": va,
                        "b": vb,
                    })
        ok = not diffs
        exact_ok = not exact_diffs
        t0 = float(pa_c[0]["t_s"]) if pa_c else None
        t1 = float(pa_c[-1]["t_s"]) if pa_c else None
        episodes.append({
            "episode": name,
            "ok": ok,
            "exact_ok": exact_ok,
            "prefix_len": n_window,
            "window_len": n_window,
            "window_t0_s": t0,
            "window_t1_s": t1,
            "len_a": len(pa_brake),
            "len_b": len(pb_brake),
            "crash_len_a": len(pa_crash),
            "crash_len_b": len(pb_crash),
            "n_diffs": len(diffs),
            "n_exact_diffs": len(exact_diffs),
            "max_abs_diff": {k: v for k, v in max_abs.items() if v > 0.0},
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
