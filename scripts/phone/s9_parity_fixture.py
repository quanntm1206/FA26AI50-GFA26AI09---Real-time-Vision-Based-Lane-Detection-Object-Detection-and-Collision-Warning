"""amendment 49: fixture for the Kotlin S9Gate parity test (S9ParityTest.kt) from one real run.

Inputs: the ref mirror run (levels before S9), the S9 run of the same video (levels after S9), the ego csv and the calibration entry.
Writes OUT/s9_parity_rows.csv.gz (video_ms, track_id, range_m, x1, x2, y2, is_lead, level, ego_mps in tracks.csv order; level = REF level),
OUT/s9_parity_expected.csv (video_ms, track_id: lead onsets of the ref run that the S9 run blocked) and OUT/meta.json.

Onset = a lead row of a track whose previous lead row of the same track has level 0 (none = 0), as in warn_rules_replay.mirror. There the previous
level is the FINAL one, so after a blocked onset the next lead row (ref level >= 1) is an onset again and can be blocked again. expected therefore
uses the S9 run's level history for "previous"; meta.ref_history_blocks is the count with the ref run's own history (first onsets only).
S9 history / X: X = ((x1 + x2) / 2 - cx) * H / (y2 - v0), NaN when y2 <= v0 + 2 (see warn_rules_replay.mirror).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warn_rules_replay import attach_ego  # noqa: E402


def lead_onsets(tr: pd.DataFrame, level: np.ndarray, prev_level: np.ndarray | None = None) -> np.ndarray:
    """Boolean per row: lead row with level >= 1 whose previous lead row of the same track had level 0 (or none).
    prev_level: the level history used for "previous" (default: `level`)."""
    hist = level if prev_level is None else prev_level
    tid = pd.to_numeric(tr["track_id"], errors="coerce").to_numpy(float)
    lead = np.nan_to_num(pd.to_numeric(tr["is_lead"], errors="coerce").to_numpy(float)) == 1
    out = np.zeros(len(tr), bool)
    prev: dict[int, int] = {}
    for i in range(len(tr)):
        if not lead[i] or not np.isfinite(tid[i]):
            continue
        k = int(tid[i])
        out[i] = level[i] >= 1 and prev.get(k, 0) == 0
        prev[k] = int(hist[i])
    return out


def build(ref: pd.DataFrame, s9: pd.DataFrame, ego: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if len(ref) != len(s9):
        raise ValueError(f"ref has {len(ref)} rows, S9 run {len(s9)}")
    for c in ("video_ms", "track_id"):
        a = pd.to_numeric(ref[c], errors="coerce").fillna(-1).to_numpy(float)
        b = pd.to_numeric(s9[c], errors="coerce").fillna(-1).to_numpy(float)
        if not np.array_equal(a, b):
            raise ValueError(f"ref and S9 run differ in column {c}")
    ref = attach_ego(ref.reset_index(drop=True), ego)
    s9 = s9.reset_index(drop=True)
    ref_lv = pd.to_numeric(ref["level"], errors="coerce").fillna(0).to_numpy(int)
    s9_lv = pd.to_numeric(s9["level"], errors="coerce").fillna(0).to_numpy(int)
    ref_onset = lead_onsets(ref, ref_lv)
    s9_hist = lead_onsets(ref.assign(level=ref_lv), ref_lv, prev_level=s9_lv)     # onset by the history after S9 (Python onset_free)
    onset = s9_hist
    blocked = onset & (s9_lv == 0)
    s9_onset = lead_onsets(s9, s9_lv)
    rows = pd.DataFrame({
        "video_ms": pd.to_numeric(ref["video_ms"], errors="coerce"),
        "track_id": pd.to_numeric(ref["track_id"], errors="coerce"),
        "range_m": pd.to_numeric(ref["range_m"], errors="coerce"),
        "x1": pd.to_numeric(ref["x1"], errors="coerce"),
        "x2": pd.to_numeric(ref["x2"], errors="coerce"),
        "y2": pd.to_numeric(ref["y2"], errors="coerce"),
        "is_lead": np.nan_to_num(pd.to_numeric(ref["is_lead"], errors="coerce").to_numpy(float)).astype(int),
        "level": ref_lv,
        "ego_mps": ref["ego_speed_mps"],
    })
    expected = rows.loc[blocked, ["video_ms", "track_id"]].astype({"video_ms": "int64", "track_id": "int64"})
    lead = rows["is_lead"].to_numpy() == 1
    # blocked rows that are not an onset of the ref history (a blocked onset counts as level 0, so the next lead row can be blocked again)
    repeat = lead & (ref_lv >= 1) & (s9_lv == 0) & ~ref_onset
    meta = {"rows": int(len(rows)), "lead_rows": int(lead.sum()), "ref_onsets": int(ref_onset.sum()), "ref_history_blocks": int((ref_onset & (s9_lv == 0)).sum()),
            "expected_blocks": int(blocked.sum()), "s9_run_blocked_lead_rows": int((lead & (ref_lv >= 1) & (s9_lv == 0)).sum()),
            "blocked_not_ref_onset": int(repeat.sum()), "level_diff_rows": int((ref_lv != s9_lv).sum()),
            "level_diff_nonblock_rows": int(((ref_lv != s9_lv) & ~(lead & (ref_lv >= 1) & (s9_lv == 0))).sum()),
            "s9_run_onsets": int(s9_onset.sum())}
    return rows, expected, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--ref-run", type=Path, required=True)
    ap.add_argument("--s9-run", type=Path, required=True)
    ap.add_argument("--ego", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--seg", required=True, help="key of the calibration entry, e.g. 20261004_100056")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--m", type=float, default=9.0)
    ap.add_argument("--hw", type=float, default=1.0)
    a = ap.parse_args(argv)
    calib = json.loads(a.calib.read_text(encoding="utf-8"))[a.seg]
    rows, expected, meta = build(pd.read_csv(a.ref_run / "tracks.csv"), pd.read_csv(a.s9_run / "tracks.csv"), pd.read_csv(a.ego))
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(a.out / "s9_parity_rows.csv.gz", "wb", mtime=0) as f:
        f.write(rows.to_csv(index=False).encode("utf-8"))
    expected.to_csv(a.out / "s9_parity_expected.csv", index=False)
    meta.update({"cx": float(calib["cx"]), "v0": float(calib["v0"]), "H": float(calib["H"]), "m": a.m, "hw": a.hw, "seg": a.seg})
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
