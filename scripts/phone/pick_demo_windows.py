"""prototype_v2_alerts: pick the 3 demo windows (60 s) for the alert-sound demo from the OURS phone runs of amendment 74 + owner labels.

Onsets = loso_eval.run_onsets on the run's lead rows (level 0 -> >= 1, 1 s clusters). An onset "reaches imminent" when the lead level hits 2
within its episode (until the level returns to 0). Each onset gets the owner label within 1 s (label_t11 + label_a59, stats_s0_s12.LABELS):
VY = valid + threat y, I = invalid, other labelled = neutral, none = unlabelled.
Window score = 2 x (VY reaching imminent) + (VY advisory only) - 2 x I - unlabelled; a window needs >= 1 VY reaching imminent.
Starts every 5 s; the 3 best windows, greedy without overlap, at most one per segment while other segments still qualify.
Selected demos, not a measurement (prototype_v2_alerts.demo).

Writes <out>/picks.csv and for each pick <out>/<name>/{clip.mp4 (60 s, exact cut, H.264 crf 18), gps.csv (video_ms shifted to the clip)}.

  python scripts/phone/pick_demo_windows.py --runs /mnt/f/a75_runs/_filled/PHONE_OURS --out /mnt/e/week_runs/demo_v2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loso_eval as le  # noqa: E402
import stats_s0_s12 as st  # noqa: E402

VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
GPS = Path("/mnt/e/A73_raw/drive_20261004/raw/Documents/LaneTeach")
WIN_S, STEP_S, K = 60.0, 5.0, 3



def episodes(tr: pd.DataFrame) -> list[tuple[float, bool]]:
    """(onset t_s, reaches level 2 before the level returns to 0) per run_onsets cluster."""
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1].copy()
    lead["vm"] = pd.to_numeric(lead["video_ms"], errors="coerce")
    lead["lv"] = pd.to_numeric(lead["level"], errors="coerce").fillna(0).astype(int)
    lead = lead.dropna(subset=["vm"]).sort_values(["vm", "lv"], ascending=[True, False]).drop_duplicates("vm")
    t, lv = lead["vm"].to_numpy() / 1000.0, lead["lv"].to_numpy()
    out = []
    for on, _ttc in le.run_onsets(tr):
        i = int(np.searchsorted(t, on - 1e-6))
        j = i
        while j < len(t) and lv[j] > 0:
            j += 1
        out.append((on, bool((lv[i:j] >= 2).any())))
    return out


def classify(seg: str, t: float, labels: pd.DataFrame) -> str:
    m = labels[(labels.segment.astype(str) == seg) & ((labels.t_s - t).abs() <= le.MATCH_S)]
    if m.empty:
        return "unlabelled"
    k = m.iloc[(m.t_s - t).abs().argmin()]["kind"]
    return {"valid": "VY", "invalid": "I"}.get(k, "neutral")


def score(evs: list[dict]) -> float:
    return sum(2 if e["cls"] == "VY" and e["imm"] else 1 if e["cls"] == "VY" else -2 if e["cls"] == "I" else -1 if e["cls"] == "unlabelled" else 0
               for e in evs)


def windows(seg: str, evs: list[dict], dur: float) -> list[dict]:
    out = []
    for t0 in np.arange(0.0, max(dur - WIN_S, 0.0) + 1e-9, STEP_S):
        w = [e for e in evs if t0 + 3.0 <= e["t"] <= t0 + WIN_S - 3.0]      # keep 3 s of context on both sides
        if any(e["cls"] == "VY" and e["imm"] for e in w):
            out.append({"segment": seg, "t0": float(t0), "score": score(w), "n_vy_imm": sum(e["cls"] == "VY" and e["imm"] for e in w),
                        "n_vy": sum(e["cls"] == "VY" for e in w), "n_i": sum(e["cls"] == "I" for e in w),
                        "n_unl": sum(e["cls"] == "unlabelled" for e in w), "onsets": [(round(e["t"] - t0, 2), e["imm"], e["cls"]) for e in w]})
    return out


def pick(cands: list[dict]) -> list[dict]:
    cands = sorted(cands, key=lambda c: (-c["score"], -c["n_vy_imm"], c["segment"], c["t0"]))
    chosen: list[dict] = []
    for one_per_seg in (True, False):
        for c in cands:
            if len(chosen) >= K:
                break
            if any(c["segment"] == x["segment"] and abs(c["t0"] - x["t0"]) < WIN_S for x in chosen):
                continue
            if one_per_seg and any(c["segment"] == x["segment"] for x in chosen):
                continue
            chosen.append(c)
    return chosen


def cut(seg: str, t0: float, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", str(VIDEO / f"LaneTeach_{seg}.mp4"), "-t", f"{WIN_S:.3f}",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(d / "clip.mp4")], check=True)
    g = pd.read_csv(GPS / seg / "gps.csv")
    g = g[g.lat.notna() & g.lon.notna()].copy()
    g["video_ms"] = pd.to_numeric(g.video_ms, errors="coerce") - t0 * 1000.0
    g = g[(g.video_ms >= -2000) & (g.video_ms <= WIN_S * 1000 + 2000)]
    g["video_ms"] = g.video_ms.round().astype(int)
    g[["video_ms", "speed_mps", "speed_acc_mps", "lat", "lon", "bearing_deg"]].to_csv(d / "gps.csv", index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-cut", action="store_true")
    ap.add_argument("--win", type=float, default=WIN_S, help="window length s (owner 2026-11-26: one 120 s demo)")
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args(argv)
    globals().update(WIN_S=a.win, K=a.k)          # module constants used by windows / pick / cut
    labels = le.load_labels(st.LABELS)
    cands = []
    for run in sorted(p for p in a.runs.iterdir() if (p / "tracks.csv").is_file()):
        m = le.SEG_RE.search(run.name)
        if not m:
            continue
        seg = m.group(0)
        tr = pd.read_csv(run / "tracks.csv", usecols=lambda c: c in ("video_ms", "is_lead", "level", "ttc_s"))
        dur = float(pd.to_numeric(tr.video_ms, errors="coerce").max()) / 1000.0
        evs = [{"t": t, "imm": imm, "cls": classify(seg, t, labels)} for t, imm in episodes(tr)]
        cands += windows(seg, evs, dur)
    chosen = pick(cands)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, c in enumerate(chosen, 1):
        name = f"demo{k}_{c['segment']}_{int(c['t0']):04d}"
        if not a.no_cut:
            cut(c["segment"], c["t0"], a.out / name)
        rows.append({"name": name, **{x: c[x] for x in ("segment", "t0", "score", "n_vy_imm", "n_vy", "n_i", "n_unl")},
                     "onsets_rel_s": json.dumps(c["onsets"])})
    pd.DataFrame(rows).to_csv(a.out / "picks.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="onsets_rel_s").to_string(index=False))
    print(json.dumps({"candidates": len(cands)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
