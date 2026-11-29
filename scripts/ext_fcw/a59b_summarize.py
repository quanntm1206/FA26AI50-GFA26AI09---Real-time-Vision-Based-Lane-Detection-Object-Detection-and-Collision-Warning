"""amendment 59b: match the A73 onsets of the external FCW systems to the owner labels (label_F.csv), cut blind clips for the unmatched ones and write the summary.

  python -m scripts.ext_fcw.a59b_summarize --out E:/week_runs/a59b/summary.json

Systems: flowpilot (E:/week_runs/a59b/flowpilot/a73/<seg>_onsets.csv, column onset_t_s) and open-adas (E:/week_runs/a59b/open_adas/a73/onsets.csv, columns seg, t_s)
when they exist. Match rule: same segment and |dt| <= 1.0 s to a label_F onset (nearest). Unmatched onsets of all systems are merged (<= 1.0 s apart, same segment) into
blind clips (system names hidden) in --label-out with the labels.csv layout of a73_label_onsets.py; the name key is written next to the summary, not into the label folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MATCH_S = 1.0
ROOT = Path("E:/week_runs/a59b")


def load_onsets(system: str, root: Path) -> pd.DataFrame:
    rows = []
    if system == "flowpilot":
        for f in sorted((root / "flowpilot/a73").glob("*_onsets.csv")):
            seg = f.name[: -len("_onsets.csv")]
            rows += [{"segment": seg, "t_s": float(t)} for t in pd.read_csv(f).onset_t_s]
    elif system == "open_adas":
        p = root / "open_adas/a73/onsets.csv"
        if p.is_file():
            d = pd.read_csv(p)
            rows += [{"segment": r.seg, "t_s": float(r.t_s)} for r in d.itertuples()]
    return pd.DataFrame(rows, columns=["segment", "t_s"])


def match(on: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Adds label, threat_developed, label_onset_id (nearest label onset of the same segment within MATCH_S, else NaN)."""
    out = []
    for r in on.itertuples():
        c = lab[lab.segment == r.segment]
        lid, la, th = np.nan, np.nan, np.nan
        if len(c):
            dt = (c.t_s - r.t_s).abs()
            i = dt.idxmin()
            if dt[i] <= MATCH_S:
                lid, la, th = c.loc[i, "onset_id"], c.loc[i, "label"], c.loc[i, "threat_developed"]
        out.append({"segment": r.segment, "t_s": r.t_s, "label_onset_id": lid, "label": la, "threat_developed": th})
    return pd.DataFrame(out, columns=["segment", "t_s", "label_onset_id", "label", "threat_developed"])


def counts(m: pd.DataFrame) -> dict:
    matched = m.label_onset_id.notna()
    valid = m.label == "valid"
    return {"onsets": int(len(m)), "matched": int(matched.sum()), "matched_invalid": int((m.label == "invalid").sum()),
            "matched_valid": int(valid.sum()), "matched_valid_threat": int((valid & (m.threat_developed == "y")).sum()),
            "matched_valid_no_threat": int((valid & (m.threat_developed != "y")).sum()), "matched_unsure": int((m.label == "unsure").sum()),
            "unlabelled": int((~matched).sum())}


def merge_unlabelled(items: list[tuple[str, str, float]]) -> list[dict]:
    """items (system, segment, t_s) -> clusters per segment (<= MATCH_S from the cluster's first onset), as a73_label_onsets.merge_onsets."""
    cl: list[dict] = []
    for sysn, seg, t in sorted(items, key=lambda x: (x[1], x[2])):
        if cl and cl[-1]["segment"] == seg and t - cl[-1]["t_s"] <= MATCH_S:
            cl[-1]["systems"].add(sysn)
        else:
            cl.append({"segment": seg, "t_s": t, "systems": {sysn}})
    return cl


def main(argv=None) -> int:
    from scripts.phone import a73_label_onsets as L
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--label-f", type=Path, default=Path("E:/week_runs/label_t11/label_F.csv"))
    ap.add_argument("--label-out", type=Path, default=Path("E:/week_runs/label_a59b"))
    ap.add_argument("--video-root", type=Path, default=Path(L.DEFAULT_VIDEO_ROOT))
    ap.add_argument("--ego-dir", type=Path, default=Path(L.DEFAULT_EGO_DIR))
    ap.add_argument("--c2k", action="append", default=[], metavar="SYSTEM=SUMMARY_JSON")
    ap.add_argument("--not-run", action="append", default=[], metavar="SYSTEM=REASON")
    ap.add_argument("--out", type=Path, default=ROOT / "summary.json")
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args(argv)
    lab = pd.read_csv(a.label_f)
    summary: dict = {"label_file": str(a.label_f), "match_s": MATCH_S, "systems": {}}
    items, per_sys = [], {}
    for s in ("flowpilot", "open_adas"):
        on = load_onsets(s, a.root)
        if s == "open_adas" and on.empty and not (a.root / "open_adas/a73/onsets.csv").is_file():
            continue
        m = match(on, lab)
        per_sys[s] = m
        summary["systems"][s] = {"a73": counts(m)}
        rs = a.root / s / "a73/run_summary.json"
        if rs.is_file():
            r = json.loads(rs.read_text(encoding="utf-8"))
            summary["systems"][s]["a73"].update({k: r[k] for k in ("segments", "frames", "max_hb3", "max_hb5") if k in r})
        items += [(s, r.segment, r.t_s) for r in m[m.label_onset_id.isna()].itertuples()]
        m.to_csv(a.root / f"{s}_a73_matched.csv", index=False)
    for spec in a.c2k:
        s, _, p = spec.partition("=")
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        keep = ("segments", "model_frames", "exposure_h", "fcw_onsets", "fcw_onsets_per_h", "fcw_onsets_per_h_ci95", "onsets_radar_true_4s",
                "onsets_radar_false_4s", "onsets_radar_true_2p7s", "hard_brake_events", "hard_brake_events_warned", "hard_brake_recall_ci95",
                "lead_vs_radar_gated_prob_ge_0p5", "model_lead_coverage_of_radar_frames")
        c = {k: d[k] for k in keep if k in d}
        if "fcw_onsets_per_h" in c and "onsets_radar_false_4s" in c and d.get("exposure_h"):
            from scipy.stats import chi2
            n = int(c["onsets_radar_false_4s"])
            h = float(d["exposure_h"])
            lo = 0.0 if n == 0 else chi2.ppf(0.025, 2 * n) / 2
            hi = chi2.ppf(0.975, 2 * (n + 1)) / 2
            c["radar_false_4s_per_h"] = round(n / h, 3)
            c["radar_false_4s_per_h_ci95"] = [round(float(lo / h), 2), round(float(hi / h), 2)]
        cd = a.root / s / "c2k"
        if s == "flowpilot" and cd.is_dir():
            hb = pd.concat([pd.read_csv(f, usecols=["hb3", "hb5", "hardBrakePredicted"]) for f in sorted(cd.glob("c???.csv"))])
            c.update({"max_hb3": float(hb.hb3.max()), "max_hb5": float(hb.hb5.max()), "hardBrakePredicted_frames": int(hb.hardBrakePredicted.sum())})
        summary["systems"].setdefault(s, {})["comma2k19"] = c
    for spec in a.not_run:
        s, _, why = spec.partition("=")
        summary["systems"].setdefault(s, {})["not_run"] = why
    clusters = merge_unlabelled(items)
    summary["unlabelled_clusters"] = len(clusters)
    summary["unlabelled_onsets"] = len(items)
    if clusters and not a.no_clips:
        out = a.label_out
        (out / "clips").mkdir(parents=True, exist_ok=True)
        rows, key = [], []
        for c in clusters:
            seg, t = c["segment"], c["t_s"]
            oid = f"{seg}_{int(round(t * 1000)):07d}"
            ego_p = a.ego_dir / f"a73_{seg}.csv"
            ego = pd.read_csv(ego_p) if ego_p.is_file() else None
            spd, mn, brake = L.ego_stats(ego, t)
            L.make_clip(a.video_root / f"LaneTeach_{seg}.mp4", out / "clips" / f"{oid}.mp4", t, 5.0, 5.0, None, ego, None)
            rows.append({"onset_id": oid, "segment": seg, "t_s": round(t, 3), "speed_kmh": spd, "imu_min_along_3s": mn, "imu_brake_2ms2": brake,
                         "clip": f"clips/{oid}.mp4", "label": "", "threat_developed": "", "note": ""})
            key.append({"onset_id": oid, "systems": "+".join(sorted(c["systems"]))})
        pd.DataFrame(rows).to_csv(out / "unlabelled.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
        L.write_readme(out, ["blind"], 5.0, 5.0)
        pd.DataFrame(key).to_csv(a.root / "_label_a59b_key_hidden.csv", index=False)
    elif not clusters:
        a.label_out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["onset_id", "segment", "t_s", "clip", "label", "threat_developed", "note"]).to_csv(a.label_out / "unlabelled.csv", index=False)
    a.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
