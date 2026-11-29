"""amendment 65: score the app warning level of the CARLA imminent-collision captures (lead time to the collision).

Per episode (capture frames.jsonl + capture_report.json) and run folder (tracks.csv of warn_rules_replay output):
  frame k = rint(video_ms / 100); the lead rows (is_lead == 1), max level; a lead is matched when its range_m is within
  max(3 m, 0.3 x gt_gap) of gt_gap_m at that frame. Level-1 onset = first frame >= t_vis - 0.5 s with matched level >= 1 whose previous
  frame had matched level < 1 (or no matched row); audible onset = the same with level 2. Lead time = t_c - t_onset.
  I1_A2/A3/A4 (descriptive): the audible onset is kept only if tier_eval.a_req of the onset row >= 2 / 3 / 4.
Gate (warnable valid collision episodes, pooled): G1 share lead_aud >= 1.2 s >= 0.8, G2 share lead_l1 >= 2.0 s >= 0.8,
  G3 share avoided (pass 2) >= 0.7. Episodes without an onset count as failures. Episodes without a run folder are counted
  (no_run) and also count as failures (no onset).

  python scripts/carla/score_imm.py --cap E:/carla_imm/capture_imm_v1 --runs <replay dir> --mode pc --out <dir> \
      [--pass2 <capture dir>] [--emit-schedule schedule.json] [--pc-onsets <pc out>/onsets.csv]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phone"))
import imm_gt  # noqa: E402
from tier_eval import A_THRESHOLDS, a_req  # noqa: E402

MATCH_ABS_M = 3.0
MATCH_REL = 0.3
ONSET_BEFORE_VIS_S = 0.5
G1_LEAD_S = 1.2
G2_LEAD_S = 2.0
G1_MIN, G2_MIN, G3_MIN = 0.8, 0.8, 0.7
BRAKE_DELAY_S = 1.2
PARITY_TOL_S = 0.3
PARITY_SHARE_MIN = 0.9
PARITY_COUNT_DIFF_MAX = 1
FAMILIES = {"CCRb": "LBRAKE", "MOTOb": "LBRAKE", "REVEAL": "REVEAL", "CUTIN_CLOSE": "CUTIN", "MOTO_CUTIN": "CUTIN",
            "PED": "PED", "PED_OBS": "PED"}
FAMILY_ORDER = ["LBRAKE", "REVEAL", "CUTIN", "PED"]


def family(scenario: str) -> str:
    return FAMILIES.get(scenario, "OTHER")


def safe(ep: str) -> str:
    """Run folder id as in run_onc_pipeline.sh: non-alphanumeric -> x."""
    return re.sub(r"[^0-9A-Za-z]", "x", ep)


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


# ------------------------------------------------------------------ onsets
def matched_levels(tr: pd.DataFrame, gap_by_k: dict[int, float | None]) -> dict[int, dict]:
    """{k: lead row (level, range_m, v2m_m, ttc_s)} of the max-level lead row per frame, only when matched to the hazard gap."""
    lead = tr[pd.to_numeric(tr["is_lead"], errors="coerce").fillna(0) == 1].copy()
    for c in ("video_ms", "range_m", "v2m_m", "ttc_s", "level"):
        lead[c] = pd.to_numeric(lead[c], errors="coerce") if c in lead else np.nan
    lead = lead.dropna(subset=["video_ms"])
    lead["level"] = lead["level"].fillna(0).astype(int)
    lead["k"] = np.rint(lead["video_ms"] / 100.0).astype(int)
    out: dict[int, dict] = {}
    for k, g in lead.groupby("k"):
        gap = gap_by_k.get(int(k))
        if gap is None:
            continue
        best = g.assign(d=(g["range_m"] - gap).abs()).sort_values(["level", "d"], ascending=[False, True], kind="stable").iloc[0]
        rng = float(best["range_m"])
        if math.isfinite(rng) and abs(rng - gap) <= max(MATCH_ABS_M, MATCH_REL * gap):
            out[int(k)] = {"level": int(best["level"]), "range_m": rng, "v2m_m": float(best["v2m_m"]), "ttc_s": float(best["ttc_s"])}
    return out


def find_onsets(tr: pd.DataFrame, rows: list[dict], t_vis: float | None) -> dict:
    """{"l1": {t, k, row} | None, "aud": ... | None}."""
    res: dict = {"l1": None, "aud": None}
    if t_vis is None:
        return res
    ks = [int(round(float(r["t_s"]) * 10)) for r in rows]
    gap_by_k = {k: imm_gt._num(r.get("gt_gap_m")) for k, r in zip(ks, rows)}
    ml = matched_levels(tr, gap_by_k)
    for key, lv in (("l1", 1), ("aud", 2)):
        for k, r in zip(ks, rows):
            if float(r["t_s"]) < t_vis - ONSET_BEFORE_VIS_S - 1e-9:
                continue
            cur, prev = ml.get(k), ml.get(k - 1)
            if cur is not None and cur["level"] >= lv and (prev is None or prev["level"] < lv):
                res[key] = {"t": float(r["t_s"]), "k": k, "row": cur, "gt_row": r}
                break
    return res


def score_episode(ep: str, meta: dict, rows: list[dict], tr: pd.DataFrame | None) -> dict:
    scen = meta.get("scenario") or (rows[0].get("scenario") if rows else "") or ""
    t_c = imm_gt.t_collision(meta, rows)
    t_vis = imm_gt.t_visible(rows)
    collision = imm_gt.crashed(meta, rows)
    valid = meta.get("valid") is not False and bool(rows)
    out = {"episode": ep, "family": family(scen), "scenario": scen, "collision": collision, "valid": valid, "t_c": t_c,
           "t_vis": t_vis, "warnable": imm_gt.warnable(t_c, t_vis), "has_run": tr is not None}
    on = find_onsets(tr, rows, t_vis) if tr is not None else {"l1": None, "aud": None}
    l1, aud = on["l1"], on["aud"]
    out["t_l1"] = l1["t"] if l1 else None
    out["t_aud"] = aud["t"] if aud else None
    out["lead_l1"] = t_c - l1["t"] if (l1 and t_c is not None) else None
    out["lead_aud"] = t_c - aud["t"] if (aud and t_c is not None) else None
    out["gt_ttc_at_l1"] = imm_gt.gt_ttc(l1["gt_row"]) if l1 else None
    out["gt_ttc_at_aud"] = imm_gt.gt_ttc(aud["gt_row"]) if aud else None
    for name, thr in A_THRESHOLDS.items():
        if aud is None:
            out["aud_" + name] = None
        else:
            a = a_req(aud["row"]["range_m"], aud["row"]["v2m_m"], aud["row"]["ttc_s"])
            out["aud_" + name] = bool(math.isfinite(a) and a >= thr)
    out["avoided"] = None
    return out


# ------------------------------------------------------------------ pass 2, gate, schedule, parity
def apply_pass2(rows: list[dict], pass2_meta: dict[str, dict]) -> None:
    """avoided = braked and not collision; no audible onset -> False; episode missing in pass 2 -> None."""
    for r in rows:
        m = pass2_meta.get(r["episode"])
        if r["t_aud"] is None:   # no audible warning -> no braking -> not avoided (no pass-2 run exists for it)
            r["avoided"] = False
        elif m is None:
            r["avoided"] = None
        else:
            r["avoided"] = bool(m.get("braked")) and not m.get("collision") and not (
                m.get("min_gap_m") is not None and float(m["min_gap_m"]) <= imm_gt.CRASH_GAP_M)


def _dist(vals: list[float]) -> dict:
    if not vals:
        return {"median": None, "p10": None}
    return {"median": float(np.median(vals)), "p10": float(np.percentile(vals, 10))}


def _share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": (k / n) if n else None, "ci95": wilson(k, n)}


def gate_group(rows: list[dict], have_pass2: bool) -> dict:
    n = len(rows)
    g1 = sum(1 for r in rows if r["lead_aud"] is not None and r["lead_aud"] >= G1_LEAD_S - 1e-9)
    g2 = sum(1 for r in rows if r["lead_l1"] is not None and r["lead_l1"] >= G2_LEAD_S - 1e-9)
    res = {"n": n, "G1": _share(g1, n), "G2": _share(g2, n),
           "lead_aud": _dist([r["lead_aud"] for r in rows if r["lead_aud"] is not None]),
           "lead_l1": _dist([r["lead_l1"] for r in rows if r["lead_l1"] is not None])}
    if have_pass2:
        known = [r for r in rows if r["avoided"] is not None]
        res["G3"] = _share(sum(1 for r in known if r["avoided"]), len(known))
    else:
        res["G3"] = "pending"
    return res


def gate_summary(rows: list[dict], have_pass2: bool) -> dict:
    """Per family and pooled over the warnable valid collision episodes + exclusion counts + gate verdict."""
    elig = [r for r in rows if r["valid"] and r["collision"] and r["warnable"]]
    excluded = {"invalid": sum(1 for r in rows if not r["valid"]),
                "no_collision": sum(1 for r in rows if r["valid"] and not r["collision"]),
                "not_warnable": sum(1 for r in rows if r["valid"] and r["collision"] and not r["warnable"]),
                "no_run_in_gate": sum(1 for r in elig if not r["has_run"])}
    out = {"episodes": len(rows), "excluded": excluded, "families": {}}
    fams = [f for f in FAMILY_ORDER + ["OTHER"] if any(r["family"] == f for r in rows)]
    for f in fams:
        out["families"][f] = gate_group([r for r in elig if r["family"] == f], have_pass2)
    pooled = gate_group(elig, have_pass2)
    out["pooled"] = pooled

    def ok(s, thr):
        return s["share"] is not None and s["share"] >= thr - 1e-9

    p1, p2 = ok(pooled["G1"], G1_MIN), ok(pooled["G2"], G2_MIN)
    p3 = "pending" if not have_pass2 else ok(pooled["G3"], G3_MIN)
    if not (p1 and p2) or p3 is False:
        verdict: object = False
    else:
        verdict = "pending" if p3 == "pending" else True
    out["gate"] = {"G1": p1, "G2": p2, "G3": p3, "pass": verdict}
    return out


def schedule(rows: list[dict]) -> dict:
    return {r["episode"]: {"t_brake_s": round(r["t_aud"] + BRAKE_DELAY_S, 3), "brake": 1.0}
            for r in rows if r["t_aud"] is not None}


def parity(phone: list[dict], pc: list[dict]) -> dict:
    """Episodes warned (audible onset) on both with |lead_aud phone - PC| <= 0.3 s (>= 0.9 required); per-family difference in
    warned counts over the episodes present in both (<= 1 required). Lead times share t_c, so t_aud differences are used."""
    pc_by = {r["episode"]: r for r in pc}
    common = [(r, pc_by[r["episode"]]) for r in phone if r["episode"] in pc_by]
    both = [(a, b) for a, b in common if a["t_aud"] is not None and b["t_aud"] is not None]
    within = sum(1 for a, b in both if abs(a["t_aud"] - b["t_aud"]) <= PARITY_TOL_S + 1e-9)
    diffs: dict[str, dict] = {}
    for f in sorted({a["family"] for a, _ in common}):
        pw = sum(1 for a, _ in common if a["family"] == f and a["t_aud"] is not None)
        cw = sum(1 for _, b in common if b["family"] == f and b["t_aud"] is not None)
        diffs[f] = {"phone_warned": pw, "pc_warned": cw, "diff": pw - cw}
    share = (within / len(both)) if both else None
    ok = share is not None and share >= PARITY_SHARE_MIN - 1e-9 and all(abs(d["diff"]) <= PARITY_COUNT_DIFF_MAX for d in diffs.values())
    return {"episodes_common": len(common), "warned_both": len(both), "within_0p3s": within, "share_within": share,
            "family_warned_counts": diffs, "pass": bool(ok)}


# ------------------------------------------------------------------ I/O
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def load_capture(cap: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    rep = json.loads((cap / "capture_report.json").read_text(encoding="utf-8"))
    # episode id = <capture dir name>__<episode> (episode names repeat across the PED maps); a pass-2 capture
    # named <name>_p2 maps onto <name>
    pre = cap.name.split("_p2")[0] if "_p2" in cap.name else cap.name   # <name>_p2 or <name>_p2_<tag>
    metas = {f"{pre}__{e['name']}": e for e in rep.get("episodes", [])}
    frames: dict[str, list[dict]] = {}
    with open(cap / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                frames.setdefault(f"{pre}__{r['episode']}", []).append(r)
    for rs in frames.values():
        rs.sort(key=lambda r: float(r["t_s"]))
    return metas, frames


def find_runs(runs: Path, mode: str, episodes: list[str]) -> dict[str, Path]:
    """{episode: run folder}. pc: folder name T_<safe(ep)>; phone: headless.json video clip name <ep>.mp4."""
    folders = sorted({p.parent for p in Path(runs).rglob("tracks.csv") if "attempt" not in p.parent.name})
    found: dict[str, Path] = {}
    if mode == "pc":
        # warn_rules_replay.py writes <variant>_T_<id>[_<suppress suffix>] (e.g. base_T_<id>_S12m2); cam_in folders are T_<id>.
        # safe(id) has no "_", so the id is the part right after "T".
        by_id: dict[str, Path] = {}
        for p in folders:
            parts = p.name.split("_")
            if "T" in parts and parts.index("T") + 1 < len(parts):
                by_id.setdefault(parts[parts.index("T") + 1], p)
        for ep in episodes:
            if safe(ep) in by_id:
                found[ep] = by_id[safe(ep)]
    else:
        eps = set(episodes)
        for p in folders:
            hj = p / "headless.json"
            if not hj.is_file():
                continue
            clip = json.loads(hj.read_text(encoding="utf-8")).get("video", "")
            name = Path(str(clip).replace("\\", "/")).name
            if name.endswith(".mp4") and name[:-4] in eps:
                found[name[:-4]] = p
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--cap", type=Path, action="append", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--mode", choices=["pc", "phone"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pass2", type=Path, action="append", default=[])
    ap.add_argument("--emit-schedule", type=Path)
    ap.add_argument("--pc-onsets", type=Path)
    a = ap.parse_args(argv)

    metas: dict[str, dict] = {}
    frames: dict[str, list[dict]] = {}
    for cap in a.cap:
        m, f = load_capture(cap)
        metas.update(m)
        frames.update(f)
    episodes = sorted(metas)
    runs = find_runs(a.runs, a.mode, episodes)
    rows = []
    for ep in episodes:
        tr = pd.read_csv(runs[ep] / "tracks.csv") if ep in runs else None
        rows.append(score_episode(ep, metas[ep], frames.get(ep, []), tr))
    have_pass2 = bool(a.pass2)
    if have_pass2:
        p2: dict[str, dict] = {}
        for cap in a.pass2:
            p2.update(load_capture(cap)[0])
        apply_pass2(rows, p2)

    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).drop(columns=["has_run"])
    df.to_csv(a.out / "imm_rows.csv", index=False)
    df[["episode", "family", "t_c", "t_vis", "t_l1", "t_aud", "lead_l1", "lead_aud"]].to_csv(a.out / "onsets.csv", index=False)
    summ = gate_summary(rows, have_pass2)
    summ["mode"] = a.mode
    summ["episodes_without_run"] = [r["episode"] for r in rows if not r["has_run"]]
    if a.mode == "phone" and a.pc_onsets:
        pc = pd.read_csv(a.pc_onsets)
        pc_rows = [{"episode": r.episode, "family": r.family, "t_aud": None if pd.isna(r.t_aud) else float(r.t_aud)}
                   for r in pc.itertuples()]
        summ["parity"] = parity(rows, pc_rows)
    (a.out / "imm.json").write_text(json.dumps(_clean(summ), indent=1), encoding="utf-8")
    if a.emit_schedule:
        a.emit_schedule.parent.mkdir(parents=True, exist_ok=True)
        a.emit_schedule.write_text(json.dumps(schedule(rows), indent=1), encoding="utf-8")
    print(json.dumps(_clean({"gate": summ["gate"], "pooled": summ["pooled"], "excluded": summ["excluded"]}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
