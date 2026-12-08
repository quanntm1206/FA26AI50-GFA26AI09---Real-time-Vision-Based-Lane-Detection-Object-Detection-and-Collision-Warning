"""M1 (phone, Kotlin port) vs Python on the same decoded frames: parity criteria of protocols/protocol_e2_phone.json.

  python scripts/09_parity.py --phone <outputs/..._phone_m1_...> --py <outputs/..._run_phone_m2_...>

--phone: folder with the app's frames.jsonl (M1). --py: 01_run output (frames.jsonl) of the M2 parity reference run
(--queue --jpeg-q 95 --pc-detector onnx). Frames are matched by video time (t_ns), objects greedily by IoU >= 0.5 and
same class. Writes parity.json into the --phone folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CRIT = json.loads(
    (
        Path(__file__).resolve().parents[1] / "protocols" / "protocol_e2_phone.json"
    ).read_text()
)["parity_criteria"]


def load(p: Path) -> dict:
    out = {}
    for ln in (p / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        out[int(round(r["t_ns"] / 1e6))] = r
    return out


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def greedy(pa, pb):
    pairs = sorted(
        (
            (iou(a["box"], b["box"]), i, j)
            for i, a in enumerate(pa)
            for j, b in enumerate(pb)
            if a["cls"] == b["cls"]
        ),
        reverse=True,
    )
    ua, ub, m = set(), set(), []
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        m.append((i, j, v))
    return m


def x_at(lane, y):
    pts = np.asarray(lane, float)
    if len(pts) < 2:
        return None
    o = np.argsort(pts[:, 1])
    ys, xs = pts[o, 1], pts[o, 0]
    if y < ys[0] or y > ys[-1]:
        return None
    return float(np.interp(y, ys, xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", required=True)
    ap.add_argument("--py", required=True)
    ap.add_argument("--frame-h", type=int, default=720)
    a = ap.parse_args()
    ph, py = load(Path(a.phone)), load(Path(a.py))
    keys = sorted(set(ph) & set(py))
    n_py = n_ph = m_py = m_ph = 0
    zrel, ttc_d, iou_m = [], [], []
    fcw_same = 0
    lane_d = []
    for k in keys:
        A, B = py[k], ph[k]
        m = greedy(A["objects"], B["objects"])
        n_py += len(A["objects"])
        n_ph += len(B["objects"])
        m_py += len(m)
        m_ph += len(m)
        for i, j, v in m:
            za, zb = A["objects"][i]["z_m"], B["objects"][j]["z_m"]
            zrel.append(abs(zb - za) / za)
            iou_m.append(v)
            ta, tb = A["objects"][i]["ttc_s"], B["objects"][j]["ttc_s"]
            if ta is not None and tb is not None:
                ttc_d.append(abs(ta - tb))
        fcw_same += int(A["fcw_level"] == B["fcw_level"])
        la, lb = A.get("lane"), B.get("lane")
        if la and lb and min(la["ego_idx"]) >= 0 and min(lb["ego_idx"]) >= 0:
            for side in (0, 1):
                for fr in (0.75, 0.95):
                    y = fr * a.frame_h
                    xa = x_at(la["lanes"][la["ego_idx"][side]], y)
                    xb = x_at(lb["lanes"][lb["ego_idx"][side]], y)
                    if xa is not None and xb is not None:
                        lane_d.append(abs(xa - xb))
    res = {
        "frames_phone": len(ph),
        "frames_py": len(py),
        "frames_matched": len(keys),
        "det_recall": m_py / n_py if n_py else None,
        "det_precision": m_ph / n_ph if n_ph else None,
        "n_obj_py": n_py,
        "n_obj_phone": n_ph,
        "matched_iou_median": float(np.median(iou_m)) if iou_m else None,
        "z_rel_diff_median": float(np.median(zrel)) if zrel else None,
        "ttc_abs_diff_median_s": float(np.median(ttc_d)) if ttc_d else None,
        "n_ttc_pairs": len(ttc_d),
        "fcw_agreement": fcw_same / len(keys) if keys else None,
        "lane_ego_px_median": float(np.median(lane_d)) if lane_d else None,
        "n_lane_samples": len(lane_d),
    }
    checks = {
        "det_recall": res["det_recall"] is not None and res["det_recall"] >= 0.90,
        "det_precision": res["det_precision"] is not None
        and res["det_precision"] >= 0.90,
        "z_rel_diff_median": res["z_rel_diff_median"] is not None
        and res["z_rel_diff_median"] <= 0.05,
        "fcw_agreement": res["fcw_agreement"] is not None
        and res["fcw_agreement"] >= 0.95,
        "lane_ego_px": res["lane_ego_px_median"] is not None
        and res["lane_ego_px_median"] <= 8,
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    res["criteria"] = CRIT
    (Path(a.phone) / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "criteria"}, indent=1))


if __name__ == "__main__":
    main()
