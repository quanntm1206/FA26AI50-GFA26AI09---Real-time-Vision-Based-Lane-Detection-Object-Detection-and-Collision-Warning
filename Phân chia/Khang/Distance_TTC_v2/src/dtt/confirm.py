"""Logic shared by the v4 confirmation scripts (13_independence_tracking, 14_confirm, 15_lodo, 16_carla_exploratory).

No sklearn here: a frozen CAND is evaluated through its numpy export. Fitting a new SVR (LODO, centre reference) goes through
residual_svr.ResidualSVR, which imports sklearn only when .fit() is called."""

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .geometry import fit_height_offset
from .residual_svr import ResidualSVR, box_table
from .split import _POPCOUNT


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- dHash helpers (13) ----------
def dhash_gray(g: np.ndarray) -> np.ndarray:
    """Same arithmetic as split.dhash, from an already loaded grayscale image."""
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, :-1] > small[:, 1:]).flatten())


def min_hamming(query: np.ndarray, ref: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Smallest Hamming distance from every row of query (N,8) to the rows of ref (M,8)."""
    out = np.empty(len(query), int)
    for s in range(0, len(query), chunk):
        x = query[s : s + chunk, None, :] ^ ref[None, :, :]
        out[s : s + chunk] = _POPCOUNT[x].sum(axis=2).min(axis=1)
    return out


def pair_hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance of aligned rows a[i], b[i]."""
    return _POPCOUNT[a ^ b].sum(axis=1)


# ---------- frozen CAND ----------
class FrozenSVR:
    """A fitted residual SVR loaded from the protocol files; predicts with numpy only."""

    def __init__(self, geo: dict, params: dict):
        self.geo, self.params = geo, params
        self.model = ResidualSVR(
            geo["base_features"],
            {c: tuple(v) for c, v in geo["G"].items()},
            geo["classes"],
            geo["hyper"]["C"],
            geo["hyper"]["epsilon"],
            geo["hyper"]["gamma"],
            geo["z_floor"],
        )
        self.n_support_vectors = int(len(params["support_vectors"]))

    def predict(self, b: pd.DataFrame) -> np.ndarray:
        return self.model.predict_numpy(b, self.params)


def load_frozen_cand(protocol: dict, project_dir) -> FrozenSVR:
    """Load CAND from the files named in the protocol after checking their sha256. A mismatch raises ValueError."""
    files = protocol["cand"]["files"]
    paths = {}
    for k in ("npz", "geometry"):
        p = Path(project_dir) / files[k]["path"]
        if not p.exists() or sha256_file(p) != files[k]["sha256"]:
            raise ValueError(
                f"CAND file {files[k]['path']} is missing or differs from the sha256 in the protocol"
            )
        paths[k] = p
    geo = json.loads(paths["geometry"].read_text(encoding="utf-8"))
    with np.load(paths["npz"]) as z:
        params = {k: z[k] for k in z.files}
    return FrozenSVR(geo, params)


def fit_frozen_hyper(
    protocol: dict, cfg: dict, fit_rows: pd.DataFrame, z_col: str, classes
) -> tuple:
    """Refit CAND with the protocol's frozen hyper-parameters (no tuning) on fit_rows (GT boxes, GT class) against z_col.
    Returns (model, G) with G = fit_height_offset on the same rows."""
    c = protocol["cand"]
    if c["method"] == "YOLOFIT":
        raise NotImplementedError(
            "YOLO-fit CAND needs YOLO-matched fit boxes; refit it with the scripts/12 machinery"
        )
    G = fit_height_offset(fit_rows, z_col, classes)
    h = c["hyperparameters"]
    m = ResidualSVR(
        c["base_features"],
        G,
        classes,
        h["C"],
        h["epsilon"],
        h["gamma"],
        cfg["filter"]["min_z_m"],
    )
    return m.fit(box_table(fit_rows, "gt"), fit_rows[z_col].to_numpy()), G


# ---------- gates ----------
def decide_gates(r: dict, thr: dict, primary_evidence: str = "tracking") -> dict:
    """Gate verdicts G1-G6 and the recommendation, strictly from protocol thresholds.
    r: delta (est, lo, hi) = AbsRel CAND - V2-M near on Tracking; lodo_delta = the same on pooled LODO; lodo_wins (int or None);
    rc_cand, rc_v2m; ttc_mae_cand_dd, ttc_mae_v2m_dd, ttc_mae_cand_sc; p95_ms; g_minus_v2m_hi / lodo_g_minus_v2m_hi (upper CI end of
    G - V2-M, Tracking / pooled LODO). thr = protocol['gates'].
    primary_evidence == "lodo": G1, G2 and the G recommendation read the pooled LODO values (missing -> NOT EVALUATED), the Tracking
    delta is never used; G4, G5 stay on the Tracking secondary set.
    Statuses: PASS / FAIL / NOT EVALUATED (a missing input)."""

    def has(*k):
        return all(r.get(x) is not None for x in k)

    lodo = primary_evidence == "lodo"
    delta = r.get("lodo_delta") if lodo else r.get("delta")
    g_hi = r.get("lodo_g_minus_v2m_hi") if lodo else r.get("g_minus_v2m_hi")
    g = {}
    g["G1"] = ("PASS" if delta["hi"] < 0 else "FAIL") if delta else "NOT EVALUATED"
    g["G2"] = (
        ("PASS" if delta["est"] <= -thr["G2"]["g2_min_improvement"] else "FAIL")
        if delta
        else "NOT EVALUATED"
    )
    g["G3"] = (
        ("PASS" if r["lodo_wins"] >= thr["G3"]["g3_min_folds"] else "FAIL")
        if has("lodo_wins")
        else "NOT EVALUATED"
    )
    g["G4"] = (
        (
            "PASS"
            if r["rc_cand"] <= thr["G4"]["g4_rc_ratio_max"] * r["rc_v2m"]
            else "FAIL"
        )
        if has("rc_cand", "rc_v2m")
        else "NOT EVALUATED"
    )
    margin = thr["G5"]["g5_ttc_mae_margin_s"]
    g["G5"] = (
        ("PASS" if r["ttc_mae_cand_dd"] <= r["ttc_mae_v2m_dd"] + margin else "FAIL")
        if has("ttc_mae_cand_dd", "ttc_mae_v2m_dd")
        else "NOT EVALUATED"
    )
    g["G6"] = (
        ("PASS" if r["p95_ms"] <= thr["G6"]["g6_p95_ms_per_object"] else "FAIL")
        if has("p95_ms")
        else "NOT EVALUATED"
    )
    flags = []
    others_pass = all(g[k] == "PASS" for k in ("G1", "G2", "G3", "G4", "G6"))
    if all(v == "PASS" for v in g.values()):
        rec = "CAND"
    elif (
        others_pass
        and g["G5"] == "FAIL"
        and has("ttc_mae_cand_sc", "ttc_mae_v2m_dd")
        and r["ttc_mae_cand_sc"] <= r["ttc_mae_v2m_dd"] + margin
    ):
        rec = "CAND (distance) + scale-change TTC"
        flags.append(
            "split architecture: G5 failed for dist-diff TTC, scale-change TTC meets the G5 margin"
        )
    else:
        rec = "G" if g_hi is not None and g_hi < 0 else "V2-M"
        if any(v == "NOT EVALUATED" for v in g.values()):
            flags.append("a gate was NOT EVALUATED, so CAND cannot be recommended")
    if lodo:
        flags.append(
            "evidence sources: G1, G2 and G - V2-M = pooled LODO (dHash-cluster bootstrap); G3 = LODO folds; "
            "G4, G5 = Tracking secondary set (NOT EVALUATED if unavailable); G6 = measured numpy latency"
        )
    return dict(gates=g, recommendation=rec, flags=flags)


def check_secondary_sequences(seqs, never_score, p2_of, d3_p2) -> None:
    """Raise ValueError if a Tracking sequence to be scored for learned methods is in `never_score` (protocol list) or has the
    calibration of the Test day. p2_of: seq -> P2 numbers; d3_p2: P2 numbers of D3."""
    bad = [s for s in seqs if s in never_score]
    bad += [s for s in seqs if s not in bad and np.allclose(p2_of[s], d3_p2, atol=1e-3)]
    if bad:
        raise ValueError(
            f"refusing to score sequence(s) {bad}: near-duplicates of the Test day D3 / same calibration as D3"
        )


def git_guard(project_dir, paths, protocol_rel) -> dict:
    """Raise RuntimeError unless the protocol file is tracked and `paths` have no uncommitted change. Returns {'head': sha}."""

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(project_dir), *a], capture_output=True, text=True
        )

    if git("ls-files", "--error-unmatch", protocol_rel).returncode != 0:
        raise RuntimeError(f"{protocol_rel} is not committed")
    dirty = git("status", "--porcelain", "--", *paths).stdout.strip()
    if dirty:
        raise RuntimeError("uncommitted changes in protocol/src/scripts:\n" + dirty)
    return dict(head=git("rev-parse", "HEAD").stdout.strip())
# ---------- frozen method set (14, 16) ----------
def _height_fn(H: dict):
    return lambda b: (
        b.fy.to_numpy(float)
        * np.array([H[c] for c in b.cls])
        / (b.y2 - b.y1).to_numpy(float)
    )


def _g_fn(G: dict):
    from .geometry import apply_height_offset

    return lambda b: apply_height_offset(
        b.fy.to_numpy(float), G, b.cls, (b.y2 - b.y1).to_numpy(float)
    )


def frozen_methods(cfg: dict, protocol: dict, project_dir, fit: pd.DataFrame) -> tuple:
    """{ref: {method: predict(box_table) -> Z}} and an info dict. Nothing is tuned here.
    B1 = fixed textbook heights; V2-asis = H_eff of the baseline run; V2-M and G are fitted on `fit` against each reference;
    CAND for the protocol reference = the frozen npz; CAND for the other reference = refitted with the frozen hyper-parameters
    on the same fit set (sklearn needed), stated in info."""
    from .audit import REF_COL, REFS, for_ref, ref_height

    classes = cfg["filter"]["classes"]
    from .config import path_of

    H_asis = json.loads(
        (
            path_of(cfg, "outputs")
            / f"{cfg['v4']['audit']['baseline_stamp']}_distance_val_yolo"
            / "priors_eff.json"
        ).read_text()
    )["priors"]
    cand = load_frozen_cand(protocol, project_dir)
    out, info = (
        {},
        dict(
            cand_reference_in_protocol=cand.geo["reference"],
            cand_files_sha256_verified=True,
            n_support_vectors=cand.n_support_vectors,
            npz_bytes=int(
                (Path(project_dir) / protocol["cand"]["files"]["npz"]["path"])
                .stat()
                .st_size
            ),
        ),
    )
    for ref in REFS:
        f = for_ref(fit, ref)
        H, G = ref_height(f, ref, classes), fit_height_offset(f, REF_COL[ref], classes)
        m = {
            "B1": _height_fn(cfg["prior_fixed_h"]),
            "V2-asis": _height_fn(H_asis),
            "V2-M": _height_fn(H),
            "G": _g_fn(G),
        }
        if ref == cand.geo["reference"]:
            m["CAND"] = cand.predict
        else:
            model, _ = fit_frozen_hyper(protocol, cfg, f, REF_COL[ref], classes)
            m["CAND"] = model.predict
            info[f"cand_{ref}"] = (
                "refitted with the protocol's frozen hyper-parameters on the same fit set (the protocol stores only the near model)"
            )
        out[ref] = m
        info[f"V2-M_H_{ref}"], info[f"G_{ref}"] = H, {c: list(v) for c, v in G.items()}
    return out, info, cand
# ---------- CARLA rows (16) ----------
def carla_boxes(rows: pd.DataFrame, cfg: dict, boxes: str) -> tuple:
    """Box table, reference distance and camera id of CARLA rows, ready for the KITTI-fitted methods.
    boxes='gt': bbox_xyxy; boxes='yolo': det_box (rows without a detection are skipped). The class column is mapped to the
    KITTI prior classes with config yolo_to_kitti (car->Car, truck->Truck, bus->Truck, person->Pedestrian, bicycle/motorcycle->Cyclist);
    both box types use the same class (CARLA keeps no separate detector class). Returns (box_table, z, camera, n_unmapped)."""
    cc = cfg["v4"]["carla"]
    box_col = "bbox_xyxy" if boxes == "gt" else "det_box"
    r = rows[rows[box_col].notna()]
    cls = r[cc["class_column"]].map(cfg["yolo_to_kitti"])
    ok = cls.notna()
    r, cls = r[ok], cls[ok]
    xy = np.array([list(v) for v in r[box_col]], float).reshape(-1, 4)
    b = pd.DataFrame(dict(x1=xy[:, 0], y1=xy[:, 1], x2=xy[:, 2], y2=xy[:, 3]))
    for k in ("fx", "fy", "cx", "cy", "img_w", "img_h"):
        b[k] = r[k].to_numpy(float)
    b["cls"] = cls.to_numpy()
    return (
        b,
        r[cc["reference_column"]].to_numpy(float),
        r["camera_id"].to_numpy(),
        int((~ok).sum()),
    )
