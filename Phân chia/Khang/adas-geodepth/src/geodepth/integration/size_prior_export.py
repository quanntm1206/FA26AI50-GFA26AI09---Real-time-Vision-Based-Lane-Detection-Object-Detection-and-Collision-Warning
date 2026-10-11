"""Fill the handoff size_prior_v1 template from fitted priors (KITTI train) + cited public statistics."""
from __future__ import annotations

import copy
import math

ACCESSED = "accessed 2026-10-08"
NUSCENES_SRC = ("nuScenes per-class mean box size (l, w, h) used as anchors in mmdetection3d "
                "configs/ssn/ssn_hv_secfpn_sbn-all_16xb2-2x_nus-3d.py "
                "https://github.com/open-mmlab/mmdetection3d/blob/main/configs/ssn/ssn_hv_secfpn_sbn-all_16xb2-2x_nus-3d.py")
# nuScenes means (KITTI has no bus or motorcycle class). sigma is NOT published there: we use 10 % of the height,
# stated as an assumption in the citation (the gate only checks positivity; the report flags it).
NUSCENES = {"bus": (11.1885991, 2.94046906, 3.47030982), "motorcycle": (2.09973778, 0.76279481, 1.44403034)}
ASSUMED_REL_SIGMA = 0.10
# runtime vehicle_type label -> fitted prior keys. 'pickup' = car head only: truck-head 'pickup' boxes on KITTI are
# real trucks (H 3.2 m) and the hook never uses this entry for truck detections (prediction-conditioned on KITTI train) to pool
TYPE_SOURCES = {"low": ["car:low"], "tall": ["car:tall"], "minibus_van": ["car:minibus_van"],
                "pickup": ["car:pickup"], "work_van": ["truck:work_van"],
                "heavy_truck": ["truck:articulated_truck", "truck:single_unit_truck"]}


def pool(entries: list[dict]) -> dict:
    """Pool groups by count: weighted means; sigma = std of the mixture (within + between groups)."""
    n = sum(e["n"] for e in entries)
    mean = {k: sum(e[k] * e["n"] for e in entries) / n for k in ("height_m", "width_m", "length_m")}
    var = sum(e["n"] * (e["sigma_m"] ** 2 + (e["height_m"] - mean["height_m"]) ** 2) for e in entries) / n
    return {**mean, "sigma_m": math.sqrt(var), "n": n}


def _entry(p: dict, citation: str) -> dict:
    return {"length_m": round(p["length_m"], 4), "width_m": round(p["width_m"], 4), "height_m": round(p["height_m"], 4),
            "sigma_m": round(p["sigma_m"], 4), "citation": citation}


def build_size_prior(template: dict, class_priors: dict, type_priors: dict, *, kitti_citation: str) -> dict:
    out = copy.deepcopy(template)
    out["status"] = "filled"
    for name in out["classes"]:
        if name in NUSCENES:
            length, w, h = NUSCENES[name]
            out["classes"][name] = _entry({"length_m": length, "width_m": w, "height_m": h, "sigma_m": h * ASSUMED_REL_SIGMA},
                                          f"{NUSCENES_SRC} ({ACCESSED}); sigma = 10 % of height (assumption, not published)")
        else:
            p = class_priors[name]
            out["classes"][name] = _entry(p, f"{kitti_citation}; n = {p['n']} ({ACCESSED})")
    for label, keys in TYPE_SOURCES.items():
        found = [type_priors[k] for k in keys if k in type_priors]
        p = pool(found)
        out["vehicle_types"][label] = _entry(
            p, f"{kitti_citation}; objects predicted as {'+'.join(keys)} by the handoff classifier, n = {p['n']} ({ACCESSED})")
    return out
