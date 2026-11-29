"""amendment 67: CAMP 3-tiered inverse-TTC imminent crash alert (pure model).

Kiefer, Cassar, Flannagan, LeBlanc, Palmer, Deering, Shulman (2003), "Forward collision warning requirements project: refining the CAMP
crash alert timing approach ...", NHTSA / CAMP final report, ROSAP dot/34015, Appendix E pseudo-code (parameters verbatim); model also in
Kiefer, LeBlanc & Flannagan (2005), Accident Analysis & Prevention 37(2) 295-303, doi 10.1016/j.aap.2004.09.003.

camp_alert(range, VF, VL, aF, aL) -> (alert, Ra): imminent alert iff range < Ra = DTR + BOR (metres, m/s, m/s^2; accelerations negative for
braking).
"""
from __future__ import annotations

import math

CAMP_PARAMS = {
    "astat": 9.073, "bstat": -24.225,      # lead stationary
    "amove": 6.092, "bmove": -12.584,      # lead moving at constant speed
    "adecel": 6.092, "bdecel": -18.816,    # lead moving and braking
    "c": -0.1195,                          # speed term, m/s
    "P": 0.75,
    "VFmin": 4.47, "VLstopped": 2.23,
    "aLtrans1": -0.49, "aLtrans2": -0.98,
    "DT": 1.18 + 0.20,                     # driver RT + brake delay, interface delay 0
}


def camp_ab(vl: float, al: float, p: dict = CAMP_PARAMS) -> tuple[float, float]:
    """(a, b) of the case: stationary / moving / braking, linear interpolation between aLtrans1 and aLtrans2."""
    if vl < p["VLstopped"]:
        return p["astat"], p["bstat"]
    if al > p["aLtrans1"]:
        return p["amove"], p["bmove"]
    if al < p["aLtrans2"]:
        return p["adecel"], p["bdecel"]
    r = (al - p["aLtrans2"]) / (p["aLtrans1"] - p["aLtrans2"])
    return p["adecel"] + r * (p["amove"] - p["adecel"]), p["bdecel"] + r * (p["bmove"] - p["bdecel"])


def camp_alert(range_m: float, vf: float, vl: float, af: float = 0.0, al: float = 0.0,
               p: dict = CAMP_PARAMS) -> tuple[bool, float]:
    """CAMP Appendix E: (imminent alert, Ra). Non-finite input -> (False, 0)."""
    if not all(math.isfinite(x) for x in (range_m, vf, vl, af, al)):
        return False, 0.0
    if vl < 0:
        vl, al = 0.0, 0.0
    dt = p["DT"]
    vfp = max(vf + af * dt, 0.0)
    vlp = max(vl + al * dt, 0.0)
    if vf < p["VFmin"] or vfp < vlp:
        return False, 0.0
    if vlp > 0:
        dtr = (vf - vl) * dt + 0.5 * (af - al) * dt * dt
    else:
        dtr = vf * dt + 0.5 * af * dt * dt
        if vl > 0 and al < 0:          # lead stops during DT (pseudo-code: + VL^2 / 2 / aL; aL < 0 here)
            dtr += vl * vl / 2.0 / al
    a, b = camp_ab(vl, al, p)
    big_l = math.log(1.0 / p["P"] - 1.0)
    den = big_l - a - p["c"] * vfp
    bor = b * (vfp - vlp) / den if den != 0 else 0.0
    ra = dtr + bor
    return bool(range_m < ra), ra
