"""Draw one pipeline result on the frame (lanes, ego boundaries, boxes with Z/TTC, FCW + lane banner)."""

import cv2
import numpy as np

COL = {
    0: (80, 200, 80),
    1: (0, 200, 255),
    2: (0, 0, 255),
}  # BGR: Safe / Warning / Critical
NAMES = ["Safe", "Warning", "Critical"]


def draw(bgr, r: dict):
    img = bgr.copy()
    lane = r.get("lane")
    if lane:
        for i, ln in enumerate(lane["lanes"]):
            ego = i in lane["ego_idx"]
            pts = np.asarray(ln["pts"], np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                img,
                [pts],
                False,
                (255, 255, 0) if ego else (180, 180, 180),
                3 if ego else 1,
            )
    for o in r["objects"]:
        x1, y1, x2, y2 = map(int, o["box"])
        c = COL[o["level"]] if o["in_path"] else (160, 160, 160)
        if o.get("cutin"):  # cut-in channel (adas.policies.CutInTracker)
            c = (255, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 3 if o.get("cutin") else 2)
        ttc = "-" if o["ttc_s"] is None else f"{o['ttc_s']:.1f}s"
        cv2.putText(
            img,
            f"{o['cls']} {o['z_m']:.0f}m {ttc}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            c,
            1,
            cv2.LINE_AA,
        )
    lvl = r["fcw_level"]
    banner = f"FCW {NAMES[lvl]} | corridor={r['corridor_rule']}"
    if r.get("cutin_alert"):
        banner += " | CUT-IN"
    if r.get("ego_speed_mps") is not None:
        banner += f" | v={r['ego_speed_mps'] * 3.6:.0f}km/h"
        if r.get("thw_s") is not None:
            banner += f" THW={r['thw_s']:.1f}s"
        if r.get("fcw_muted_low_speed"):
            banner += " (FCW muted: low speed)"
    if lane:
        banner += f" | lane L={lane['marking']['left']} R={lane['marking']['right']}"
        ev = [e.get("type") for e in lane["events"]]
        if ev:
            banner += " | " + ",".join(map(str, ev))
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(
        img, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[lvl], 1, cv2.LINE_AA
    )
    return img
