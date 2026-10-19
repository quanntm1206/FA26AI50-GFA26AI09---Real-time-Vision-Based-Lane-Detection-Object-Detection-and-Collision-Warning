"""Generate Figure-C style brake plots for the report pack heroes. No CARLA needed."""
from __future__ import annotations
import json
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise SystemExit("matplotlib required: pip install matplotlib") from e

FRAMES = Path(r"D:/FA26AI71_crash/cv21d_p3_highway_sys_b1.0_R30/frames.jsonl")
OUT = Path(__file__).resolve().parent / "figures"
HEROES = [
    ("ep050_CCRs_ClearNoon_50kmh_charger_2020_ov50", 6.5),
    ("ep140_CCRb_ClearNoon_50kmh_charger_2020_g40_a6_ov50", 13.3),
    ("ep095_CCRm_ClearNoon_30kmh_c3_ov-50", 20.3),
    ("ep000_CCRs_ClearNoon_10kmh_charger_2020_ov100", 35.0),
    ("ep144_MOTO_ClearNoon_10kmh_zx125_ov50", 28.0),
]


def main() -> int:
    if not FRAMES.exists():
        print("MISSING", FRAMES)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    by_ep: dict[str, list] = {ep: [] for ep, _ in HEROES}
    for line in FRAMES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ep = r.get("episode")
        if ep in by_ep:
            by_ep[ep].append(r)
    for ep, t_brake in HEROES:
        rows = sorted(by_ep[ep], key=lambda x: float(x["t_s"]))
        if not rows:
            print("NO_ROWS", ep)
            continue
        t = [float(r["t_s"]) for r in rows]
        v = [float(r["gt_speed_mps"]) * 3.6 for r in rows]
        g = [float(r["gt_gap_m"]) for r in rows]
        fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        ax[0].plot(t, v)
        ax[0].axvline(t_brake, ls="--", color="C3")
        ax[0].set_ylabel("ego km/h")
        ax[0].set_title(ep)
        ax[1].plot(t, g)
        ax[1].axvline(t_brake, ls="--", color="C3")
        ax[1].set_ylabel("gap m")
        ax[1].set_xlabel("t_s")
        fig.tight_layout()
        dest = OUT / f"fig_C_{ep.split('_')[0]}_brake.png"
        fig.savefig(dest, dpi=150)
        plt.close(fig)
        print("WROTE", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
