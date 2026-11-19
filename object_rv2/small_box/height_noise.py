"""Small-box study, measurement 4. Frame-to-frame noise of box height by height bin on the A73 dev logs (10 Hz, yolov8s + BoT-SORT).
sigma = 1.4826 * MAD of the second difference of ln(h) / sqrt(6) (white noise on ln h gives var(d2) = 6 sigma^2; a smooth trend
cancels). rate_noise = sqrt(2) * sigma / 0.3 is the error of d(ln h)/dt over the 0.3 s scale window, compared with the 1/3 per second
of a true TTC of 3 s: signal/noise = (1/3) / rate_noise. Single-frame estimate; the runtime Kalman filter reduces it.
  python height_noise.py --out /mnt/d/FA26AI71_d4/small_box/height_noise_v1.json"""
import argparse, glob, json, math, os, statistics as st
from collections import defaultdict
from pathlib import Path

RUNS = os.path.expanduser("~/fcwa73v2_outputs/*/runtime/parallel/track_frames.jsonl")
LABELS = {"car", "truck", "bus"}
BINS = [(0, 16), (16, 20), (20, 25), (25, 32), (32, 48), (48, 64), (64, 96), (96, 1e9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d2 = defaultdict(list)
    for p in sorted(glob.glob(RUNS)):
        tracks = defaultdict(list)
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                for det in json.loads(line).get("detections") or []:
                    if det.get("label") in LABELS and not det.get("truncated"):
                        b = det["bbox_xyxy_px"]
                        tracks[det["track_id"]].append((i, b[3] - b[1]))
        for t in tracks.values():
            for (i0, h0), (i1, h1), (i2, h2) in zip(t, t[1:], t[2:]):
                if i1 == i0 + 1 and i2 == i1 + 1 and min(h0, h1, h2) > 0:
                    k = next(f"{x}-{y if y < 1e9 else 'inf'}" for x, y in BINS if x <= h1 < y)
                    d2[k].append(math.log(h2) - 2 * math.log(h1) + math.log(h0))
    rows = {}
    for x, y in BINS:
        k = f"{x}-{y if y < 1e9 else 'inf'}"
        v = d2[k]
        med = st.median(v)
        sigma = 1.4826 * st.median(abs(e - med) for e in v) / math.sqrt(6)
        noise = math.sqrt(2) * sigma / 0.3
        rows[k] = {"n": len(v), "sigma_ln_h": sigma, "sigma_px_at_bin_low": sigma * max(x, 8), "rate_noise_per_s": noise, "signal_noise_ttc3s": (1 / 3) / noise if noise else None}
        print(k, rows[k])
    Path(a.out).write_text(json.dumps({"note": __doc__, "bins": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
