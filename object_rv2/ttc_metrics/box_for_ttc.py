"""W0 (plan object-improve-ttc-fp-speed-d5): detector-only quality for TTC on KITTI Tracking training (all 21 sequences,
every frame, 10 Hz), no fusion code involved. Per detector (result json or .pt; imgsz 960, conf 0.25 unless overridden):
  1 jitter      : for GT vehicle tracks (Car/Van/Truck, truncated <= 1, occluded <= 1) matched in consecutive frames
                  (greedy IoU >= 0.5): e = dln(h_pred) - dln(h_gt); report RMS and robust std (1.4826 MAD), by GT distance bin
  2 ttc_scale   : TTC from box height with the project's E2 estimator (Theil-Sen slope of ln h over the trailing 1.0 s,
                  >= 6 points, TTC = 1/slope) on predicted vs GT box heights of the same track; truth TTC from GT 3D z
                  (TTC = z / closing speed, closing > 0.3 m/s, Theil-Sen on z). MAE over frames with GT TTC <= 10 s and both finite
  3 first_seen  : per approaching GT vehicle track (z decreases >= 5 m), GT distance when the detector first has >= 3 matched
                  frames in a 5-frame window (larger = earlier warning possible); median and share detected beyond 40 m
  4 fp_front    : unmatched predictions of the 7 collision classes, centre within the middle third of the image width,
                  IoU < 0.1 with every GT box and DontCare region, per minute of video
Bootstrap (2000, seed 17) over sequences for the differences vs the first model. Predictions cached per model.
  python box_for_ttc.py --model base=<result.json|pt> --model d1=<...> --out box_for_ttc_v1.json"""
import argparse, hashlib, json, math, statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

K = Path("/mnt/e/Đồ án/data/canonical/KITTI/Tracking/training")
VEH = {"Car", "Van", "Truck"}
SEVEN = {"pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"}
BINS = ((0, 20), (20, 40), (40, 60), (60, 200))
HZ = 10.0
TTC_CAP = 20.0   # s, predicted TTC above this is set to it (truth TTC is <= 10 s by selection)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def load_gt():
    """seq -> frame -> list of (track_id, type, box, z, eligible)"""
    gt = defaultdict(lambda: defaultdict(list))
    for lab in sorted((K / "label_02").glob("*.txt")):
        for line in lab.read_text().splitlines():
            f = line.split()
            fr, tid, typ, trunc, occ = int(f[0]), int(f[1]), f[2], float(f[3]), int(f[4])
            box = [float(x) for x in f[6:10]]; z = float(f[15])
            gt[lab.stem][fr].append((tid, typ, box, z, typ in VEH and trunc <= 1 and occ <= 1))
    return gt


def frames_of(seq):
    return sorted((K / "image_02" / seq).glob("*.png"))


def predict(weights: Path, cache: Path, imgsz: int, conf: float):
    if cache.exists():
        return json.loads(cache.read_text())
    from ultralytics import YOLO
    model = YOLO(str(weights)); out = {}
    for seq in sorted(p.name for p in (K / "image_02").iterdir()):
        imgs = frames_of(seq); out[seq] = {}
        for i in range(0, len(imgs), 16):
            for p, r in zip(imgs[i:i + 16], model.predict([str(x) for x in imgs[i:i + 16]], imgsz=imgsz, conf=conf,
                                                          half=True, verbose=False)):
                out[seq][str(int(p.stem))] = [[r.names[int(c)], [round(v, 2) for v in b.tolist()], round(float(s), 4)]
                                             for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(out))
    return out


def resolve(spec: str) -> Path:
    p = Path(spec)
    if p.suffix == ".json":
        r = json.loads(p.read_text())
        for w in (Path(r["best_pt"]["path"]), p.parent / f"{r['model']}_best.pt"):
            if w.is_file():
                return w
        raise SystemExit(f"weights of {p} not found")
    return p


def theil_sen(t, y):
    s = [(y[j] - y[i]) / (t[j] - t[i]) for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] > t[i]]
    return float(np.median(s)) if s else None


def match(gts, preds):
    """greedy IoU >= 0.5 over eligible vehicle GT (largest first) vs vehicle-class predictions -> {gt_idx: pred_idx}"""
    order = sorted([i for i, g in enumerate(gts) if g[4]], key=lambda i: -(gts[i][2][2] - gts[i][2][0]) * (gts[i][2][3] - gts[i][2][1]))
    used, m = set(), {}
    for i in order:
        best, bj = 0.5, None
        for j, (lab, pb, _) in enumerate(preds):
            if j not in used and lab in ("car", "truck", "bus") and iou(gts[i][2], pb) >= best:
                best, bj = iou(gts[i][2], pb), j
        if bj is not None:
            used.add(bj); m[i] = bj
    return m


def per_sequence(gt, P):
    """returns seq -> dict of raw lists (for bootstrap over sequences)"""
    res = {}
    for seq, frames in gt.items():
        pred = P.get(seq, {})
        tracks = defaultdict(dict)        # tid -> fr -> (h_gt, h_pred|None, z)
        fp_front, n_frames, W = 0, 0, 1242.0
        for fr in sorted(frames):
            gts = frames[fr]; preds = [p for p in pred.get(str(fr), []) if p[2] >= 0.25]
            n_frames += 1
            m = match(gts, preds)
            for i, g in enumerate(gts):
                if g[4]:
                    tracks[g[0]][fr] = (g[2][3] - g[2][1], (preds[m[i]][1][3] - preds[m[i]][1][1]) if i in m else None, g[3])
            matched_pred = set(m.values())
            for j, (lab, pb, _) in enumerate(preds):
                if j in matched_pred or lab not in SEVEN:
                    continue
                cx = (pb[0] + pb[2]) / 2
                if W / 3 <= cx <= 2 * W / 3 and max([iou(pb, g[2]) for g in gts] or [0.0]) < 0.1:
                    fp_front += 1
        jit, jit_bin = [], defaultdict(list); ttc_err = []; first = []
        for tid, d in tracks.items():
            frs = sorted(d)
            for a, b in zip(frs, frs[1:]):
                if b == a + 1 and d[a][1] and d[b][1] and d[a][0] > 0 and d[b][0] > 0:
                    e = math.log(d[b][1] / d[a][1]) - math.log(d[b][0] / d[a][0])
                    jit.append(e); z = d[b][2]
                    for lo, hi in BINS:
                        if lo <= z < hi:
                            jit_bin[f"{lo}-{hi}"].append(e)
            for k, fr in enumerate(frs):     # TTC at frame fr from trailing 1 s
                win = [f for f in frs if fr - 10 < f <= fr]
                if len(win) < 6:
                    continue
                t = [f / HZ for f in win]
                vz = theil_sen(t, [d[f][2] for f in win])
                if vz is None or -vz <= 0.3:
                    continue
                ttc_gt = d[fr][2] / -vz
                if ttc_gt > 10:
                    continue
                pw = [f for f in win if d[f][1]]
                if len(pw) < 6:
                    continue
                sp = theil_sen([f / HZ for f in pw], [math.log(d[f][1]) for f in pw])
                if sp is None or sp <= 0:
                    continue
                ttc_err.append(abs(min(1.0 / sp, TTC_CAP) - ttc_gt))   # near-zero slope -> huge TTC: cap like a warning horizon
            zs = [d[f][2] for f in frs]
            if len(frs) >= 10 and zs[0] - min(zs) >= 5:      # approaching track
                hit = None
                for k in range(len(frs)):
                    w = frs[k:k + 5]
                    if sum(1 for f in w if d[f][1]) >= 3:
                        hit = d[w[0]][2]; break
                first.append(hit if hit is not None else 0.0)
        res[seq] = {"jit": jit, "jit_bin": dict(jit_bin), "ttc_err": ttc_err, "first": first, "fp_front": fp_front,
                    "minutes": n_frames / HZ / 60}
    return res


def summary(rs, seqs):
    jit = [e for s in seqs for e in rs[s]["jit"]]; tt = [e for s in seqs for e in rs[s]["ttc_err"]]
    first = [x for s in seqs for x in rs[s]["first"]]
    j = np.asarray(jit, dtype=float)
    mad = float(np.median(np.abs(j - np.median(j)))) * 1.4826 if jit else None   # median once, not per element
    return {"jitter_rms": float(np.sqrt(np.mean(j * j))) if jit else None, "jitter_robust_std": mad,
            "n_pairs": len(jit), "ttc_mae_s": st.mean(tt) if tt else None, "ttc_median_s": st.median(tt) if tt else None,
            "n_ttc": len(tt), "first_seen_median_m": st.median(first) if first else None,
            "first_seen_beyond_40m": sum(1 for x in first if x >= 40) / len(first) if first else None, "n_tracks": len(first),
            "fp_front_per_min": sum(rs[s]["fp_front"] for s in seqs) / sum(rs[s]["minutes"] for s in seqs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=<result.json|weights.pt>[@imgsz]; @imgsz overrides --imgsz for that model")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--cache", type=Path, default=Path("/mnt/d/FA26AI71_d4/w0/kitti_preds"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gt = load_gt(); seqs = sorted(gt)
    out = {"note": __doc__, "imgsz": a.imgsz, "models": {}, "diff_vs_first": {}}
    per = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        path, _, sz = path.partition("@")
        sz = int(sz or a.imgsz)
        w = resolve(path)
        sha = hashlib.sha256(w.read_bytes()).hexdigest()
        P = predict(w, a.cache / f"{name}_{sha[:8]}_{sz}.json", sz, 0.05)
        per[name] = per_sequence(gt, P)
        out["models"][name] = {"weights_sha256": sha, "imgsz": sz, **summary(per[name], seqs),
                               "jitter_by_gt_distance": {k: math.sqrt(sum(e * e for e in v) / len(v))
                                                         for k, v in sorted(((b, [e for s in seqs for e in per[name][s]["jit_bin"].get(b, [])])
                                                                             for b in [f"{lo}-{hi}" for lo, hi in BINS])) if v}}
        print(name, json.dumps(out["models"][name]))
    names = list(per); base = names[0]; rng = np.random.default_rng(17)
    keys = ("jitter_rms", "ttc_mae_s", "first_seen_median_m", "fp_front_per_min")
    for n in names[1:]:
        boots = {k: [] for k in keys}
        for _ in range(2000):
            sample = list(rng.choice(seqs, size=len(seqs), replace=True))
            sa, sb = summary(per[n], sample), summary(per[base], sample)
            for k in keys:
                if sa[k] is not None and sb[k] is not None:
                    boots[k].append(sa[k] - sb[k])
        out["diff_vs_first"][f"{n}-{base}"] = {k: {"mean": out["models"][n][k] - out["models"][base][k],
                                                    "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                                               for k, v in boots.items() if v}
        print(n, "-", base, json.dumps(out["diff_vs_first"][f"{n}-{base}"]))
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
