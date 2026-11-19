"""Audit sheets for the blurred D4 frames: (1) 50 frames (seed 17 sample) as a 5x10 grid of 384x216 thumbnails,
(2) zoomed crops of the 24 largest blurred boxes (before | after) to check the blur strength. Internal only (faces/plates)."""
import json, random, sys
from pathlib import Path
import cv2, numpy as np

A = Path(sys.argv[1]); OUT = Path(sys.argv[2]); AUD = OUT / "audit"; AUD.mkdir(exist_ok=True)
rows = [json.loads(l) for l in open(OUT / "manifest.jsonl", encoding="utf-8")]
rd = lambda p: cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
random.seed(17); pick = random.sample(rows, min(50, len(rows)))
th = []
for r in pick:
    im = cv2.resize(rd(OUT / "images" / r["frame_file"]), (384, 216), interpolation=cv2.INTER_AREA)
    cv2.putText(im, f"f{r['n_face']} p{r['n_lp']}", (4, 18), 0, 0.6, (0, 255, 255), 2)
    th.append(im)
while len(th) % 5: th.append(np.zeros_like(th[0]))
for k in range(0, len(th), 25):
    blk = th[k:k + 25]
    while len(blk) < 25: blk.append(np.zeros_like(th[0]))
    cv2.imwrite(str(AUD / f"grid_{k // 25}.jpg"), np.vstack([np.hstack(blk[i:i + 5]) for i in range(0, 25, 5)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
boxes = sorted(((b[2] - b[0]) * (b[3] - b[1]), r["frame_file"], b) for r in rows for b in r["boxes"])[-24:]
cr = []
for _, ff, b in boxes:
    o, n = rd(A / ff), rd(OUT / "images" / ff)
    x1, y1, x2, y2 = (int(v) for v in b[:4]); pad = 20
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad); x2, y2 = min(o.shape[1], x2 + pad), min(o.shape[0], y2 + pad)
    pair = np.hstack([cv2.resize(o[y1:y2, x1:x2], (160, 120)), cv2.resize(n[y1:y2, x1:x2], (160, 120))])
    cv2.putText(pair, f"{b[5]} g{b[6]}", (4, 14), 0, 0.45, (0, 255, 255), 1)
    cr.append(pair)
cv2.imwrite(str(AUD / "crops_before_after.jpg"), np.vstack([np.hstack(cr[i:i + 4]) for i in range(0, 24, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("audit sheets in", AUD)
