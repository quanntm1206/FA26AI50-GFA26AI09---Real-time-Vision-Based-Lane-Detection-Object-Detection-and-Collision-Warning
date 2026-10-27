"""How many blur boxes are implausibly large for a face/plate, per generation and score?"""
import json, sys
from collections import Counter
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
W, H = 1920, 1080
c = Counter(); frames_big = set(); tot = 0
for r in rows:
    for b in r["boxes"]:
        tot += 1
        a = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
        k = ">3%" if a > 0.03 else "1-3%" if a > 0.01 else "0.3-1%" if a > 0.003 else "<0.3%"
        c[(b[5], b[6], k, "hi" if b[4] >= 0.6 else "lo")] += 1
        if a > 0.01:
            frames_big.add(r["frame_file"])
print("total boxes", tot, "frames", len(rows), "frames with a box >1% of image:", len(frames_big))
for k in sorted(c): print(k, c[k])
