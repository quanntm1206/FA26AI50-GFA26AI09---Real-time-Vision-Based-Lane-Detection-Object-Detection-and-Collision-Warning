import cv2, glob, os, json, sys
root = "E:/A73_raw"
rows = []
for p in sorted(glob.glob(root + "/**/*", recursive=True)):
    if os.path.splitext(p)[1].lower() not in (".mp4", ".avi"):
        continue
    c = cv2.VideoCapture(p); n = c.get(cv2.CAP_PROP_FRAME_COUNT); fps = c.get(cv2.CAP_PROP_FPS)
    w, h = int(c.get(3)), int(c.get(4)); c.release()
    rel = os.path.relpath(p, root).replace(os.sep, "/")
    rows.append({"file": rel, "w": w, "h": h, "fps": round(fps, 2), "frames": int(n), "min": round(n / fps / 60, 2) if fps else None,
                 "gb": round(os.path.getsize(p) / 1e9, 3)})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
by = {}
for r in rows:
    k = r["file"].split("/")[0] + "/" + (r["file"].split("/")[1] if r["file"].startswith("drive") else "")
    s = by.setdefault(k, [0, 0, 0.0, set()]); s[0] += 1; s[1] += r["min"] or 0; s[2] += r["gb"]; s[3].add(f"{r['w']}x{r['h']}@{r['fps']}")
for k, s in by.items():
    print(k, "clips", s[0], "min", round(s[1], 1), "GB", round(s[2], 2), sorted(s[3]))
