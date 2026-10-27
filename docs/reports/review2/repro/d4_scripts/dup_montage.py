"""Side-by-side thumbnails of the first near-duplicate pairs (internal visual check only)."""
import json
import cv2, numpy as np
J = json.load(open(r"E:\wt_d4\docs\reports\review2\charts\near_duplicates.json"))
A = r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004"
B = r"\\wsl.localhost\Ubuntu-E\home\admin_mugen\adas_object_work\datasets\bdd100k_det_yolo\images"
rd = lambda p: cv2.resize(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), (320, 180))
rows = []
for q, t, d in J["bdd_val_vs_train"]["examples"][:4]:
    rows.append(np.hstack([rd(f"{B}\\val\\{q}"), rd(f"{B}\\train\\{t}")]))
for q, t, d in J["a73_eval_vs_silver"]["examples"][:4]:
    rows.append(np.hstack([rd(f"{A}\\{q}"), rd(f"{A}\\{t}")]))
cv2.imwrite(r"D:\FA26AI71_d4\dup_check.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
print({k: {kk: v[kk] for kk in ("queries", "targets", "le4", "le8")} for k, v in J.items() if isinstance(v, dict)})
