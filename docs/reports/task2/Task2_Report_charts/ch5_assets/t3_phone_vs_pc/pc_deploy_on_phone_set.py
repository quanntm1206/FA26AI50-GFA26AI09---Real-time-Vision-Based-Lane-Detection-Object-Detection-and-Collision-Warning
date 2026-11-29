"""Review R11/M6: phone int8 detector (mAP50-95 0.142 on its 1,000-image BDD val set) was compared with the PC @960 number on the full
10k val. Here: the PC deploy config (yolov8s seed17 @960 FP16) and the same weights @320 on EXACTLY the phone's 1,000 images, one matcher.
@320 is a matcher sanity check against the reported pc_fp32 (ONNX @320) 0.154.

  python pc_deploy_on_phone_set.py <phone results.json> <best.pt> <bdd data.yaml> <out.json>
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils import metrics as UM

res_json, pt, data_yaml, out = (Path(a) for a in sys.argv[1:5])
ids = [it["id"] for it in json.loads(res_json.read_text(encoding="utf-8"))["items"]]
c = yaml.safe_load(data_yaml.read_text()); root = Path(c["path"])
imgs = [root / c["val"] / f"{i}.jpg" for i in ids]
assert len(imgs) == 1000 and all(p.exists() for p in imgs)
iouv = torch.linspace(0.5, 0.95, 10)


def map_run(imgsz):
    m = YOLO(str(pt), task="detect")
    stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
    for p in imgs:
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        r = m.predict(im, imgsz=imgsz, half=True, conf=0.001, max_det=300, verbose=False)[0]
        lab = root / "labels" / "val" / (p.stem + ".txt")
        g = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        gb = torch.tensor(g[:, 1:5], dtype=torch.float32)
        if len(gb):
            gb = torch.stack([(gb[:, 0] - gb[:, 2] / 2) * w, (gb[:, 1] - gb[:, 3] / 2) * h, (gb[:, 0] + gb[:, 2] / 2) * w, (gb[:, 1] + gb[:, 3] / 2) * h], 1)
        gc = torch.tensor(g[:, 0], dtype=torch.float32)
        pb, pc, pconf = r.boxes.xyxy.cpu().float(), r.boxes.cls.cpu().float(), r.boxes.conf.cpu().float()
        correct = np.zeros((len(pb), 10), bool)
        if len(pb) and len(gb):
            iou = UM.box_iou(gb, pb)
            for j, t in enumerate(iouv):
                x = torch.nonzero((iou >= t) & (gc[:, None] == pc[None]))
                if x.shape[0]:
                    mt = torch.cat((x, iou[x[:, 0], x[:, 1]][:, None]), 1).numpy()
                    mt = mt[mt[:, 2].argsort()[::-1]]
                    mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
                    mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
                    correct[mt[:, 1].astype(int), j] = True
        stats["tp"].append(correct); stats["conf"].append(pconf.numpy()); stats["pred_cls"].append(pc.numpy()); stats["target_cls"].append(gc.numpy())
    s = {k: np.concatenate(v, 0) for k, v in stats.items()}
    ap = UM.ap_per_class(s["tp"], s["conf"], s["pred_cls"], s["target_cls"])[5]
    return {"mAP50_95": float(ap.mean()), "mAP50": float(ap[:, 0].mean())}


doc = {"schema": "pc-deploy-on-phone-set-v1", "images": len(imgs), "weights": str(pt), "pc_960_fp16": map_run(960), "pc_320_fp16": map_run(320)}
out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
print(json.dumps(doc, indent=1))
