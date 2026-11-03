"""Task 3 ablation (dev split only, NOT a TRK-01 result): BoT-SORT as protocol (gmc_method sparseOptFlow) vs gmc_method none,
yolov8s seed17 @960 conf 0.25, KITTI tracking DEV 0000-0010. Motivation: tracker_cost_4060.json — GMC costs ~15 ms/frame on 1080p.
Wraps track_tools.kitti_eval; only the tracker yaml differs (written to the output dir and hashed in the result).

  python gmc_ablation.py <repo> <result_yolov8s_seed17.json> <kitti root> <out dir>
"""
import json
import sys
from pathlib import Path

import yaml

repo, result, kitti, out = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(repo / "Phân chia/Integration_Triet_Khang/machine"))
import track_tools as T  # noqa: E402

DEV = [f"{i:04d}" for i in range(11)]
orig = T.frozen_tracker_yaml
res = {}
for variant, gmc in (("botsort_protocol", None), ("botsort_no_gmc", "none")):
    def patched(dst_dir, tracker="botsort", _gmc=gmc):
        p = orig(dst_dir, tracker)
        if _gmc is not None:
            c = yaml.safe_load(p.read_text())
            c["gmc_method"] = _gmc
            p.write_text(yaml.safe_dump(c))
        return p
    T.frozen_tracker_yaml = patched
    if gmc is not None:
        T.assert_tracker_protocol_sha = lambda *a, **k: None  # ablation variant intentionally differs
    d = out / variant
    m = T.kitti_eval(result, kitti, d, DEV, "0", conf=0.25, imgsz=960, tracker="botsort", half=True)
    res[variant] = m.get("overall", m) if isinstance(m, dict) else m
    print(variant, json.dumps(res[variant], default=str)[:600], flush=True)
(out / "gmc_ablation_dev.json").write_text(json.dumps(res, indent=1, default=str))
print("GMC DONE")
