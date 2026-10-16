"""One variant of gmc_scale_protocol_v1.json on KITTI tracking (dev or held-out). GMC_TARGET_W env selects the variant (unset = protocol).

  GMC_TARGET_W=320 python gmc_scale_kitti.py <repo> <result json> <kitti root> <out dir> dev|heldout
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gmcpatch"))
import gmc_scale_patch  # noqa: E402,F401  (no-op when GMC_TARGET_W is unset)

repo, result, kitti, out = (Path(a) for a in sys.argv[1:5])
split = sys.argv[5]
sys.path.insert(0, str(repo / "Phân chia/Integration_Triet_Khang/machine"))
import track_tools as T  # noqa: E402

seqs = [f"{i:04d}" for i in (range(11) if split == "dev" else range(11, 21))]
variant = "W" + os.environ["GMC_TARGET_W"] if os.environ.get("GMC_TARGET_W") else "protocol"
d = out / f"{split}_{variant}"
m = T.kitti_eval(result, kitti, d, seqs, "0", conf=0.25, imgsz=960, tracker="botsort", half=True)
r = m.get("overall", m) if isinstance(m, dict) else m
(out / f"gmc_scale_{split}_{variant}.json").write_text(json.dumps({"variant": variant, "split": split, "metrics": r}, indent=1, default=str))
print(variant, split, json.dumps(r, default=str)[:400], flush=True)
