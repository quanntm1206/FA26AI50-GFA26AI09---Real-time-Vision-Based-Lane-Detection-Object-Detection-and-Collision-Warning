import json, os, sys, onnx, numpy as np
from onnx import numpy_helper
out = {}
L = os.path.expanduser("~/khang_proto_v1/pkg/models/lane_onnx")
for n in ("clrnet-r18", "ufld-r18"):
    p = f"{L}/{n}.onnx"; m = onnx.load(p)
    out[n] = {"params": int(sum(np.prod(t.dims) for t in m.graph.initializer)), "bytes": os.path.getsize(p), "format": "onnx"}
W = os.path.expanduser("~/adas_object_work")
for n, f in [("yolov10s", "results_machine_1_light/result_yolov10s_seed17.json"), ("yolo11s", "results_machine_2_medium/result_yolo11s_seed17.json"),
             ("yolov8s", "results_machine_3_heavy/result_yolov8s_seed17.json"), ("yolo11s-seg", "results_machine_2_medium/result_yolo11s-seg_seed17.json"),
             ("yolov8s-seg", "results_machine_3_heavy/result_yolov8s-seg_seed17.json"), ("yolo11s-cls-car", "results_machine_1_light/result_yolo11s-cls-car_seed17.json"),
             ("yolo11s-cls-truck", "results_machine_1_light/result_yolo11s-cls-truck_seed17.json")]:
    r = json.load(open(f"{W}/{f}")); bp = r["best_pt"]["path"]
    out[n] = {"params": int(r.get("params_fused") or r.get("params")), "bytes": os.path.getsize(bp), "gflops": r.get("gflops_fused"), "format": "pt"}
from transformers import AutoModelForDepthEstimation
m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
out["depth-anything-v2-metric-outdoor-small"] = {"params": int(sum(p.numel() for p in m.parameters())), "bytes": int(sum(p.numel() for p in m.parameters()) * 4), "format": "hf fp32 (bytes = params*4)"}
G = "/mnt/e/wt_khang_proto/Phân chia/Khang/adas-geodepth/results/model/b_shape_ens_48_b_residual.json"
out["geodepth-b-shape-residual"] = {"bytes": os.path.getsize(G), "format": "json (3-seed MLP ensemble)"}
json.dump(out, open(sys.argv[1], "w"), indent=1); print(json.dumps(out, indent=0)[:1500])
