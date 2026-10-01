"""Read frozen development predictions and locate the first failing lane stage.

This script does not run inference, change thresholds, or read Phase B final
frames. Pixel/ground matching to oracle is diagnostic, not selection logic.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from adas_baselines.lane.curve_geometry import CurveGeometryError, crossing_at_five_cm, footprint_clearance_to_boundary
from adas_baselines.lane.intrusion import CameraProfile
from scripts.diagnose_quan_carla_curve import _boundary, _percentile, load, save_new
from scripts.evaluate_quan_carla_metric import ground_from_pixels, project_world_to_pixel, sha256


def point_segment_distance(point: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    dx,dy=b[0]-a[0],b[1]-a[1]
    denominator=dx*dx+dy*dy
    if denominator <= 1e-12:
        return math.hypot(point[0]-a[0],point[1]-a[1])
    t=max(0.0,min(1.0,((point[0]-a[0])*dx+(point[1]-a[1])*dy)/denominator))
    return math.hypot(point[0]-a[0]-t*dx,point[1]-a[1]-t*dy)


def nearest_lane_distance(point: Sequence[float], lanes: Sequence[Sequence[Sequence[float]]]) -> float | None:
    distances=[point_segment_distance(point,a,b) for lane in lanes for a,b in zip(lane,lane[1:])]
    return min(distances) if distances else None


def y_at_x(points: Sequence[Sequence[float]], x: float) -> float | None:
    ordered=sorted((float(p[0]),float(p[1])) for p in points)
    for a,b in zip(ordered,ordered[1:]):
        if a[0] <= x <= b[0] and b[0]-a[0]>1e-6:
            return a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0])
    return None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid=[row for row in rows if row["p4_predicted_intrusion_m"] is not None]
    errors=[row["p4_predicted_intrusion_m"]-row["p0_ground_truth_intrusion_m"] for row in valid]
    tp=fp=fn=0
    for row in rows:
        truth=crossing_at_five_cm(row["p0_ground_truth_intrusion_m"])
        pred=(crossing_at_five_cm(row["p4_predicted_intrusion_m"])
              if row["p4_predicted_intrusion_m"] is not None else False)
        tp+=truth and pred
        fp+=not truth and pred
        fn+=truth and not pred
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None
    pixel=[row["p1_nearest_pixel_error_px"] for row in rows if row["p1_nearest_pixel_error_px"] is not None]
    ground=[row["p2_nearest_ground_lateral_error_m"] for row in rows if row["p2_nearest_ground_lateral_error_m"] is not None]
    return {
        "samples":len(rows),
        "p1_lane_availability_rate":sum(row["p1_decoded_lane_count"]>0 for row in rows)/len(rows),
        "p1_pixel_error_median_px":statistics.median(pixel) if pixel else None,
        "p1_pixel_error_p95_px":_percentile(pixel,0.95),
        "p2_ground_error_median_m":statistics.median(ground) if ground else None,
        "p2_ground_error_p95_m":_percentile(ground,0.95),
        "p3_pair_availability_rate":sum(row["p3_pair_available"] for row in rows)/len(rows),
        "p3_correct_pair_rate_all_frames":sum(row["p3_correct_pair"] for row in rows)/len(rows),
        "p4_unknown_rate":1-len(valid)/len(rows),
        "p4_intrusion_mae_m":statistics.mean(map(abs,errors)) if errors else None,
        "p4_intrusion_p95_abs_m":_percentile(list(map(abs,errors)),0.95),
        "p4_crossing_f1":f1,
        "p4_crossing_tp":tp,"p4_crossing_fp":fp,"p4_crossing_fn":fn,
    }


def decompose(run_root: Path, model: str, *, reference_x_m: float = 10.0,
              output_label: str = "decomposition_10m") -> dict[str, Any]:
    manifest=load(run_root/"manifest.json")
    scenario=load(run_root/"manifests/scenarios.json")
    if manifest.get("split_role")!="development" or scenario.get("split_role")!="development":
        raise RuntimeError("only development frames may be diagnosed")
    camera=load(run_root/"config/camera.json")
    profile=CameraProfile("carla-phase-c",camera["image_width"],camera["image_height"],camera["fx_px"],camera["fy_px"],camera["cx_px"],camera["cy_px"],tuple(camera["distortion"]),camera["mount_z_m"],-camera["mount_pitch_deg_carla"],camera["mount_yaw_deg"],camera["mount_roll_deg"],camera["mount_x_m"],"carla_frozen",0.0)
    corrected=run_root/"ground_truth/oracle_corrected_05m"
    pred_root=run_root/"predictions"/model
    gt_root=run_root/"ground_truth/records"
    files=sorted(pred_root.glob("*.json"))
    if len(files)!=scenario["sample_count_expected"]:
        raise RuntimeError("predicted coverage mismatch")
    rows=[]
    for path in files:
        pred=load(path);sample=pred["sample_id"]
        gt=load(gt_root/(sample+".json"));oracle=load(corrected/(sample+".json"))
        if pred["image_sha256"]!=gt["image_sha256"] or oracle["image_sha256"]!=gt["image_sha256"]:
            raise RuntimeError(f"frame hash mismatch: {sample}")
        lanes=pred["pixel_lanes"]
        true_pixels=[]
        for side in ("left","right"):
            for point in gt["dense_"+side+"_boundary_world_points_m"]:
                pixel=project_world_to_pixel(point,gt["camera_inverse_matrix"],profile.fx,profile.fy,profile.cx,profile.cy)
                if pixel and 0<=pixel[0]<profile.image_width and 0<=pixel[1]<profile.image_height:
                    true_pixels.append(pixel)
        pixel_errors=[distance for p in true_pixels if (distance:=nearest_lane_distance(p,lanes)) is not None]
        candidate_ground=[ground_from_pixels(lane,profile,in_image_only=True,max_x_m=30) for lane in lanes]
        ground_errors=[]
        for side in ("left","right"):
            target_y=y_at_x(_boundary(gt,side,dense=True),reference_x_m)
            values=[y for lane in candidate_ground if (y:=y_at_x(lane,reference_x_m)) is not None]
            if target_y is not None and values:
                ground_errors.append(min(abs(value-target_y) for value in values))
        left=pred["left_ground_points_m"];right=pred["right_ground_points_m"]
        pair=bool(left and right)
        pair_errors=[]
        for side,selected in (("left",left),("right",right)):
            target_y=y_at_x(_boundary(gt,side,dense=True),reference_x_m)
            selected_y=y_at_x(selected,reference_x_m)
            pair_errors.append(abs(selected_y-target_y) if target_y is not None and selected_y is not None else None)
        correct_pair=pair and all(error is not None and error<=0.5 for error in pair_errors)
        try:
            selected=[(p[0],p[1]) for p in (left if gt["side"]=="left" else right)]
            footprint=[tuple(p) for p in gt["ego_footprint_vehicle_m"]]
            clearance=footprint_clearance_to_boundary(selected,footprint,side=gt["side"])
            intrusion=-clearance
            reasons=[]
        except CurveGeometryError as error:
            intrusion=None;reasons=["INVALID_OR_INCOMPLETE_PREDICTED_GEOMETRY",str(error)]
        row={"sample_id":sample,"scenario":gt["scenario"],"side":gt["side"],"offset_cm":gt["target_offset_cm"],"image_sha256":gt["image_sha256"],"p0_ground_truth_intrusion_m":oracle["ground_truth_intrusion_m"],"p0_oracle_intrusion_m":oracle["curve_aware_intrusion_m"],"p1_decoded_lane_count":len(lanes),"p1_visible_gt_points":len(true_pixels),"p1_nearest_pixel_error_px":statistics.median(pixel_errors) if pixel_errors else None,"p2_ground_lane_count":sum(bool(x) for x in candidate_ground),"p2_nearest_ground_lateral_error_m":statistics.mean(ground_errors) if ground_errors else None,"p3_pair_available":pair,"p3_selected_pair_error_m":pair_errors,"p3_correct_pair":correct_pair,"p4_predicted_intrusion_m":intrusion,"p4_reason_codes":reasons}
        rows.append(row)
        save_new(run_root/"predictions"/(model+"_"+output_label)/(sample+".json"),row)
    groups=defaultdict(list)
    for row in rows:
        groups["overall"].append(row)
        groups["scenario:"+row["scenario"]].append(row)
        groups["side:"+row["side"]].append(row)
        groups["offset_magnitude_cm:"+str(abs(row["offset_cm"]))].append(row)
    result={"schema":"lane-carla-phase-c-decomposition-v1","split_role":"development","model":model,"sample_count":len(rows),"reference_x_m":reference_x_m,"stage_definitions":{"P0":"dense OpenDRIVE GT + corrected sparse oracle","P1":"frozen decoded image lanes and visible GT pixel distance","P2":f"all projected lane candidates, nearest GT lateral error at {reference_x_m} m","P3":f"selected ego-boundary pair vs GT at {reference_x_m} m, 0.5 m diagnostic tolerance","P4":"curve-aware footprint intrusion on selected projected lanes; no GT used for association"},"metrics":{key:summarize(group) for key,group in groups.items()},"limitations":["pixel/ground matching is diagnostic nearest-lane, not a deployment association policy","projected model points may lack rear-footprint coverage and correctly abstain","no threshold or model changes made"]}
    save_new(run_root/"metrics"/(model+"_"+output_label+".json"),result)
    return result


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--model",choices=("clrnet","laneatt"),required=True)
    parser.add_argument("--reference-x-m",type=float,default=10.0)
    parser.add_argument("--output-label",default="decomposition_10m")
    args=parser.parse_args()
    result=decompose(args.run_root,args.model,reference_x_m=args.reference_x_m,
                     output_label=args.output_label)
    print(json.dumps({"model":args.model,"samples":result["sample_count"],"overall":result["metrics"]["overall"]}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
