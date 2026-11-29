"""Task 2 report — data layer. Every number used by the report is loaded here from a source file (path + sha256)."""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(r"E:\Đồ án\FA26AI71_Real-time Vision-Based Lane Detection, Object Detection, and Collision Warning System for Driver Assistance")
QA = Path(r"E:\FA26AI71_Quan\artifacts")
LANE = QA / "lane"
INX = LANE / "intrusion_next"
V7 = LANE / "task2_report/ed_task2_report_20261003"
W = Path(r"\\wsl.localhost\Ubuntu-E\home\admin_mugen\adas_object_work")
KP = Path(r"\\wsl.localhost\Ubuntu-E\home\admin_mugen\khang_proto_v1")
INT = REPO / "Phân chia/Integration_Triet_Khang"
KH = Path(r"E:\wt_khang_proto\Phân chia\Khang\adas-geodepth")
M3 = Path(r"E:\wt_metric3d\Phân chia\Khang\adas-geodepth")
DATA = HERE / "data"

SRC: dict[str, Path] = {
    # ---- lane
    "lane_matrix": REPO / "Phân chia/Quân/evidence/BASELINE_STATUS_MATRIX.csv",
    "lane_compare": LANE / "comparison/validation_review1/lane_model_comparison.json",
    "v7_manifest": V7 / "report_manifest_v7.json",
    "test_clrnet": QA / "experiments/clrnet_screen_seed17/finalization/test_evaluation_report.json",
    "test_ufld": QA / "experiments/ufld_screen_seed17/finalization/test_evaluation_report.json",
    "test_laneatt_dir": QA / "experiments/laneatt_screen_seed17/finalization/test/model_0015-9d03c563cbe3/official/normal.txt",
    "test_resa_dir": LANE / "resa/resa_r50_seed17/final_test_repaired/official/aggregate.txt",
    "test_canny_dir": LANE / "canny_hough/canny_hough_seed17/final_test/official_repaired/aggregate.txt",
    "test_lstr": LANE / "lstr/lstr_screen_seed17_fullcoverage/official_evaluation/83325/summary.json",
    "paper": DATA / "paper_values_v1.json",
    "cfg_clrnet": QA / "experiments/clrnet_screen_seed17/output/20260922_080140_lr_6e-04_b_16/config.py",
    "cfg_ufld": REPO / "external/lane/ufld/configs/culane.py",
    "cfg_laneatt": QA / "experiments/laneatt_screen_seed17/config/laneatt_culane_resnet18.yml",
    "cfg_resa": LANE / "resa/resa_r50_seed17/config/resa_culane.py",
    "dec_da": INX / "da_goal_decision_20261002/decision_v1.json",
    "dec_dh": INX / "dh_goal_decision_20261002/decision_v1.json",
    "dec_dk": INX / "dk_goal_decision_20261003/decision_v1.json",
    "dec_dn": INX / "dn_goal_decision_20261003/decision_v1.json",
    "dec_dq": INX / "dq_goal_decision_20261003/decision_v1.json",
    "dec_dt": INX / "dt_goal_decision_20261003/decision_v1.json",
    "dec_du": INX / "du_town13x_oneshot_20261003/decision_v1.json",
    "dec_cm": INX / "cm_goal_decision_20261002/decision_v1.json",
    "dec_cv": INX / "cv_goal_decision_20261002/decision_v1.json",
    "bdd_c13": INX / "dv_bdd_marking_20261003/val_f800_C13_metrics.json",
    "bdd_c14": INX / "dv_bdd_marking_20261003/val_f800_C14_metrics.json",
    "h1": INX / "dx_rv3_h1_reproduce_20261003/decision_h1_v1.json",
    "h2": INX / "dy_rv3_h2_latency_20261003/decision_h2_v1.json",
    "h3": INX / "dz_rv3_h3_bdd_20261003/decision_h3_v1.json",
    "h3_sel": INX / "dz_rv3_h3_bdd_20261003/h3_selection_v1.json",
    "h3_c16": INX / "dz_rv3_h3_bdd_20261003/test_C16_metrics.json",
    "h3b": INX / "gb_rv3_h3b_tau_20261015/decision_h3b_v1.json",
    "h3b_sel": INX / "gb_rv3_h3b_tau_20261015/h3b_selection_v1.json",
    "h3b_c16b": INX / "gb_rv3_h3b_tau_20261015/test_C16b_metrics.json",
    "kappa": HERE / "ch5_assets/kappa_v1.json",
    "v10n": HERE / "ch5_assets/baseline_v10n/result_yolov10n_seed17.json",
    "lat_final_pt": HERE / "ch5_assets/latency_final_rtx4060/latency_pytorch_balanced.json",
    "lat_final_pt_best": HERE / "ch5_assets/latency_final_rtx4060/latency_pytorch_bestperf.json",
    "lat_final_trt": HERE / "ch5_assets/latency_final_rtx4060/latency_tensorrt_fp16.json",
    "trt_parity": HERE / "ch5_assets/latency_final_rtx4060/trt_parity.json",
    "gpu_clocks": HERE / "ch5_assets/latency_final_rtx4060/gpu_clocks_summary.json",
    "model_sizes_all": HERE / "ch5_assets/model_sizes_v1.json",
    "int8_dec": HERE / "ch5_assets/int8_clrnet/decision_int8_v1.json",
    "int8_sel1": HERE / "ch5_assets/int8_clrnet/int8_selection_v1.json",
    "int8_sel3": HERE / "ch5_assets/int8_clrnet/int8_selection_v3.json",
    "int01_pc": HERE / "ch5_assets/int01_a73_30fps_pc.json",
    "int01_4060": HERE / "ch5_assets/int01_a73_30fps_4060.json",
    "int01_diag": HERE / "ch5_assets/int01_4060_gpu_diag.json",
    "h3v2_clu": HERE / "ch5_assets/h3v2_bootstrap_by_clip_v1.json",
    "rt01_960": HERE / "ch5_assets/latency_final_rtx4060/rt01_deploy_960.json",
    "int8_ilv": HERE / "ch5_assets/int8_clrnet/cpu_latency_interleaved_v1.json",
    "det_boot": HERE / "ch5_assets/p1_detector/bootstrap_v1.json",
    "ft4_t03": HERE / "ch5_assets/t3_ft1r4_dev/town03_metrics_FT1r4_v1.json",
    "ft4_t07": HERE / "ch5_assets/t3_ft1r4_dev/town07_metrics_FT1r4_v1.json",
    "ft4_t03_ci": HERE / "ch5_assets/t3_ft1r4_dev/town03_ci_v1.json",
    "ft4_t07_ci": HERE / "ch5_assets/t3_ft1r4_dev/town07_ci_v1.json",
    "ttc_v6": HERE / "ch5_assets/t3_ttc/ttc_fcw_v6.json",
    "ttc_sg": HERE / "ch5_assets/t3_ttc/ttc_fcw_safegap.json",
    "ttc_scale_dev": HERE / "ch5_assets/t3_ttc/scale_ttc_v6_dev.json",
    "ttc_scale_test": HERE / "ch5_assets/t3_ttc/scale_ttc_safegap_test.json",
    "ttc_kitti": HERE / "ch5_assets/t3_ttc/kitti_ttc_eval_v22_pkg10.json",
    "d1_ladder": HERE / "ch5_assets/t3_int01/d1_ladder_results.json",
    "trk_cost": HERE / "ch5_assets/t3_int01/tracker_cost_4060.json",
    "gmc_abl": HERE / "ch5_assets/t3_int01/gmc_ablation_dev.json",
    "pyspy": HERE / "ch5_assets/t3_int01/pyspy_summary_bytetrack.json",
    "rgbfix": HERE / "ch5_assets/t3_int01/rgbfix_int01_runs.json",
    "b5_a73": HERE / "ch5_assets/int8_clrnet/b5_a73_latency_v1.json",
    **{f"gmcs_dev_{v}": HERE / f"ch5_assets/t3_int01/gmc_scale_dev_{v}.json" for v in ("protocol", "W320", "W240")},
    **{f"gmcs_ho_{v}": HERE / f"ch5_assets/t3_int01/gmc_scale_heldout_{v}.json" for v in ("protocol", "W240")},
    "gmcs_cost": HERE / "ch5_assets/t3_int01/gmc_cost_4060.json",
    "gmcs_filt": HERE / "ch5_assets/t3_int01/gmc_scale_filtered_v1.json",
    "spd_runs": HERE / "ch5_assets/t3_int01/speedup_int01_runs.json",
    "spd_eq": HERE / "ch5_assets/t3_int01/speedup_eq_check_v1.json",
    "pc_on_phone": HERE / "ch5_assets/t3_phone_vs_pc/pc_deploy_on_phone_set_v1.json",
    "ttc_x_v6": HERE / "ch5_assets/t3_ttc/ttc_extra_v6.json",
    "ttc_x_sg": HERE / "ch5_assets/t3_ttc/ttc_extra_safegap.json",
    "fusion_abl": HERE / "ch5_assets/t3_fusion/fusion_ablation_v1.json",
    "proto_tl": HERE / "ch5_assets/protocol_timeline_v1.json",
    "fcw_rt": HERE / "ch5_assets/t3_ttc/ttc_fcw_fcw1.json",
    "procs_eq": HERE / "ch5_assets/t3_int01/procs_eq_check_v1.json",
    "procs_gate": HERE / "ch5_assets/t3_int01/pc_procs_abab_gate_v2.json",
    "warn_grid": HERE / "ch5_assets/t3_ttc/warn_rule_grid_dev_v1.json",
    "warn_test": HERE / "ch5_assets/t3_ttc/warn_rule_test_result_v1.json",
    "fcw_rtchk": HERE / "ch5_assets/t3_ttc/fcw_runtime_check_v1.json",
    "fa_ev": HERE / "ch5_assets/t3_ttc/fa_events_v1.json",
    "fcw_rt51": HERE / "ch5_assets/t3_ttc/fcw_runtime51_v1.json",
    "a73_fa_san": HERE / "ch5_assets/t3_fcw_a73/sanity_v1.json",
    "fa_ho": HERE / "ch5_assets/t3_ttc/fa_heldout_v1.json",
    "fcw_gate": HERE / "ch5_assets/t3_fcw_gate/gate_grid_dev_v1.json",
    "fusion_int": HERE / "ch5_assets/t3_fusion/fusion_intersection_v1.json",
    "fcw_klt": HERE / "ch5_assets/t3_fcw_klt/klt_dev_v1.json",
    "fa_2def": HERE / "ch5_assets/t3_fcw_gate/fa_two_defs_v1.json",
    "fcw_lead": HERE / "ch5_assets/t3_fcw_lead/lead_grid_dev_v1.json",
    "lap_abab": HERE / "ch5_assets/t3_int01/laptop_abab_gate_v1.json",
    "crash_sum": HERE / "ch5_assets/t3_crash/crash_summary_v2.json",
    "crash_cal": HERE / "ch5_assets/t3_crash/brake_calib_v1.json",
    "a73_fa_dev": HERE / "ch5_assets/t3_fcw_a73/dev_lead_coverage_v1.json",
    "a73_fa_on": HERE / "ch5_assets/t3_fcw_a73/onsets_fcwa73v2.json",
    "a73_fa_lab": HERE / "ch5_assets/t3_fcw_a73/labels_v2.json",
    "carla_unk": HERE / "ch5_assets/t3_ttc/carla_unknown_share_v1.json",
    "proto_tl_x": HERE / "ch5_assets/protocol_timeline_extra_v1.json",
    "ttc_v2d": HERE / "ch5_assets/t3_ttc/ttc_v2_v6_dev.json",
    "ttc_v2t": HERE / "ch5_assets/t3_ttc/ttc_v2_safegap_test.json",
    "fcw_v2": HERE / "ch5_assets/t3_ttc/ttc_v2_fcw1.json",
    "fcw_t": HERE / "ch5_assets/t3_ttc/fcw_warn_timing_v1.json",
    "fcw_cap": HERE / "ch5_assets/t3_ttc/capture_fcw_v1_report.json",
    "gmcs_int01": HERE / "ch5_assets/t3_int01/gmc_scale_int01_runs.json",
    "h3v2": INX /"fg_rv3_h3v2_a73_20261015/decision_h3v2_v1.json",
    "h3v2_protocol": INX / "fg_rv3_h3v2_a73_20261015/h3v2_protocol_v1.json",
    "h4": INX / "ec_rv3_h4_town06_20261003/decision_h4_v1.json",
    "imb": INX / "dz_rv3_h3_bdd_20261003/imbalance_ablation_v1/imbalance_ablation_v1.json",
    "f_crossing": V7 / "figures_v7/f16_unseen_crossing.png",
    "f_marking": V7 / "figures_v7/f17_marking_history.png",
    "f_fail03": V7 / "figures_v7/f14_town03_failures.png",
    "f_carla_demo": V7 / "figures_v7/f15_demo_frame.png",
    "f_canny": V7 / "figures_v7/f7_canny_gallery.png",
    # ---- object
    "r_yolov10s": W / "results_machine_1_light/result_yolov10s_seed17.json",
    "r_yolo11s": W / "results_machine_2_medium/result_yolo11s_seed17.json",
    "r_yolov8s": W / "results_machine_3_heavy/result_yolov8s_seed17.json",
    "r_yolo11s-seg": W / "results_machine_2_medium/result_yolo11s-seg_seed17.json",
    "r_yolov8s-seg": W / "results_machine_3_heavy/result_yolov8s-seg_seed17.json",
    "r_cls_car": W / "results_machine_1_light/result_yolo11s-cls-car_seed17.json",
    "r_cls_truck": W / "results_machine_1_light/result_yolo11s-cls-truck_seed17.json",
    "csv_yolov10s": W / "results_machine_1_light/runs/yolov10s_seed17/results.csv",
    "csv_yolo11s": W / "results_machine_2_medium/runs/yolo11s_seed17/results.csv",
    "csv_yolov8s": W / "results_machine_3_heavy/runs/yolov8s_seed17/results.csv",
    "cm_yolov8s": W / "results_machine_3_heavy/runs/yolov8s_seed17/confusion_matrix_normalized.png",
    "bdd_pred": W / "results_machine_3_heavy/runs/yolov8s_seed17/val_batch0_pred.jpg",
    "train_protocol": INT / "protocol/train_protocol_v1.json",
    "trk_protocol": INT / "protocol/tracking_protocol_v2.json",
    "trk_dev": W / "exp_20261008/trackers_dev_own_eval.json",
    "hota_bot_car": W / "exp_20261008/trackeval_heldout_botsort960/trackeval_results/botsort960/car_detailed.csv",
    "hota_bot_ped": W / "exp_20261008/trackeval_heldout_botsort960/trackeval_results/botsort960/pedestrian_detailed.csv",
    "hota_byte_car": W / "exp_20261008/trackeval_heldout_bytetrack640/trackeval_results/bytetrack640/car_detailed.csv",
    "hota_byte_ped": W / "exp_20261008/trackeval_heldout_bytetrack640/trackeval_results/bytetrack640/pedestrian_detailed.csv",
    "vn_proxy": W / "exp_20261008/vn_proxy_eval_v2.json",
    "latency": W / "latency_20261007/latency.json",
    "trt": W / "exp_20261008/trt_detect_v3/trt_report.json",
    "r_ft960rfs": W / "results_finetune/result_yolov8s_ft960rfs_seed17.json",
    "gate_m1": W / "handoff_machine_1_light_20261007_vt3.gate_report.json",
    "gate_m2": W / "handoff_machine_2_medium_20261007_030128.gate_report.json",
    "gate_m3": W / "handoff_machine_3_heavy_20261008_010415.gate_report.json",
    "bdd_stats": DATA / "bdd_det_stats_v1.json",
    "model_sizes": DATA / "model_sizes_v1.json",
    "gaps_doc": INT / "OBJECT_GAPS_PLAN.md",
    "khang_doc": INT / "KHANG_DEPTH_INTEGRATION.md",
    # ---- depth (Khang)
    "k_objects": KH / "results/objects/objects_summary.json",
    "k_val_r12": KH / "results/eval/eval_p_day_val/results.json",
    "k_val_r4": KH / "results/eval/eval_p_day_r4_val/results.json",
    "k_val_r4m24": KH / "results/eval/eval_p_day_r4_min24_val/results.json",
    "k_val_abl": KH / "results/eval/eval_p_day_ablation_val/results.json",
    "k_paper": KH / "results/eval/eval_p_paper_val/results.json",
    "k_test": KH / "results/eval/eval_p_day_final_test/results.json",
    "k_test48": KH / "results/eval/eval_p_day_final_rt48_test/results.json",
    # Depth baseline 2 (Metric3D v2 ViT-S), branch quan/metric3d-baseline
    "k_dense_val": M3 / "results/eval/eval_p_day_dense_val/results.json",
    "k_dense_test": M3 / "results/eval/eval_p_day_dense_test/results.json",
    "k_m3d_meta": M3 / "results/metric3d/dense_metric3d_meta.json",
    "k_parity": KH / "results/runtime_parity/parity.json",
    "k_carla": KH / "results/carla/distance_eval.json",
    "k_ttc_old": KH / "results/tracking/ttc_eval_ttc2_test_0018_0020.json",
    "k_gate": KH / "results/submission_meta/gate_report.json",
    "k_fig_bins": KH / "reports/figures/absrel_by_bin_eval_p_day_final_rt48_test.png",
    "k_fig_scatter": KH / "reports/figures/scatter_eval_p_day_final_rt48_test.png",
    "k_fig_height": KH / "reports/figures/height_spread_by_type.png",
    "k_fig_video": KH / "reports/figures/video_frame_0400.png",
    # ---- data / integration
    "a73_clips": DATA / "a73_clips_v1.json",
    "integrity": DATA / "integrity_v1.json",
    "a73_overlay": Path(r"E:\FA26AI71_Quan\artifacts\object\corridor_v1\runtime_20261004_084053_tag_v2\overlay.mp4"),
    "kitti_overlay": W / "g2_check/kitti_0000_014230/overlay.mp4",
    "a73_vehicle": Path(r"E:\A73_raw\drive_20261004\vehicle_setup.json"),
    "requirements": INT / "REQUIREMENTS.md",
    "timeline": REPO / "Phân chia/README.md",
}

_sha: dict[str, str] = {}


def sha256(p: Path) -> str:
    k = str(p)
    if k not in _sha:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _sha[k] = h.hexdigest()
    return _sha[k]


def J(k: str):
    return json.loads(SRC[k].read_text(encoding="utf-8"))


def official_txt(p: Path) -> dict:
    t = p.read_text(encoding="utf-8")
    g = lambda n: float(re.search(n + r":\s*(-?[\d.]+)", t).group(1))  # noqa: E731
    return {"tp": int(g("tp")), "fp": int(g("fp")), "fn": int(g("fn")), "precision": g("precision"), "recall": g("recall"), "f1": g("Fmeasure")}


SCEN = ["normal", "crowd", "hlight", "shadow", "noline", "arrow", "curve", "cross", "night"]
SCEN_FILE = {"normal": "normal", "crowd": "crowd", "hlight": "highlight", "shadow": "shadow", "noline": "no_line", "arrow": "arrow",
             "curve": "curve", "cross": "crossroad", "night": "night"}


def lane_test() -> dict:
    """CULane official test (34,680 images): aggregate + per-scenario F1 for the six baselines."""
    out = {}
    for name, k in (("CLRNet-R18", "test_clrnet"), ("UFLD-R18", "test_ufld"), ("LSTR", "test_lstr")):
        d = J(k)
        d = d.get("official_culane", d)
        agg = d["aggregate"]
        out[name] = {"f1": agg["f_measure"], "precision": agg["precision"], "recall": agg["recall"],
                     "scen": {s: (d["scenarios"][SCEN_FILE[s]]["false_positives"] if s == "cross" else d["scenarios"][SCEN_FILE[s]]["f_measure"])
                              for s in SCEN}}
    for name, k in (("LaneATT-R18", "test_laneatt_dir"), ("RESA-R50", "test_resa_dir"), ("Canny-ROI-Hough", "test_canny_dir")):
        d = SRC[k].parent
        sc = {s: official_txt(d / f"{SCEN_FILE[s]}.txt") for s in SCEN}
        tp, fp, fn = (sum(sc[s][x] for s in SCEN) for x in ("tp", "fp", "fn"))
        if (d / "aggregate.txt").exists():
            ag = official_txt(d / "aggregate.txt")
            p_, r_, f_ = ag["precision"], ag["recall"], ag["f1"]
        else:  # official UFLD wrapper formula: aggregate from per-scenario TP/FP/FN
            p_, r_ = tp / (tp + fp), tp / (tp + fn); f_ = 2 * p_ * r_ / (p_ + r_)
        out[name] = {"f1": f_, "precision": p_, "recall": r_, "scen": {s: (sc[s]["fp"] if s == "cross" else sc[s]["f1"]) for s in SCEN}}
    return out


def lane_val() -> list[dict]:
    with SRC["lane_matrix"].open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return sorted(rows, key=lambda r: -float(r["f1"]))


def lane_hparams() -> dict:
    def grab(k, pats):
        t = SRC[k].read_text(encoding="utf-8")
        o = {}
        for name, pat in pats.items():
            m = re.findall(pat, t, re.M)
            o[name] = m[-1] if m else None
        return o
    return {
        "CLRNet-R18": grab("cfg_clrnet", {"epochs": r"^epochs = (\d+)", "batch": r"^batch_size = (\d+)", "opt": r"optimizer = dict\(type='(\w+)'",
                                          "lr": r"optimizer = dict\(type='\w+', lr=([\d.e-]+)"}),
        "UFLD-R18": grab("cfg_ufld", {"epochs": r"^epoch = (\d+)", "batch": r"^batch_size = (\d+)", "opt": r"^optimizer = '(\w+)'",
                                      "lr": r"^learning_rate = ([\d.]+)"}),
        "LaneATT-R18": grab("cfg_laneatt", {"epochs": r"^epochs: (\d+)", "batch": r"^batch_size: (\d+)", "opt": r"name: (Adam\w*|SGD)",
                                            "lr": r"^\s+lr: ([\d.]+)"}),
        "RESA-R50": grab("cfg_resa", {"epochs": r"^epochs = (\d+)", "batch": r"^batch_size = (\d+)", "opt": r"type='(sgd|adam\w*)'", "lr": r"^\s*lr=([\d.]+)"}),
    }


def carla_rounds() -> list[tuple]:
    da, dh, dk, dn, dq, dt, du = (J(k) for k in ("dec_da", "dec_dh", "dec_dk", "dec_dn", "dec_dq", "dec_dt", "dec_du"))
    return [
        ("Town03", "vòng 2 · FT1r2", da["crossing_FT1r2"]["all"], da["marking_A_r2"]["all"]["type_accuracy"]),
        ("Town07", "vòng 3 · FT1r3a", dh["crossing_FT1r3a_town07"]["all"], dh["marking_town07"]["all"]["type_accuracy"]),
        ("Town15", "vòng 4 · FT1r4", dk["crossing_FT1r4_town15"]["all"], dk["marking_town15"]["all"]["type_accuracy"]),
        ("Town12", "vòng 5 · C7", dn["crossing_FT1r4"]["all"], dn["marking_C7"]["all"]["type_accuracy"]),
        ("Town11", "vòng 5 · C7", dq["crossing_FT1r4"]["all"], dq["marking_C7"]["all"]["type_accuracy"]),
        ("Town13", "vòng 6 · C13", dt["crossing_FT1r4"]["all"], dt["marking_C13"]["all"]["type_accuracy"]),
        ("Town13x", "vòng 7 · C13", du["crossing_FT1r4"]["all"], du["marking_C13"]["all"]["type_accuracy"]),
    ]


def hota(k: str) -> dict:
    with SRC[k].open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r.get("seq") == "COMBINED")
    return {"HOTA": float(row["HOTA___AUC"]), "DetA": float(row["DetA___AUC"]), "AssA": float(row["AssA___AUC"]),
            "MOTA": float(row["MOTA"]), "IDF1": float(row["IDF1"])}


def yolo_curve(k: str) -> dict:
    with SRC[k].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = lambda c: [float(r[c]) for r in rows]  # noqa: E731
    return {"epoch": [int(float(r["epoch"])) for r in rows], "map": col("metrics/mAP50-95(B)"), "box": col("train/box_loss"),
            "cls": col("train/cls_loss"), "vbox": col("val/box_loss"), "vcls": col("val/cls_loss")}


def khang_method(k: str, m: str) -> dict:
    return J(k)["methods"][m]["overall"]


def e2e_evals() -> dict:
    """Our end-to-end runs (2026-10-11) evaluated with Khang's evaluate_ttc.py."""
    out = {}
    for prof in ("v1_pkg07", "v22_pkg10"):
        c = sorted(glob.glob(str(KP / "clean_outputs" / f"*_ttc_eval_clean_{prof}_0018_0020")))
        if not c:
            continue
        d = Path(c[-1])
        f = next(iter(sorted(d.glob("*.json"))), None)
        if f is None:
            continue
        SRC[f"e2e_{prof}"] = f
        out[prof] = json.loads(f.read_text(encoding="utf-8"))
        reps = []
        for run in sorted(glob.glob(str(KP / "clean_outputs" / f"*_par_00??_clean_{prof}"))):
            rp = Path(run) / "runtime/parallel/report.json"
            if rp.exists():
                reps.append(json.loads(rp.read_text(encoding="utf-8")))
        out[prof]["_reports"] = reps
    return out


for _k, _f in (("log_ft960", "ft960.log"), ("log_rfs", "d1_rfs.log"), ("log_a73", "d3_a73.log"), ("log_a73b", "d3b.log")):
    SRC[_k] = W / _f


def variant_map(k: str) -> dict:
    """Final BDD val line (all 10000 images) of an Ultralytics fine-tune log: P, R, mAP50, mAP50-95."""
    t = SRC[k].read_text(encoding="utf-8", errors="ignore")
    m = re.findall(r"\s+all\s+10000\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", t)
    p, r, m50, m5095 = (float(x) for x in m[-1])
    return {"P": p, "R": r, "mAP50": m50, "mAP50_95": m5095, "val_lines": len(m)}


def regex_doc(k: str, pat: str):
    m = re.search(pat, SRC[k].read_text(encoding="utf-8"))
    assert m, (k, pat)
    return m
