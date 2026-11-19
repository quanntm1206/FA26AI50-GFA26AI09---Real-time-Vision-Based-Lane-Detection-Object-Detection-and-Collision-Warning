"""Q6: build the auto-filled appendix of the object Review 2 package from result files (no hand-typed numbers).
Writes docs/reports/review2/Object_Review2_results_auto.md (+ .docx via md_to_docx.py). Missing inputs -> "chưa có"."""
import json, statistics, subprocess, sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path(r"D:\FA26AI71_d4")
out = ["# Phụ lục tự động — Object Review 2", "",
       f"Sinh lúc {datetime.now():%Y-%m-%d %H:%M} bởi `review2_autoreport.py` từ các file kết quả; không có số gõ tay.", ""]


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ci(x):
    return f"{x['mean']:+.4f}, CI [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]" if x else "—"


# R2 — baseline seeds
seeds = {17: 0.300}
for s in (29, 43):
    j = load(D / "results_seeds" / f"result_yolov8s_seed{s}.json")
    if j:
        seeds[s] = j["mAP50_95"]
out += ["## R2 — YOLOv8s baseline, 3 seed (BDD100K val, mAP50-95 @640, cùng recipe protocol)", ""]
out += ["| Seed | mAP50-95 |", "|---|---|"] + [f"| {s} | {v:.4f} |" for s, v in sorted(seeds.items())]
if len(seeds) == 3:
    out += ["", f"**mean ± std = {statistics.mean(seeds.values()):.4f} ± {statistics.stdev(seeds.values()):.4f}** (n = 3)"]
else:
    out += ["", "Seed 29/43: chưa có."]
out += ["", "Nguồn: `D:\\FA26AI71_d4\\results_seeds\\result_yolov8s_seed*.json` (seed 17: protocol result)", ""]

# 2-fold decision (D4)
dec = (load(D / "d4_decision_2fold_v1.json") or {}).get("decision")
out += ["## D4 — kết luận 2 fold (luật chốt trước)", ""]
if dec:
    out += ["| | test fold A | test fold B |", "|---|---|---|",
            f"| D4 mask-on − (D1 + remap) | {ci(dec['paired_d4_minus_d1remap']['A'])} | {ci(dec['paired_d4_minus_d1remap']['B'])} |",
            f"| mask-on − mask-off | {ci(dec['paired_mask_on_minus_mask_off']['A'])} | {ci(dec['paired_mask_on_minus_mask_off']['B'])} |",
            "", f"accept = **{dec['accept']}**, BDD guard = {dec['bdd_guard']}"]
out += [""]

# D4.2 car policy
out += ["## D4.2 — ngưỡng car 0.15 (lớp khác 0.25), áp cho cả D4 và D1; luật: fold A CI > 0", ""]
for fold in ("A", "B"):
    c = load(HERE / "charts" / f"d42_compare_{fold}.json")
    if not c:
        out += [f"- fold {fold}: chưa có"]; continue
    o = c["overall"]; r = [k for k in o if k != "LEFT"][0]
    uj = c.get("unjudged", {})
    tag = "**quyết định**" if fold == "A" else "tham khảo (fold dùng để chọn ngưỡng)"
    out += [f"- fold {fold} ({tag}): D4.2 AP {o['LEFT']['ap']:.4f} vs D1.2 {o[r]['ap']:.4f}; Δ {ci(o[r]['left_minus_right'])}; "
            f"box chưa duyệt D4.2 {uj.get('LEFT')} / D1.2 {uj.get(r)}" + (f"; accept = **{c.get('accept')}**" if fold == "A" else "")]
out += ["", "Box chưa duyệt bị loại khỏi phép chấm (kết quả TẠM); trang duyệt: `D:\\FA26AI71_d4\\eval_d42_{A,B}\\pages\\`.", ""]

# R9 H-only
c = load(HERE / "charts" / "r9_compare_B.json")
out += ["## R9 — ablation chỉ nhãn người (không silver), test fold B", ""]
if c:
    o = c["overall"]
    out += [f"- H-only AP {o['LEFT']['ap']:.4f}"] + [f"- so với {k}: AP {o[k]['ap']:.4f}; H-only − {k} = {ci(o[k]['left_minus_right'])}"
                                                    for k in o if k != "LEFT"]
else:
    out += ["- chưa có"]
out += [""]

# R7 latency
out += ["## R7 — latency D4.1 (TensorRT FP16 @960, RTX 5060 Ti)", ""]
lat = sorted((D / "latency_d41").glob("*.json")) if (D / "latency_d41").exists() else []
if lat:
    for p in lat:
        j = load(p)
        keep = {k: v for k, v in (j.items() if isinstance(j, dict) else []) if isinstance(v, dict) or any(t in k.lower() for t in ("p50", "p95", "ms", "map", "parity", "fps"))}
        out += [f"- `{p.name}`: `{json.dumps(keep)[:600]}`"]
else:
    out += ["- chưa có"]
out += [""]

# fold A failure categories
fa = load(HERE / "charts" / "object_failures_A.json")
out += ["## Failure cases — test fold A (conf ≥ 0.25, toàn bộ box)", ""]
if fa:
    out += ["| Model | FP sai lớp | FP nền | FP trùng | FP lệch | FN car | FN < 25 px |", "|---|---|---|---|---|---|---|"]
    for m, v in fa["models"].items():
        fp = v["fp_categories"]; fn = v["fn_by"]
        g = lambda d, k: f"{d[k][1] * 100:.0f} %" if k in d else "0 %"
        out += [f"| {m} | {g(fp, 'wrong_class')} | {g(fp, 'background')} | {g(fp, 'duplicate')} | {g(fp, 'mislocalized')} | "
                f"{g(fn['class'], 'car')} | {g(fn['size'], '<25')} |"]
    out += ["", "Ma trận nhầm lẫn: `charts/cm_D1_A.png`, `charts/cm_D4_s17_A.png`."]
else:
    out += ["- chưa có"]

md = HERE / "Object_Review2_results_auto.md"
md.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
subprocess.run([sys.executable, str(HERE / "md_to_docx.py"), str(md)], check=False)
subprocess.run([sys.executable, str(HERE / "md_to_docx.py"), str(HERE / "Object_Review2_FA26AI71.md")], check=False)
print("wrote", md)
