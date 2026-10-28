"""Check every key number of Bao_cao_Object_Task2_FA26AI71_v2_7lop.md against the result json files.
Each check: (text that must appear in the report, value recomputed from json, format). Prints ALL OK or the failures.
Also lists 'traffic light' / 'traffic sign' mentions outside the allowed sections."""
import json, re, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = (HERE.parent / "Bao_cao_Object_Task2_FA26AI71_v2_7lop.md").read_text(encoding="utf-8")
S = json.loads((HERE / "seven_class.json").read_text())
X = json.loads((HERE / "d4_7c_decision.json").read_text())
F = json.loads((HERE / "object_failures_A_7c.json").read_text(encoding="utf-8"))["models"]
B, A = S["bdd"], S["a73"]


def f3(v): return f"{v:.3f}"
def f4(v): return f"{v:.4f}"
def sg(v): return f"{'+' if v >= 0 else '−'}{abs(v):.3f}"
def ci(c): return f"[{c[0]:.3f}, {c[1]:.3f}]".replace("-", "−")
def pm(m, s, n=4): return f"{m:.{n}f} ± {s:.{n}f}"


checks = [
    (pm(B["Baseline 1 YOLOv10-N"]["mean"], B["Baseline 1 YOLOv10-N"]["std"]), "BDD7 YOLOv10-N"),
    (pm(B["Baseline 2 YOLOv8s (V1)"]["mean"], B["Baseline 2 YOLOv8s (V1)"]["std"]), "BDD7 YOLOv8s"),
    (pm(B["D1"]["mean"], B["D1"]["std"]), "BDD7 D1"),
    (pm(B["Control"]["mean"], B["Control"]["std"]), "BDD7 control"),
    (f"{B['Baseline 1 YOLOv10-N']['mean'] * 100:.2f} ± {B['Baseline 1 YOLOv10-N']['std'] * 100:.2f}", "BDD7 v10n x100"),
    (f"{B['Baseline 2 YOLOv8s (V1)']['mean'] * 100:.2f} ± {B['Baseline 2 YOLOv8s (V1)']['std'] * 100:.2f}", "BDD7 v8s x100"),
    (f"{B['YOLOv10s']['mean'] * 100:.2f}", "BDD7 v10s"), (f"{B['YOLO11s']['mean'] * 100:.2f}", "BDD7 y11s"),
    (f"BDD {f3(B['V2 (V1 @960)']['mean'])} (+0.020)", "V2"), (f"BDD {f3(B['V3 ft960']['mean'])}", "V3"),
    (f"{f4(B['D4 mask-on fold A']['mean'])} / {f4(B['D4 mask-on fold B']['mean'])}", "BDD7 D4 2 folds"),
]
g2 = {f: A[f]["GT2"] for f in "AB"}
for f in "AB":
    checks += [(f"{sg(g2[f]['rule_D4on_minus_D1remap_frame']['mean'])} {ci(g2[f]['rule_D4on_minus_D1remap_frame']['ci95'])}", f"rule frame {f}"),
               (ci(g2[f]["rule_D4on_minus_D1remap_session"]["ci95"]), f"rule session {f}"),
               (f"{sg(A[f]['GT3']['D4on_minus_D1_3seeds_session']['mean'])} {ci(A[f]['GT3']['D4on_minus_D1_3seeds_session']['ci95'])}", f"GT3 D4-D1 {f}"),
               (f"{sg(A[f]['GT3']['D4on_minus_Control_session']['mean'])} {ci(A[f]['GT3']['D4on_minus_Control_session']['ci95'])}", f"GT3 D4-ctl {f}"),
               (f"{sg(A[f]['GT1_D4on_minus_D1remap_session']['mean'])} {ci(A[f]['GT1_D4on_minus_D1remap_session']['ci95'])}", f"GT1 {f}"),
               (f"{sg(A[f]['baselines_GT3']['D1s17_minus_V1_session']['mean'])} {ci(A[f]['baselines_GT3']['D1s17_minus_V1_session']['ci95'])}", f"D1-V1 {f}"),
               (f3(A[f]["baselines_GT3"]["V1 YOLOv8s"]["mean"]), f"V1 A73 {f}"),
               (f3(A[f]["baselines_GT3"]["YOLOv10-N (provisional)"]["mean"]), f"v10n A73 {f}"),
               (pm(A[f]["GT3"]["D4 mask-on"]["mean"], A[f]["GT3"]["D4 mask-on"]["std"], 3), f"GT3 D4 {f}"),
               (pm(A[f]["GT3"]["Control"]["mean"], A[f]["GT3"]["Control"]["std"], 3), f"GT3 ctl {f}"),
               (pm(A[f]["GT3"]["D1 (3 seeds)"]["mean"], A[f]["GT3"]["D1 (3 seeds)"]["std"], 3), f"GT3 D1 {f}")]
    x = X["folds"][f]
    checks += [(pm(x["d4_7c"]["mean"], x["d4_7c"]["std"], 3), f"D4-7c {f}"), (pm(x["D1"]["mean"], x["D1"]["std"], 3), f"D1 GT3c {f}"),
               (f"{sg(x['primary_d47c_minus_D1']['mean'])} {ci(x['primary_d47c_minus_D1']['ci95'])}", f"7c primary {f}"),
               (f"{sg(x['d47c_minus_D4_10c']['mean'])} {ci(x['d47c_minus_D4_10c']['ci95'])}", f"7c vs D4 {f}"),
               (f"{sg(x['d47c_minus_Control']['mean'])} {ci(x['d47c_minus_Control']['ci95'])}", f"7c vs ctl {f}")]
gb = g2["B"]
checks += [(f"| D1 | {f3(gb['D1']['mean'])} |", "abl D1"), (f"| {f3(gb['D1+remap']['mean'])} | {sg(gb['D1+remap']['mean'] - gb['D1']['mean'])} |", "abl remap"),
           (f"| {f3(gb['D4 mask-off']['mean'])} | {sg(gb['maskoff_minus_D1remap_frame']['mean'])} so với D1 + remap | {ci(gb['maskoff_minus_D1remap_frame']['ci95'])}", "abl maskoff"),
           (f"| {f3(gb['D4 mask-on']['mean'])} | {sg(gb['maskon_minus_maskoff_frame']['mean'])} so với không mask | {ci(gb['maskon_minus_maskoff_frame']['ci95'])}", "abl mask"),
           (f"| {f3(A['B']['D4.1']['mean'])} | {sg(A['B']['D4.1_minus_D4_frame']['mean'])} | {ci(A['B']['D4.1_minus_D4_frame']['ci95'])}", "abl D4.1"),
           (f"| {f3(A['B']['R9 human-only']['mean'])} | {sg(A['B']['R9_minus_D4_frame']['mean'])} so với D4 | {ci(A['B']['R9_minus_D4_frame']['ci95'])}", "abl R9"),
           (f"fold A {sg(A['A']['D4.2_minus_D1.2_frame']['mean'])}", "D4.2"),
           (f"BDD 7 lớp ≥ 0.3747 | đạt cả 6 run ({min(X['bdd7'].values()):.3f}–{max(X['bdd7'].values()):.3f})", "guard"),
           (f"{st.mean(X['bdd7'].values()):.4f} (6 run)", "BDD7 D4-7c mean")]
d1, d4 = F["D1"], F["D4 s17"]
for k in ("wrong_class", "background", "duplicate", "mislocalized"):
    checks += [(f"{d1['fp_categories'][k][0]} ({d1['fp_categories'][k][1] * 100:.0f} %) | {d4['fp_categories'][k][0]} ({d4['fp_categories'][k][1] * 100:.0f} %)", f"FP {k}")]
checks += [(f"tổng | {sum(v[0] for v in d1['fp_categories'].values())} | {sum(v[0] for v in d4['fp_categories'].values())}", "FP total"),
           (f"tổng | {d1['fn_total']} | {d4['fn_total']}", "FN total"),
           (f"{d1['fn_by']['class']['car'][0]} ({d1['fn_by']['class']['car'][1] * 100:.0f} %) | {d4['fn_by']['class']['car'][0]} ({d4['fn_by']['class']['car'][1] * 100:.0f} %)", "FN car"),
           (f"{d1['fn_by']['size']['<25'][0]} ({d1['fn_by']['size']['<25'][1] * 100:.0f} %) | {d4['fn_by']['size']['<25'][0]} ({d4['fn_by']['size']['<25'][1] * 100:.0f} %)", "FN <25"),
           (f"| {d1['confusion']['rider->pedestrian']} | {d4['confusion']['rider->pedestrian']} | {F['D4-7c s17']['confusion']['rider->pedestrian']} |", "cm r->p"),
           (f"| {d1['confusion']['car->MISSED']} | {d4['confusion']['car->MISSED']} | {F['D4-7c s17']['confusion']['car->MISSED']} |", "cm car missed")]
bad = [(name, text) for text, name in checks if text not in MD]
print(f"{len(checks) - len(bad)}/{len(checks)} checks found in the report")
for name, text in bad:
    print("  MISSING", name, "->", repr(text))
body = MD.split("## Phụ lục C")[0]
allowed = MD.split("### Vì sao chỉ đánh giá 7 lớp")[1].split("## 1. Dữ liệu")[0]
ok_lines = ("| V8 = **D4-7c** |", "Đèn và biển báo không còn được đánh giá.")   # motivation of V8 + the one 3.5 note
hits = [l.strip() for l in body.splitlines() if re.search(r"traffic (light|sign)|đèn và biển|biển báo", l, re.I) and l not in allowed
        and not l.startswith(ok_lines)]
print("traffic light/sign mentions outside allowed sections:", len(hits))
for h in hits:
    print("  ", h[:140])
print("ALL OK" if not bad else "FAIL")
