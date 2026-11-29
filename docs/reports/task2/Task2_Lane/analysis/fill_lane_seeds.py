"""Collect CULane val/test F1 of all seed runs, write lane_seed_results.json, patch the seed tables in the report
(between <!--SEEDS:BEGIN--> / <!--SEEDS:END--> and <!--CMP:BEGIN--> / <!--CMP:END-->) and rebuild the docx.
Missing runs are shown as "chưa có". Usage: python fill_lane_seeds.py"""
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "Bao_cao_Lane_Task2_FA26AI71.md"
EXP = Path("E:/FA26AI71_Quan/artifacts/experiments")
RUNS = {
    "UFLD-R18 (B1)": ["ufld_screen_seed17", "ufld_confirm_seed29", "ufld_confirm_seed43"],
    "LaneATT-R18 (B2)": ["laneatt_screen_seed17", "laneatt_confirm_seed29", "laneatt_confirm_seed43"],
    "CLRNet-R18 (V1)": ["clrnet_confirm_seed17", "clrnet_confirm_seed29", "clrnet_confirm_seed43"],
}
PAPER = {"UFLD-R18 (B1)": 68.40, "LaneATT-R18 (B2)": 75.13, "CLRNet-R18 (V1)": 79.58}
LAT = {"UFLD-R18 (B1)": ("8.0 ms", "44.5 M"), "LaneATT-R18 (B2)": ("6.5 ms", "—"), "CLRNet-R18 (V1)": ("8.5 ms", "11.8 M")}


def f_measure(d):
    """official_culane block: aggregate.f_measure (per-scenario report) or f_measure."""
    if not isinstance(d, dict):
        return None
    if isinstance(d.get("aggregate"), dict) and "f_measure" in d["aggregate"]:
        return d["aggregate"]["f_measure"]
    return d.get("f_measure")


def load(run):
    out = {"run": run, "val": None, "test": None, "git_revision": None}
    sel = EXP / run / "validation" / "checkpoint_selection.json"
    if sel.is_file():
        s = json.loads(sel.read_text(encoding="utf-8"))
        out["val"] = f_measure((s.get("validation") or {}).get("official_culane"))
    rep = EXP / run / "finalization" / "test_evaluation_report.json"
    if rep.is_file():
        r = json.loads(rep.read_text(encoding="utf-8"))
        out["test"] = f_measure(r.get("official_culane"))
        out["git_revision"] = r.get("git_revision")
    for k in ("val", "test"):
        if out[k] is not None:
            out[k] = round(out[k] * 100, 2)
    return out


def ms(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) >= 2:
        return f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f} (n={len(xs)})", st.mean(xs), st.stdev(xs)
    if len(xs) == 1:
        return f"{xs[0]:.2f} (n=1)", xs[0], None
    return "chưa có", None, None


res = {m: [load(r) for r in rs] for m, rs in RUNS.items()}
summary = {}
for m, rows in res.items():
    summary[m] = {"val": ms([r["val"] for r in rows])[1:], "test": ms([r["test"] for r in rows])[1:]}
(HERE / "lane_seed_results.json").write_text(json.dumps({"runs": res, "summary": summary}, indent=1, ensure_ascii=False),
                                            encoding="utf-8")


def cell(v):
    return f"{v:.2f}" if v is not None else "chưa có"


seed_tbl = ["| Model | Paper (test) | Val seed 17 / 29 / 43 | Val mean ± std | Test seed 17 / 29 / 43 | Test mean ± std | Chênh test so với paper |",
            "|---|---|---|---|---|---|---|"]
cmp_tbl = ["| Model | Val mean ± std (3 seed) | Test mean ± std (3 seed) | Latency p50 (5060 Ti) | Params |", "|---|---|---|---|---|"]
for m, rows in res.items():
    vs, ts = ms([r["val"] for r in rows]), ms([r["test"] for r in rows])
    gap = f"{ts[1] - PAPER[m]:+.2f}" if ts[1] is not None else "chưa có"
    seed_tbl.append(f"| {m} | {PAPER[m]:.2f} | {' / '.join(cell(r['val']) for r in rows)} | {vs[0]} | "
                    f"{' / '.join(cell(r['test']) for r in rows)} | **{ts[0]}** | {gap} |")
    cmp_tbl.append(f"| {m} | {vs[0]} | **{ts[0]}** | {LAT[m][0]} | {LAT[m][1]} |")
note = ("std = độ lệch chuẩn mẫu (n − 1). Val = 9.675 ảnh, dùng để chọn checkpoint; test = 34.680 ảnh, evaluator chính "
        "thức, chỉ dùng để báo cáo. CLRNet dùng 3 run confirm (seed 17/29/43) cho cả val và test, nên val và test cùng "
        "checkpoint; run screen seed 17 trước đó cho test 79.06 (tham khảo). Nguồn: validation/checkpoint_selection.json và "
        "finalization/test_evaluation_report.json của từng run (lane_charts/lane_seed_results.json).")

text = REPORT.read_text(encoding="utf-8")
for tag, body in (("SEEDS", "\n".join(seed_tbl) + "\n\n" + note), ("CMP", "\n".join(cmp_tbl))):
    pat = re.compile(rf"<!--{tag}:BEGIN-->.*?<!--{tag}:END-->", re.S)
    if not pat.search(text):
        sys.exit(f"marker {tag} not found in report")
    text = pat.sub(lambda _: f"<!--{tag}:BEGIN-->\n{body}\n<!--{tag}:END-->", text)
REPORT.write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=1, ensure_ascii=False))
subprocess.run([sys.executable, str(HERE / "md_to_docx.py"), str(REPORT)], check=True)
