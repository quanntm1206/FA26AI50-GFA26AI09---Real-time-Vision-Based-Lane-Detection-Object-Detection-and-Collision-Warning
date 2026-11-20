"""v13 tables from JSON only: the locked Argoverse 2 run (scripts/135 --mode locked), the v12 locked results (nuScenes, KITTI),
the OX-S export meta and the dev selection. No number is computed from data here.

  python scripts/138_v13_tables.py --locked outputs/<utc>_v13_locked/results.json --export outputs/<utc>_oxs_export [--out results/v13]
Writes <out>/tables.md, <out>/locked_results.json (copy), <out>/sources.json."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TTC = ["T0", "T1", "T2", "T3", "T4", "OX-M", "T-M"]
DEPTH = ["D0", "D1", "D2", "D3", "D4", "L1", "L2", "L2-int8"]
NAMES = {
    "T0": "T0 tỉ lệ box 2 frame",
    "T1": "T1 LS5",
    "T2": "T2 EKF-h",
    "T3": "T3 EKF-h + KLT (math)",
    "T4": "T4 Hybrid + depth",
    "OX-M": "OX-M (model v10)",
    "T-M": "T-M EKF-h + OX-S (model v13)",
    "D0": "D0 tam giác đồng dạng",
    "D1": "D1 prior mặt gần",
    "D2": "D2 + cue tiếp đất",
    "D3": "D3 horizon từ lane",
    "D4": "D4 box cắt mép",
    "L1": "L1 head dư v11",
    "L2": "L2 head bất biến camera",
    "L2-int8": "L2-int8 (model, phone)",
}


def get(d, *p):
    for k in p:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def ci(c, nd, sign=False):
    if c is None:
        return "–"
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(c['est'])} [{f.format(c['lo'])}; {f.format(c['hi'])}]"


def bold_min(cells, vals):
    ok = [v for v in vals if v is not None]
    if not ok:
        return cells
    m = min(ok)
    return [f"**{c}**" if v is not None and v == m else c for c, v in zip(cells, vals)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", default=str(REPO / "results" / "v13"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = json.loads(Path(a.locked).read_text(encoding="utf-8"))
    V12 = json.loads(
        (REPO / "results" / "v12" / "locked_results.json").read_text(encoding="utf-8")
    )
    EX = json.loads((Path(a.export) / "oxs_meta.json").read_text(encoding="utf-8"))
    P13 = json.loads(
        (REPO / "protocols" / "protocol_v13.json").read_text(encoding="utf-8")
    )
    SEL = json.loads(
        (REPO / P13["rungs"]["T-M"]["selection"]).read_text(encoding="utf-8")
    )
    L = [
        f"# v13 — Argoverse 2 (tập ngoài thứ 3) + model TTC OX-S",
        "",
        f"Run khoá {R['meta']['utc']} (head `{R['meta']['head'][:7]}`), protocol `protocols/protocol_v13.json`. Bootstrap cụm = log "
        f"({R['meta']['n_boot']} lần, seed {R['meta']['seed']}). Số đọc từ JSON; script này không tính gì từ dữ liệu.",
        "",
    ]
    # ---- TTC
    m_av, m_nu, m_kb = (
        R["av2_ttc"]["primary"]["methods"],
        V12["nusc_ttc"]["primary"]["methods"],
        V12["kitti_b1"]["methods"],
    )
    rows = [m for m in TTC if m in m_av]
    vals = {
        k: [get(src, m, "mid", "est") for m in rows]
        for k, src in (("av", m_av), ("nu", m_nu), ("kb", m_kb))
    }
    cells = {
        k: [ci(get(src, m, "mid"), 1) for m in rows]
        for k, src in (("av", m_av), ("nu", m_nu), ("kb", m_kb))
    }
    cells = {k: bold_min(cells[k], vals[k]) for k in cells}
    L += [
        "## Bảng 1. TTC theo object, MiD ×1e4 (thấp hơn tốt hơn), track D1 + ByteTrack, lớp chính",
        "",
        "| Phương pháp | Argoverse 2 (v13, mở 1 lần) | nuScenes val (v12) | KITTI B1-eval (v12, mô tả) | AV2 RTE trung vị % | AV2 coverage |",
        "|---|---|---|---|---|---|",
    ]
    for i, m in enumerate(rows):
        L.append(
            f"| {NAMES[m]} | {cells['av'][i]} | {cells['nu'][i]} | {cells['kb'][i]} | {get(m_av, m, 'rte_median_pct') or float('nan'):.1f} | "
            f"{get(m_av, m, 'coverage') or float('nan'):.3f} |"
        )
    L += [
        "",
        "T-M trên nuScenes = số dev khi chọn tham số (nuScenes val đã mở ở v12, dùng làm dev ở v13) → không phải test sạch. "
        "T-M không có số KITTI B1-eval (không chạy ở v13).",
        "",
    ]
    # ---- decisions
    L += [
        "## Bảng 2. So sánh cặp trên Argoverse 2 (Δ = mới − cũ, CI95)",
        "",
        "| So sánh | Δ AV2 | Nhãn AV2 | Nhãn v12 (KITTI→nuScenes) |",
        "|---|---|---|---|",
    ]
    lab12 = {d["name"]: get(d, "decision", "label") for d in V12["decisions"]}
    for d in R["decisions"]:
        nd = 1 if d["kind"] == "ttc" else 4
        L.append(
            f"| {d['name']} | {ci(d['av2'], nd, True)} | {d['label'] or 'mô tả'} | {lab12.get(d['name'], '–')} |"
        )
    L += ["", f"Luật nhận T-M (khoá trước): {P13['rule']['primary']}", ""]
    # ---- depth
    C = R["av2_depth"]["conditions"]
    cols = [
        ("yolo|z_near|primary", "AV2 box YOLO, mặt gần"),
        ("gt|z_near|primary", "AV2 box GT, mặt gần"),
        ("yolo|z_center|primary", "AV2 box YOLO, tâm box"),
    ]
    nu = V12["nusc_depth"]["conditions"]["yolo|z_near|primary"]
    L += [
        "## Bảng 3. Depth, AbsRel (lớp chính)",
        "",
        "| Bậc | "
        + " | ".join(n for _, n in cols)
        + " | nuScenes v12, box YOLO, mặt gần |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    colvals = []
    for k, _ in cols:
        colvals.append([get(C, k, "rungs", r, "ci", "abs_rel") for r in DEPTH])
    colvals.append([get(nu, "rungs", r, "ci", "abs_rel") for r in DEPTH])
    colcells = [
        bold_min([ci(c, 4) for c in cv], [c["est"] if c else None for c in cv])
        for cv in colvals
    ]
    for i, r in enumerate(DEPTH):
        L.append(f"| {NAMES[r]} | " + " | ".join(cc[i] for cc in colcells) + " |")
    d5 = get(R, "av2_d5", "primary")
    if d5:
        L += [
            "",
            f"D5 (Kalman theo track) trên box track khớp GT, n = {d5['n']}: D4 {d5['D4']['abs_rel']:.4f} → D5 {d5['D5']['abs_rel']:.4f}, "
            f"Δ {ci(d5['D5-D4']['abs_rel'], 4, True)}.",
        ]
    pop = R["av2_depth"]["population"]
    L += [
        "",
        f"Quần thể AV2: {pop['n']} object ({pop['n_primary']} lớp chính) trong {pop['n_scenes']} log; khớp box YOLO {pop['yolo_matched']}.",
        "",
    ]
    # ---- model card
    L += [
        "## Bảng 4. OX-S (model TTC v13)",
        "",
        "| Mục | Giá trị |",
        "|---|---|",
        f"| Backbone | {EX['backbone']} (stride 8), {EX['p']['n_bins']} bin log τ ∈ [{EX['p']['lt_min']}, {EX['p']['lt_max']}], crop {EX['p']['s_later']}/{round(EX['p']['s_later'] * EX['p']['expand'])} px |",
        f"| Kích thước ONNX | fp32 {EX['size_mb']['fp32']:.2f} MB, int8 {EX['size_mb']['int8']:.2f} MB |",
        f"| Latency CPU 1 luồng / cặp | fp32 {EX['latency_ms_1thread_per_pair']['fp32']['median']:.2f} ms, int8 {EX['latency_ms_1thread_per_pair']['int8']['median']:.2f} ms (median) |",
        f"| KITTI holdout MiD cặp | torch {EX['holdout_mid']['torch']:.1f}, int8 {EX['holdout_mid']['int8']:.1f}, tỉ lệ box {EX['holdout_mid']['box_ratio']:.1f} |",
        f"| Tham số cue (chọn trên dev) | sigma_scale {SEL['sigma_scale']}, sigma_floor {SEL['sigma_floor']}, seed run `{SEL['oxs_run']}` |",
        "",
    ]
    md = "\n".join(L)
    (out / "tables.md").write_text(md, encoding="utf-8")
    shutil.copyfile(a.locked, out / "locked_results.json")
    srcs = {
        str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in [
            a.locked,
            REPO / "results" / "v12" / "locked_results.json",
            Path(a.export) / "oxs_meta.json",
            REPO / "protocols" / "protocol_v13.json",
        ]
    }
    (out / "sources.json").write_text(json.dumps(srcs, indent=1), encoding="utf-8")
    print(f"wrote {out / 'tables.md'}")


if __name__ == "__main__":
    main()
