"""Minimal Markdown -> docx export for the review package (headings, paragraphs, bullets, numbered items, pipe tables,
bold/code spans, images referenced by charts/*.png paths in the text are appended under the paragraph that cites them).
Usage: python lane_charts/md_to_docx.py Bao_cao_Lane_Task2_FA26AI71.md (images cited as lane_charts/<name>.png)"""
import re, sys
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

src = Path(sys.argv[1]).resolve(); base = src.parent
doc = Document(); doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(11)
inserted = set()


def add_runs(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


FIGCAP = {  # caption (what to read) + source, keyed by file name; numbered in order of first citation
    "t2_f_a73.png": "Dữ liệu offline tự thu: số clip, phút và dung lượng (A73 + dashcam, 04/10/2026). Nguồn: a73_clips_v1.json",
    "t2_b_flow.png": "Quy trình làm sạch và gán nhãn (các cổng kiểm tra). Nguồn: integrity_v1.json",
    "t2_c_culane.png": "CULane: chia split, số làn/ảnh và phân bố scenario trên test. Nguồn: report_manifest_v7.json, list/test_split",
    "lane_imbalance_before_after.png": "Loại vạch: phân bố lớp trên train trước/sau oversampling (trái) và ablation 3 seed trên calibration (phải). Nguồn: imbalance_ablation_v1.json",
    "t2_h_lane_paper.png": "F1 (%) CULane test của nhóm so với paper. Nguồn: paper_values_v1.json, test_evaluation_report.json",
    "t2_j_lane_scen.png": "F1 (%) theo 9 scenario CULane test của 6 baseline. Nguồn: official/*.txt",
    "t2_i_lane_acclat.png": "Độ chính xác – latency (RTX 5060 Ti) của 6 baseline. Nguồn: BASELINE_STATUS_MATRIX.csv",
    "t2_k_lane_method.png": "Kiến trúc phương pháp đề xuất: biên làn → loại vạch → cán vạch/đổi làn",
    "t2_l_carla.png": "Crossing F1 one-shot theo map CARLA (đường đỏ = ngưỡng 0.90). Nguồn: decision_v1.json từng map",
    "t2_m_marking_real.png": "Loại vạch trên BDD: tiến trình C13 → C16b, confusion matrix, theo điều kiện. Nguồn: test_C16_metrics.json, decision_h3b_v1.json",
    "gates_g1_g4.png": "Đổi làn A73: G1–G4 (lần chấm post-hoc test_v2), đường đỏ = ngưỡng. Nguồn: score_test_v2/metrics.json",
    "per_session_counts.png": "Số lần đổi làn theo phiên: nhãn silver và detector. Nguồn: score_test_v2/metrics.json",
    "g5_parity_before_after.png": "Parity điện thoại ↔ PC trước/sau sửa lỗi 76a4993. Nguồn: g5/parity*.json",
    "lane_loss_curves.png": "Training loss (trung vị mỗi 1/4 epoch, thang log) của 3 model, các seed. Nguồn: lane_loss_curves.json",
    "t2_n_marking_curves.png": "Metric calibration theo epoch của CNN loại vạch (3 seed). Nguồn: fit.json",
    "lane_failure_examples.png": "Ca lỗi cụ thể của CLRNet-R18 (seed 17) trên CULane test, mỗi scenario 1 ảnh: ảnh lỗi đầu tiên sau khi xáo ngẫu nhiên danh sách scenario (seed 17), không chọn tay. Xanh = nhãn GT, đỏ = dự đoán. Nguồn: lane_failure_examples.json",
    "lane_failure_groups.png":"Phân nhóm toàn bộ lỗi: CULane theo scenario, loại vạch theo kiểu nhầm, đổi làn theo nguyên nhân. Nguồn: lane_failure_groups.json",
    "t2_x_fail03.png": "Ví dụ lỗi cán vạch Town03 (minh hoạ cho nhóm lỗi đã đếm). Nguồn: f14_town03_failures.png",
    "t2_s_latency_size.png": "Latency và kích thước model (5060 Ti, A73). Nguồn: model_sizes_v1.json, runtime/*.json",
}
fig_no = [0]


def add_images(text):
    for m in re.findall(r"lane_charts/([A-Za-z0-9_]+\.png)", text):
        p = base / "lane_charts" / m
        if p.exists() and m not in inserted:
            inserted.add(m); fig_no[0] += 1
            doc.add_picture(str(p), width=Inches(6.0))
            cap = doc.add_paragraph(); r = cap.add_run(f"Hình {fig_no[0]}. {FIGCAP.get(m, m)}"); r.italic = True


lines = src.read_text(encoding="utf-8").splitlines(); i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows)); t.style = "Table Grid"
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                par = t.cell(r, c).paragraphs[0]; add_runs(par, cell)
                for run in par.runs:
                    run.font.size = Pt(9.5)
                    if r == 0:
                        run.bold = True
        continue
    if ln.startswith("#"):
        level = len(ln) - len(ln.lstrip("#")); doc.add_heading(ln.lstrip("#").strip(), level=min(level, 4))
    elif ln.strip() == "---" or not ln.strip() or ln.strip().startswith("<!--"):
        pass
    elif re.match(r"^\s*[-*] ", ln):
        par = doc.add_paragraph(style="List Bullet"); add_runs(par, re.sub(r"^\s*[-*] ", "", ln)); add_images(ln)
    elif re.match(r"^\d+\. ", ln):
        par = doc.add_paragraph(style="List Number"); add_runs(par, re.sub(r"^\d+\. ", "", ln)); add_images(ln)
    else:
        par = doc.add_paragraph(); add_runs(par, ln); add_images(ln)
    i += 1
out = src.with_suffix(".docx"); doc.save(out); print(out, "images:", sorted(inserted))

