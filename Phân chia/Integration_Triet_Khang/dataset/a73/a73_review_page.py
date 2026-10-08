"""A73 pool prelabel review: stratified HTML cards + merge summary.

Usage:
  python a73_review_page.py --a-root A --objects objects_v2.jsonl --split pool --n 100 --seed 17 --queue eval_split.csv --out review.html
  python a73_review_page.py merge --objects objects_v2.jsonl --review a73_pool_review.json --out summary.json
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html as html_mod
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

BDD_10 = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
]

BOX_COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def load_objects(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_queue_lighting(path: Path | None) -> dict[str, str]:
    """Map frame_file -> lighting from eval_split-style CSV (optional)."""
    if path is None:
        return {}
    out: dict[str, str] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            ff = (row.get("frame_file") or "").strip()
            if ff:
                out[ff] = str(row.get("lighting") or "")
    return out


def sample_pool_frames(rows: list[dict], n: int, seed: int, split: str = "pool") -> list[dict]:
    """Deterministic stratified sample of A73 rows with split==pool by (session, lighting)."""
    cands = [
        r for r in rows
        if r.get("split") == split and r.get("source") == "A73"
    ]
    if n <= 0 or not cands:
        return []
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in cands:
        key = (str(r.get("session") or ""), str(r.get("lighting") or ""))
        by_key[key].append(r)
    rng = random.Random(seed)
    groups: list[list[dict]] = []
    for key in sorted(by_key):
        g = list(by_key[key])
        g.sort(key=lambda r: r["frame_file"])
        rng.shuffle(g)
        groups.append(g)
    out: list[dict] = []
    ptrs = [0] * len(groups)
    while len(out) < min(n, len(cands)):
        progressed = False
        for gi, g in enumerate(groups):
            if ptrs[gi] < len(g):
                out.append(g[ptrs[gi]])
                ptrs[gi] += 1
                progressed = True
                if len(out) >= n:
                    break
        if not progressed:
            break
    return out


def _encode_review_jpeg(img_path: Path) -> tuple[bytes, int, int]:
    """Load image, resize to width 1280 (JPEG quality 85); return bytes + original wh."""
    import cv2
    import numpy as np

    raw = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        raise SystemExit(f"unreadable image: {img_path}")
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    new_w = 1280
    new_h = max(1, int(round(orig_h * (new_w / float(orig_w)))))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise SystemExit(f"jpeg encode failed for {img_path}")
    return buf.tobytes(), orig_w, orig_h


def _svg_overlay(boxes: list[dict], orig_w: int, orig_h: int) -> str:
    """SVG overlay in original image coordinates (boxes not burned into JPEG)."""
    q = chr(34)
    parts = [
        "<svg class=" + q + "overlay" + q
        + " viewBox=" + q + "0 0 " + str(orig_w) + " " + str(orig_h) + q
        + " preserveAspectRatio=" + q + "none" + q + ">"
    ]
    for i, b in enumerate(boxes):
        xyxy = b.get("xyxy") or b.get("bbox_xyxy_px")
        if not xyxy or len(xyxy) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        color = BOX_COLORS[i % len(BOX_COLORS)]
        lab = str(b.get("label") or "")
        tag = "#" + str(i) + " " + lab
        tag_esc = html_mod.escape(tag, quote=True)
        th = 28
        ty = y1 - th - 2
        if ty < 0:
            ty = y1 + 2
        tw = max(90.0, 14.0 * len(tag) + 12.0)
        parts.append(
            "<rect class=" + q + "obox" + q + " data-box=" + q + str(i) + q
            + " x=" + q + str(x1) + q + " y=" + q + str(y1) + q
            + " width=" + q + str(bw) + q + " height=" + q + str(bh) + q
            + " fill=" + q + "none" + q + " stroke=" + q + color + q
            + " stroke-width=" + q + "3" + q + "/>"
        )
        parts.append("<g class=" + q + "olabel" + q + " data-box=" + q + str(i) + q + ">")
        parts.append(
            "<rect x=" + q + str(x1) + q + " y=" + q + str(ty) + q
            + " width=" + q + str(tw) + q + " height=" + q + str(th) + q
            + " fill=" + q + color + q + " rx=" + q + "3" + q + "/>"
        )
        parts.append(
            "<text x=" + q + str(x1 + 6) + q + " y=" + q + str(ty + 21) + q
            + " font-size=" + q + "22" + q + " font-family=" + q + "system-ui,sans-serif" + q
            + " fill=" + q + "#111" + q + ">" + tag_esc + "</text>"
        )
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _box_options(pred_label: str) -> str:
    q = chr(34)
    opts = ["<option value=" + q + "correct" + q + " selected>correct</option>"]
    for c in BDD_10:
        opts.append("<option value=" + q + "wrong_class:" + c + q + ">wrong_class:" + c + "</option>")
    opts.append("<option value=" + q + "false_positive" + q + ">false_positive</option>")
    _ = pred_label
    return "".join(opts)


def _instructions_panel() -> str:
    q = chr(34)
    # Vietnamese usability copy (under 10 lines).
    title = "Hướng dẫn đánh giá"
    lines = [
        "<div class=" + q + "instructions" + q + ">",
        "<b>" + title + "</b>",
        "<div>correct — box đúng lớp đã gắn.</div>",
        "<div>wrong_class:&lt;lớp&gt; — đúng vị trí nhưng sai lớp; chọn lớp đúng.</div>",
        "<div>false_positive — không có đối tượng thật tại box.</div>",
        "<div>missed objects — còn đối tượng chưa có box.</div>",
        "<div>note — ghi chú thêm (nếu cần).</div>",
        "<div>Biển quảng cáo / biển cửa hàng KHÔNG phải traffic sign.</div>",
        "</div>",
    ]
    return chr(10).join(lines)



# Page JS embeds localStorage autosave wrapped in try/catch.
_JS_B64 = "Y29uc3QgU0VFRCA9IF9fU0VFRF9fOwpjb25zdCBOID0gX19OX187CmNvbnN0IEZSQU1FX0hBU0ggPSBfX0ZSQU1FX0hBU0hfXzsKY29uc3QgU1RPUkFHRV9LRVkgPSAnYTczLXJldmlldy0nICsgU0VFRCArICctJyArIE4gKyAnLScgKyBGUkFNRV9IQVNIOwpmdW5jdGlvbiBjb2xsZWN0SXRlbXMoKSB7CiAgY29uc3QgaXRlbXMgPSB7fTsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgIGNvbnN0IGZmID0gY2FyZC5nZXRBdHRyaWJ1dGUoJ2RhdGEtZnJhbWUnKTsKICAgIGNvbnN0IGJveGVzID0gW107CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJ3NlbGVjdFtkYXRhLWJveF0nKS5mb3JFYWNoKGZ1bmN0aW9uIChzZWwpIHsKICAgICAgYm94ZXMucHVzaChzZWwudmFsdWUpOwogICAgfSk7CiAgICBpdGVtc1tmZl0gPSB7CiAgICAgIGJveGVzOiBib3hlcywKICAgICAgbWlzc2VkOiBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5taXNzZWQnKS5jaGVja2VkLAogICAgICBub3RlOiBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJykudmFsdWUgfHwgJycsCiAgICAgIGRvbmU6IGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKS5jaGVja2VkCiAgICB9OwogIH0pOwogIHJldHVybiBpdGVtczsKfQpmdW5jdGlvbiB1cGRhdGVEb25lQ291bnQoKSB7CiAgbGV0IGQgPSAwOwogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5jYXJkIC5kb25lJykuZm9yRWFjaChmdW5jdGlvbiAoY2IpIHsKICAgIGlmIChjYi5jaGVja2VkKSBkKys7CiAgfSk7CiAgY29uc3QgZWwgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnZG9uZS1jb3VudCcpOwogIGlmIChlbCkgZWwudGV4dENvbnRlbnQgPSAnZG9uZSAnICsgZCArICcgLyAnICsgTjsKfQpmdW5jdGlvbiBzYXZlU3RhdGUoKSB7CiAgdHJ5IHsKICAgIGxvY2FsU3RvcmFnZS5zZXRJdGVtKFNUT1JBR0VfS0VZLCBKU09OLnN0cmluZ2lmeSh7aXRlbXM6IGNvbGxlY3RJdGVtcygpfSkpOwogIH0gY2F0Y2ggKGUpIHt9CiAgdXBkYXRlRG9uZUNvdW50KCk7Cn0KZnVuY3Rpb24gcmVzdG9yZVN0YXRlKCkgewogIHRyeSB7CiAgICBjb25zdCByYXcgPSBsb2NhbFN0b3JhZ2UuZ2V0SXRlbShTVE9SQUdFX0tFWSk7CiAgICBpZiAoIXJhdykgcmV0dXJuOwogICAgY29uc3QgZGF0YSA9IEpTT04ucGFyc2UocmF3KTsKICAgIGNvbnN0IGl0ZW1zID0gKGRhdGEgJiYgZGF0YS5pdGVtcykgfHwge307CiAgICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgICAgY29uc3QgZmYgPSBjYXJkLmdldEF0dHJpYnV0ZSgnZGF0YS1mcmFtZScpOwogICAgICBjb25zdCBlbnRyeSA9IGl0ZW1zW2ZmXTsKICAgICAgaWYgKCFlbnRyeSkgcmV0dXJuOwogICAgICBjb25zdCBzZWxzID0gY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCdzZWxlY3RbZGF0YS1ib3hdJyk7CiAgICAgIGNvbnN0IGJveGVzID0gZW50cnkuYm94ZXMgfHwgW107CiAgICAgIHNlbHMuZm9yRWFjaChmdW5jdGlvbiAoc2VsLCBpKSB7CiAgICAgICAgaWYgKGJveGVzW2ldICE9IG51bGwpIHNlbC52YWx1ZSA9IGJveGVzW2ldOwogICAgICB9KTsKICAgICAgY2FyZC5xdWVyeVNlbGVjdG9yKCcubWlzc2VkJykuY2hlY2tlZCA9ICEhZW50cnkubWlzc2VkOwogICAgICBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJykudmFsdWUgPSBlbnRyeS5ub3RlIHx8ICcnOwogICAgICBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5kb25lJykuY2hlY2tlZCA9ICEhZW50cnkuZG9uZTsKICAgIH0pOwogIH0gY2F0Y2ggKGUpIHt9CiAgdXBkYXRlRG9uZUNvdW50KCk7Cn0KZnVuY3Rpb24gc2V0SGlnaGxpZ2h0KGNhcmQsIGlkeCkgewogIGNvbnN0IHZpZXdlciA9IGNhcmQucXVlcnlTZWxlY3RvcignLnZpZXdlcicpOwogIGlmICghdmlld2VyKSByZXR1cm47CiAgdmlld2VyLmNsYXNzTmFtZSA9ICd2aWV3ZXInOwogIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnLmJveC1yb3cnKS5mb3JFYWNoKGZ1bmN0aW9uIChyb3cpIHsKICAgIHJvdy5jbGFzc0xpc3QucmVtb3ZlKCdobCcpOwogIH0pOwogIGlmIChpZHggPT09IG51bGwgfHwgaWR4ID09PSB1bmRlZmluZWQgfHwgaWR4ID09PSAnJykgcmV0dXJuOwogIHZpZXdlci5jbGFzc0xpc3QuYWRkKCdobC0nICsgaWR4KTsKICBjb25zdCByb3cgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ib3gtcm93W2RhdGEtYm94PSInICsgaWR4ICsgJyJdJyk7CiAgaWYgKHJvdykgcm93LmNsYXNzTGlzdC5hZGQoJ2hsJyk7Cn0KZnVuY3Rpb24gY2xlYXJIaWdobGlnaHQoY2FyZCkgeyBzZXRIaWdobGlnaHQoY2FyZCwgbnVsbCk7IH0KZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnLmNhcmQnKS5mb3JFYWNoKGZ1bmN0aW9uIChjYXJkKSB7CiAgY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCcuYm94LXJvdycpLmZvckVhY2goZnVuY3Rpb24gKHJvdykgewogICAgY29uc3QgaWR4ID0gcm93LmdldEF0dHJpYnV0ZSgnZGF0YS1ib3gnKTsKICAgIHJvdy5hZGRFdmVudExpc3RlbmVyKCdtb3VzZWVudGVyJywgZnVuY3Rpb24gKCkgeyBzZXRIaWdobGlnaHQoY2FyZCwgaWR4KTsgfSk7CiAgICByb3cuYWRkRXZlbnRMaXN0ZW5lcignbW91c2VsZWF2ZScsIGZ1bmN0aW9uICgpIHsgY2xlYXJIaWdobGlnaHQoY2FyZCk7IH0pOwogICAgcm93LmFkZEV2ZW50TGlzdGVuZXIoJ2ZvY3VzaW4nLCBmdW5jdGlvbiAoKSB7IHNldEhpZ2hsaWdodChjYXJkLCBpZHgpOyB9KTsKICAgIHJvdy5hZGRFdmVudExpc3RlbmVyKCdmb2N1c291dCcsIGZ1bmN0aW9uICgpIHsgY2xlYXJIaWdobGlnaHQoY2FyZCk7IH0pOwogIH0pOwogIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnLm9ib3gsIC5vbGFiZWwnKS5mb3JFYWNoKGZ1bmN0aW9uIChlbCkgewogICAgY29uc3QgaWR4ID0gZWwuZ2V0QXR0cmlidXRlKCdkYXRhLWJveCcpOwogICAgZWwuYWRkRXZlbnRMaXN0ZW5lcignbW91c2VlbnRlcicsIGZ1bmN0aW9uICgpIHsgc2V0SGlnaGxpZ2h0KGNhcmQsIGlkeCk7IH0pOwogICAgZWwuYWRkRXZlbnRMaXN0ZW5lcignbW91c2VsZWF2ZScsIGZ1bmN0aW9uICgpIHsgY2xlYXJIaWdobGlnaHQoY2FyZCk7IH0pOwogIH0pOwogIGNhcmQuYWRkRXZlbnRMaXN0ZW5lcignY2hhbmdlJywgc2F2ZVN0YXRlKTsKICBjYXJkLmFkZEV2ZW50TGlzdGVuZXIoJ2lucHV0Jywgc2F2ZVN0YXRlKTsKfSk7CmNvbnN0IGZzID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2ZzJyk7CmNvbnN0IGZzQm9keSA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdmcy1ib2R5Jyk7CmZ1bmN0aW9uIG9wZW5Gcyh2aWV3ZXIpIHsKICBmc0JvZHkuaW5uZXJIVE1MID0gJyc7CiAgY29uc3QgY2xvbmUgPSB2aWV3ZXIuY2xvbmVOb2RlKHRydWUpOwogIGNsb25lLmNsYXNzTGlzdC5hZGQoJ2ZzLXZpZXdlcicpOwogIGZzQm9keS5hcHBlbmRDaGlsZChjbG9uZSk7CiAgZnMuY2xhc3NMaXN0LmFkZCgnb3BlbicpOwp9CmZ1bmN0aW9uIGNsb3NlRnMoKSB7CiAgZnMuY2xhc3NMaXN0LnJlbW92ZSgnb3BlbicpOwogIGZzQm9keS5pbm5lckhUTUwgPSAnJzsKfQpkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcudmlld2VyJykuZm9yRWFjaChmdW5jdGlvbiAodmlld2VyKSB7CiAgdmlld2VyLmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgZnVuY3Rpb24gKGV2KSB7CiAgICBpZiAoZXYudGFyZ2V0ICYmIGV2LnRhcmdldC5jbG9zZXN0ICYmIGV2LnRhcmdldC5jbG9zZXN0KCdzZWxlY3QnKSkgcmV0dXJuOwogICAgb3BlbkZzKHZpZXdlcik7CiAgfSk7Cn0pOwpmcy5hZGRFdmVudExpc3RlbmVyKCdjbGljaycsIGZ1bmN0aW9uICgpIHsgY2xvc2VGcygpOyB9KTsKZG9jdW1lbnQuYWRkRXZlbnRMaXN0ZW5lcigna2V5ZG93bicsIGZ1bmN0aW9uIChldikgewogIGlmIChldi5rZXkgPT09ICdFc2NhcGUnKSBjbG9zZUZzKCk7Cn0pOwpkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnZXhwb3J0Jykub25jbGljayA9IGZ1bmN0aW9uICgpIHsKICBjb25zdCBpdGVtcyA9IGNvbGxlY3RJdGVtcygpOwogIGNvbnN0IHBheWxvYWQgPSB7c2NoZW1hOiAnYTczLXBvb2wtcmV2aWV3LXYxJywgc2VlZDogU0VFRCwgaXRlbXM6IGl0ZW1zfTsKICBjb25zdCBibG9iID0gbmV3IEJsb2IoW0pTT04uc3RyaW5naWZ5KHBheWxvYWQsIG51bGwsIDEpXSwge3R5cGU6ICdhcHBsaWNhdGlvbi9qc29uJ30pOwogIGNvbnN0IGEgPSBkb2N1bWVudC5jcmVhdGVFbGVtZW50KCdhJyk7CiAgYS5ocmVmID0gVVJMLmNyZWF0ZU9iamVjdFVSTChibG9iKTsKICBhLmRvd25sb2FkID0gJ2E3M19wb29sX3Jldmlldy5qc29uJzsKICBhLmNsaWNrKCk7CiAgVVJMLnJldm9rZU9iamVjdFVSTChhLmhyZWYpOwp9Owpkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgncmVzZXQnKS5vbmNsaWNrID0gZnVuY3Rpb24gKCkgewogIGlmICghY29uZmlybSgnUmVzZXQgYWxsIGNob2ljZXM/JykpIHJldHVybjsKICB0cnkgeyBsb2NhbFN0b3JhZ2UucmVtb3ZlSXRlbShTVE9SQUdFX0tFWSk7IH0gY2F0Y2ggKGUpIHt9CiAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnLmNhcmQnKS5mb3JFYWNoKGZ1bmN0aW9uIChjYXJkKSB7CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJ3NlbGVjdFtkYXRhLWJveF0nKS5mb3JFYWNoKGZ1bmN0aW9uIChzZWwpIHsKICAgICAgc2VsLnZhbHVlID0gJ2NvcnJlY3QnOwogICAgfSk7CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5taXNzZWQnKS5jaGVja2VkID0gZmFsc2U7CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJykudmFsdWUgPSAnJzsKICAgIGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKS5jaGVja2VkID0gZmFsc2U7CiAgfSk7CiAgdXBkYXRlRG9uZUNvdW50KCk7Cn07CnJlc3RvcmVTdGF0ZSgpOwo="


def _page_script(seed: int, n_sample: int, frame_hash: str) -> str:
    raw = __import__("base64").b64decode(_JS_B64).decode("utf-8")
    return (
        raw.replace("__SEED__", str(seed))
        .replace("__N__", str(n_sample))
        .replace("__FRAME_HASH__", repr(frame_hash))
    )


def cmd_html(
    *,
    a_root: Path,
    objects_path: Path,
    split: str,
    n: int,
    seed: int,
    out: Path,
    queue_path: Path | None = None,
) -> int:
    refuse_overwrite(out)
    a_root = Path(a_root)
    rows = load_objects(objects_path)
    sample = sample_pool_frames(rows, n, seed, split=split)
    lighting_map = load_queue_lighting(queue_path)
    q = chr(34)
    cards = []
    frame_files = [str(rec["frame_file"]) for rec in sample]
    frame_hash = hashlib.sha256(chr(10).join(frame_files).encode("utf-8")).hexdigest()[:16]
    for rec in sample:
        ff = rec["frame_file"]
        boxes = list(rec.get("boxes") or [])
        jpg, orig_w, orig_h = _encode_review_jpeg(a_root / ff)
        b64 = base64.b64encode(jpg).decode("ascii")
        svg = _svg_overlay(boxes, orig_w, orig_h)
        box_html = []
        for i, b in enumerate(boxes):
            lab = str(b.get("label") or "")
            conf = b.get("confidence", b.get("conf"))
            conf_s = f"{float(conf):.2f}" if conf is not None else "?"
            color = BOX_COLORS[i % len(BOX_COLORS)]
            box_html.append(
                "<label class=" + q + "box-row" + q + " data-box=" + q + str(i) + q
                + " tabindex=" + q + "0" + q + ">"
                + "<span class=" + q + "swatch" + q + " style=" + q + "background:" + color + q + "></span>"
                + "#" + str(i) + " " + html_mod.escape(lab)
                + " (" + conf_s + ") "
                + "<select data-box=" + q + str(i) + q + ">" + _box_options(lab) + "</select></label>"
            )
        sess = str(rec.get("session") or "")
        light = lighting_map.get(ff)
        if light is None:
            light = str(rec.get("lighting") or "")
        cards.append(
            "<div class=" + q + "card" + q + " data-frame=" + q + html_mod.escape(ff, quote=True) + q + ">"
            + "<div class=" + q + "card-media" + q + ">"
            + "<div class=" + q + "viewer" + q + " tabindex=" + q + "0" + q + ">"
            + "<img src=" + q + "data:image/jpeg;base64," + b64 + q + " alt=" + q
            + html_mod.escape(ff, quote=True) + q + "/>"
            + svg
            + "</div></div>"
            + "<div class=" + q + "card-side" + q + ">"
            + "<div class=" + q + "meta" + q + "><b>" + html_mod.escape(ff) + "</b><br/>session="
            + html_mod.escape(sess) + " lighting=" + html_mod.escape(light)
            + " boxes=" + str(len(boxes)) + "</div>"
            + "<div class=" + q + "boxes" + q + ">" + "".join(box_html) + "</div>"
            + "<label class=" + q + "field" + q + "><input type=" + q + "checkbox" + q
            + " class=" + q + "missed" + q + "/> Có đối tượng bị sót</label>"
            + "<label class=" + q + "field" + q + ">Ghi chú <input type=" + q + "text" + q
            + " class=" + q + "note" + q + "/></label>"
            + "<label class=" + q + "field" + q + "><input type=" + q + "checkbox" + q
            + " class=" + q + "done" + q + "/> done</label>"
            + "</div></div>"
        )
    joined = "".join(cards)
    n_sample = len(sample)
    bar = (
        "<div id=" + q + "bar" + q + "><strong>A73 pool review</strong> (seed="
        + str(seed) + ", n=" + str(n_sample) + ", split=" + split + ")"
        + "<span id=" + q + "done-count" + q + ">done 0 / " + str(n_sample) + "</span>"
        + "<button type=" + q + "button" + q + " id=" + q + "reset" + q + ">Reset all</button>"
        + "<button type=" + q + "button" + q + " id=" + q + "export" + q + ">Export JSON</button></div>"
    )
    script = _page_script(seed, n_sample, frame_hash)

    style = (
        "*,*::before,*::after{box-sizing:border-box}"
        "html,body{max-width:100%;overflow-x:hidden}"
        "body{font-family:system-ui,sans-serif;margin:1rem;background:#111;color:#eee}"
        "img,svg,input,select{max-width:100%}"
        ":root{--bar-h:48px}"
        ".instructions{background:#1a2a1a;border:1px solid #3a5a3a;padding:.6rem .8rem;"
        "margin:0 0 1rem;line-height:1.45;font-size:.92rem;max-width:100%}"
        ".grid{display:flex;flex-direction:column;gap:1.2rem;max-width:1280px;width:100%}"
        ".card{display:grid;grid-template-columns:68% 32%;gap:.75rem;align-items:start;"
        "width:100%;max-width:1280px;background:#1c1c1c;padding:.6rem;border-radius:6px}"
        ".card-media{position:sticky;top:calc(var(--bar-h) + 8px);min-width:0;align-self:start}"
        ".card-side{min-width:0;max-width:100%}"
        ".viewer{position:relative;width:100%;cursor:zoom-in;background:#000}"
        ".viewer img{width:100%;height:auto;display:block;max-width:100%}"
        ".viewer .overlay{position:absolute;left:0;top:0;width:100%;height:100%;"
        "pointer-events:none;max-width:100%}"
        ".viewer .obox,.viewer .olabel{pointer-events:auto;cursor:pointer}"
        ".viewer .obox{transition:stroke-width .1s,opacity .1s}"
        ".viewer[class*='hl-'] .obox{opacity:.25}"
        ".viewer[class*='hl-'] .olabel{opacity:.35}"
        + "".join(
            ".viewer.hl-" + str(i) + " .obox[data-box='" + str(i) + "']{opacity:1;stroke-width:6}"
            ".viewer.hl-" + str(i) + " .olabel[data-box='" + str(i) + "']{opacity:1}"
            for i in range(40)
        )
        + ".meta{font-size:.9rem;margin:.4rem 0;overflow-wrap:anywhere}"
        ".boxes{max-width:100%}"
        ".box-row{display:flex;flex-wrap:wrap;align-items:center;gap:.35rem;"
        "font-size:.9rem;margin:.25rem 0;padding:.15rem .3rem;border-radius:4px;max-width:100%}"
        ".box-row.hl,.box-row:focus-within{background:#333;outline:1px solid #888}"
        ".box-row select{font-size:13px;max-width:100%;min-width:0}"
        ".swatch{display:inline-block;width:12px;height:12px;border-radius:2px;"
        "flex:0 0 auto;border:1px solid rgba(255,255,255,.35)}"
        ".field{display:block;margin:.4rem 0;max-width:100%}"
        ".field .note{display:block;width:100%;margin-top:.25rem;max-width:100%}"
        "#bar{position:sticky;top:0;min-height:var(--bar-h);background:#222;"
        "padding:.6rem 1rem;margin:-1rem -1rem 1rem;"
        "display:flex;gap:1rem;align-items:center;z-index:20;flex-wrap:wrap;"
        "max-width:100%;box-sizing:border-box}"
        "button{padding:.4rem .8rem;cursor:pointer}"
        "@media (max-width:999px){"
        ".card{grid-template-columns:1fr}"
        ".card-media{position:sticky;top:calc(var(--bar-h) + 8px);z-index:10;max-height:45vh}"
        ".card-media .viewer{max-height:45vh}"
        ".card-media .viewer img{max-height:45vh;width:100%;height:auto;object-fit:contain}"
        "}"
        "#fs{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:50;"
        "align-items:center;justify-content:center;padding:1rem}"
        "#fs.open{display:flex}"
        "#fs-body{width:min(96vw,1600px);max-height:96vh}"
        "#fs-body .fs-viewer{width:100%;max-height:96vh}"
        "#fs-body .fs-viewer img{width:100%;height:auto;max-height:96vh;object-fit:contain}"
        "#fs-body .fs-viewer .overlay{position:absolute;left:0;top:0;width:100%;height:100%}"
    )
    html = (
        "<!DOCTYPE html>\n"
        + "<html lang=" + q + "vi" + q + "><head><meta charset=" + q + "utf-8" + q
        + "/><title>A73 pool review</title>\n"
        + "<style>" + style + "</style></head><body>\n"
        + bar + "\n"
        + _instructions_panel() + "\n"
        + "<div class=" + q + "grid" + q + ">" + joined + "</div>\n"
        + "<div id=" + q + "fs" + q + "><div id=" + q + "fs-body" + q + "></div></div>\n"
        + "<script>\n" + script + "</script>\n"
        + "</body></html>\n"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    print(json.dumps({"wrote": str(out), "n": len(sample), "seed": seed}))
    return 0


def merge_review(objects_path: Path, review_path: Path) -> dict:
    """Compute precision per class, wrong-class confusion, images with misses."""
    by_ff = {r["frame_file"]: r for r in load_objects(objects_path)}
    rev = json.loads(Path(review_path).read_text(encoding="utf-8"))
    items = rev.get("items") or {}
    correct_by: Counter[str] = Counter()
    total_by: Counter[str] = Counter()
    confusion: Counter[str] = Counter()
    images_with_misses: list[str] = []
    for ff, entry in sorted(items.items()):
        rec = by_ff.get(ff) or {}
        pred_boxes = list(rec.get("boxes") or [])
        judgments = list(entry.get("boxes") or [])
        if entry.get("missed"):
            images_with_misses.append(ff)
        for i, judgment in enumerate(judgments):
            pred = str((pred_boxes[i] if i < len(pred_boxes) else {}).get("label") or "")
            if not pred:
                continue
            total_by[pred] += 1
            if judgment == "correct":
                correct_by[pred] += 1
            elif isinstance(judgment, str) and judgment.startswith("wrong_class:"):
                true_c = judgment.split(":", 1)[1]
                confusion[f"{pred}->{true_c}"] += 1
    precision = {
        cls: (correct_by[cls] / total_by[cls] if total_by[cls] else None)
        for cls in sorted(total_by)
    }
    return {
        "schema": "a73-pool-review-summary-v1",
        "seed": rev.get("seed"),
        "n_images": len(items),
        "precision_per_class": precision,
        "wrong_class_confusion": dict(sorted(confusion.items())),
        "images_with_misses": images_with_misses,
    }


def cmd_merge(*, objects_path: Path, review_path: Path, out: Path) -> int:
    refuse_overwrite(out)
    result = merge_review(objects_path, review_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "merge":
        ap = argparse.ArgumentParser(description="Merge A73 pool human review into summary JSON")
        ap.add_argument("merge_cmd", nargs="?", default="merge")
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--review", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_merge(objects_path=a.objects, review_path=a.review, out=a.out)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-root", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--split", default="pool")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--queue", type=Path, default=None, help="eval_split.csv for lighting lookup")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return cmd_html(
        a_root=a.a_root,
        objects_path=a.objects,
        split=a.split,
        n=a.n,
        seed=a.seed,
        out=a.out,
        queue_path=a.queue,
    )


if __name__ == "__main__":
    raise SystemExit(main())
