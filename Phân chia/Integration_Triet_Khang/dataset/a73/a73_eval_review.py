"""A73 eval pooled multi-model review: union / html / score.

Usage:
  python a73_eval_review.py union --preds preds.jsonl --iou 0.5 --out union.jsonl
  python a73_eval_review.py html --a-root A --union union.jsonl --objects object_frames.jsonl \
    --queue eval_split.csv --chunk 100 --seed 17 --out-dir D
  python a73_eval_review.py score --union union.jsonl --preds preds.jsonl --objects object_frames.jsonl \
    --queue eval_split.csv --review p01.json p02.json --out score.json
  python a73_eval_review.py proposals --union eval_union.jsonl --preds low_conf_preds.jsonl \
    --review R1.json R2.json --iou 0.5 --out proposals.jsonl
  python a73_eval_review.py html-proposals --a-root A --proposals proposals.jsonl \
    --objects object_frames.jsonl --queue eval_split.csv --label missed --out-dir D
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html as html_mod
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from a73_review_page import (
    BDD_10,
    BOX_COLORS,
    _encode_review_jpeg,
    _svg_overlay,
    load_objects,
    load_queue_lighting,
    refuse_overwrite,
)

ROAD_USERS = [
    "pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
]
SIGNAGE = ["traffic light", "traffic sign"]
VAN_OK = {"car", "bus"}

_JS_B64 = "Y29uc3QgUEFHRSA9IF9fUEFHRV9fOwpjb25zdCBOID0gX19OX187CmNvbnN0IEZSQU1FX0hBU0ggPSBfX0ZSQU1FX0hBU0hfXzsKY29uc3QgU1RPUkFHRV9LRVkgPSAnYTczLWV2YWwtcmV2aWV3LXBfX1BBR0VfUEFEX18tJyArIEZSQU1FX0hBU0g7CmNvbnN0IEVYUE9SVF9OQU1FID0gJ2E3M19ldmFsX3Jldmlld19wX19QQUdFX1BBRF9fLmpzb24nOwpmdW5jdGlvbiBjb2xsZWN0SXRlbXMoKSB7CiAgY29uc3QgaXRlbXMgPSB7fTsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgIGNvbnN0IGZmID0gY2FyZC5nZXRBdHRyaWJ1dGUoJ2RhdGEtZnJhbWUnKTsKICAgIGNvbnN0IGJveGVzID0gW107CiAgICBjb25zdCB2YW4gPSBbXTsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnc2VsZWN0W2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKHNlbCkgewogICAgICBib3hlcy5wdXNoKHNlbC52YWx1ZSk7CiAgICB9KTsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnaW5wdXQudmFuW2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKGNiKSB7CiAgICAgIHZhbi5wdXNoKCEhY2IuY2hlY2tlZCk7CiAgICB9KTsKICAgIGNvbnN0IG1pc3NlZEVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubWlzc2VkX24nKTsKICAgIGxldCBtaXNzZWRfbiA9IDA7CiAgICBpZiAobWlzc2VkRWwpIHsKICAgICAgbWlzc2VkX24gPSBwYXJzZUludChtaXNzZWRFbC52YWx1ZSwgMTApOwogICAgICBpZiAoaXNOYU4obWlzc2VkX24pIHx8IG1pc3NlZF9uIDwgMCkgbWlzc2VkX24gPSAwOwogICAgfQogICAgaXRlbXNbZmZdID0gewogICAgICBib3hlczogYm94ZXMsCiAgICAgIHZhbjogdmFuLAogICAgICBtaXNzZWRfbjogbWlzc2VkX24sCiAgICAgIG5vdGU6IChjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJykgJiYgY2FyZC5xdWVyeVNlbGVjdG9yKCcubm90ZScpLnZhbHVlKSB8fCAnJywKICAgICAgZG9uZTogISEoY2FyZC5xdWVyeVNlbGVjdG9yKCcuZG9uZScpICYmIGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKS5jaGVja2VkKQogICAgfTsKICB9KTsKICByZXR1cm4gaXRlbXM7Cn0KZnVuY3Rpb24gdXBkYXRlRG9uZUNvdW50KCkgewogIGxldCBkID0gMDsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCAuZG9uZScpLmZvckVhY2goZnVuY3Rpb24gKGNiKSB7CiAgICBpZiAoY2IuY2hlY2tlZCkgZCsrOwogIH0pOwogIGNvbnN0IGVsID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2RvbmUtY291bnQnKTsKICBpZiAoZWwpIGVsLnRleHRDb250ZW50ID0gJ2RvbmUgJyArIGQgKyAnIC8gJyArIE47Cn0KZnVuY3Rpb24gc2F2ZVN0YXRlKCkgewogIHRyeSB7CiAgICBsb2NhbFN0b3JhZ2Uuc2V0SXRlbShTVE9SQUdFX0tFWSwgSlNPTi5zdHJpbmdpZnkoe2l0ZW1zOiBjb2xsZWN0SXRlbXMoKX0pKTsKICB9IGNhdGNoIChlKSB7fQogIHVwZGF0ZURvbmVDb3VudCgpOwp9CmZ1bmN0aW9uIHJlc3RvcmVTdGF0ZSgpIHsKICB0cnkgewogICAgY29uc3QgcmF3ID0gbG9jYWxTdG9yYWdlLmdldEl0ZW0oU1RPUkFHRV9LRVkpOwogICAgaWYgKCFyYXcpIHJldHVybjsKICAgIGNvbnN0IGRhdGEgPSBKU09OLnBhcnNlKHJhdyk7CiAgICBjb25zdCBpdGVtcyA9IChkYXRhICYmIGRhdGEuaXRlbXMpIHx8IHt9OwogICAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnLmNhcmQnKS5mb3JFYWNoKGZ1bmN0aW9uIChjYXJkKSB7CiAgICAgIGNvbnN0IGZmID0gY2FyZC5nZXRBdHRyaWJ1dGUoJ2RhdGEtZnJhbWUnKTsKICAgICAgY29uc3QgZW50cnkgPSBpdGVtc1tmZl07CiAgICAgIGlmICghZW50cnkpIHJldHVybjsKICAgICAgY29uc3Qgc2VscyA9IGNhcmQucXVlcnlTZWxlY3RvckFsbCgnc2VsZWN0W2RhdGEtYm94XScpOwogICAgICBjb25zdCBib3hlcyA9IGVudHJ5LmJveGVzIHx8IFtdOwogICAgICBzZWxzLmZvckVhY2goZnVuY3Rpb24gKHNlbCwgaSkgewogICAgICAgIGlmIChib3hlc1tpXSAhPSBudWxsKSBzZWwudmFsdWUgPSBib3hlc1tpXTsKICAgICAgfSk7CiAgICAgIGNvbnN0IHZhbnMgPSBlbnRyeS52YW4gfHwgW107CiAgICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnaW5wdXQudmFuW2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKGNiLCBpKSB7CiAgICAgICAgY2IuY2hlY2tlZCA9ICEhdmFuc1tpXTsKICAgICAgfSk7CiAgICAgIGNvbnN0IG1pc3NlZEVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubWlzc2VkX24nKTsKICAgICAgaWYgKG1pc3NlZEVsKSBtaXNzZWRFbC52YWx1ZSA9IChlbnRyeS5taXNzZWRfbiAhPSBudWxsID8gZW50cnkubWlzc2VkX24gOiAwKTsKICAgICAgY29uc3Qgbm90ZUVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubm90ZScpOwogICAgICBpZiAobm90ZUVsKSBub3RlRWwudmFsdWUgPSBlbnRyeS5ub3RlIHx8ICcnOwogICAgICBjb25zdCBkb25lRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5kb25lJyk7CiAgICAgIGlmIChkb25lRWwpIGRvbmVFbC5jaGVja2VkID0gISFlbnRyeS5kb25lOwogICAgfSk7CiAgfSBjYXRjaCAoZSkge30KICB1cGRhdGVEb25lQ291bnQoKTsKfQpmdW5jdGlvbiBzZXRIaWdobGlnaHQoY2FyZCwgaWR4KSB7CiAgY29uc3Qgdmlld2VyID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcudmlld2VyJyk7CiAgaWYgKCF2aWV3ZXIpIHJldHVybjsKICB2aWV3ZXIuY2xhc3NOYW1lID0gJ3ZpZXdlcic7CiAgY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCcuYm94LXJvdycpLmZvckVhY2goZnVuY3Rpb24gKHJvdykgewogICAgcm93LmNsYXNzTGlzdC5yZW1vdmUoJ2hsJyk7CiAgfSk7CiAgaWYgKGlkeCA9PT0gbnVsbCB8fCBpZHggPT09IHVuZGVmaW5lZCB8fCBpZHggPT09ICcnKSByZXR1cm47CiAgdmlld2VyLmNsYXNzTGlzdC5hZGQoJ2hsLScgKyBpZHgpOwogIGNvbnN0IHJvdyA9IGNhcmQucXVlcnlTZWxlY3RvcignLmJveC1yb3dbZGF0YS1ib3g9IicgKyBpZHggKyAnIl0nKTsKICBpZiAocm93KSByb3cuY2xhc3NMaXN0LmFkZCgnaGwnKTsKfQpmdW5jdGlvbiBjbGVhckhpZ2hsaWdodChjYXJkKSB7IHNldEhpZ2hsaWdodChjYXJkLCBudWxsKTsgfQpkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJy5ib3gtcm93JykuZm9yRWFjaChmdW5jdGlvbiAocm93KSB7CiAgICBjb25zdCBpZHggPSByb3cuZ2V0QXR0cmlidXRlKCdkYXRhLWJveCcpOwogICAgcm93LmFkZEV2ZW50TGlzdGVuZXIoJ21vdXNlZW50ZXInLCBmdW5jdGlvbiAoKSB7IHNldEhpZ2hsaWdodChjYXJkLCBpZHgpOyB9KTsKICAgIHJvdy5hZGRFdmVudExpc3RlbmVyKCdtb3VzZWxlYXZlJywgZnVuY3Rpb24gKCkgeyBjbGVhckhpZ2hsaWdodChjYXJkKTsgfSk7CiAgICByb3cuYWRkRXZlbnRMaXN0ZW5lcignZm9jdXNpbicsIGZ1bmN0aW9uICgpIHsgc2V0SGlnaGxpZ2h0KGNhcmQsIGlkeCk7IH0pOwogICAgcm93LmFkZEV2ZW50TGlzdGVuZXIoJ2ZvY3Vzb3V0JywgZnVuY3Rpb24gKCkgeyBjbGVhckhpZ2hsaWdodChjYXJkKTsgfSk7CiAgfSk7CiAgY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCcub2JveCwgLm9sYWJlbCcpLmZvckVhY2goZnVuY3Rpb24gKGVsKSB7CiAgICBjb25zdCBpZHggPSBlbC5nZXRBdHRyaWJ1dGUoJ2RhdGEtYm94Jyk7CiAgICBlbC5hZGRFdmVudExpc3RlbmVyKCdtb3VzZWVudGVyJywgZnVuY3Rpb24gKCkgeyBzZXRIaWdobGlnaHQoY2FyZCwgaWR4KTsgfSk7CiAgICBlbC5hZGRFdmVudExpc3RlbmVyKCdtb3VzZWxlYXZlJywgZnVuY3Rpb24gKCkgeyBjbGVhckhpZ2hsaWdodChjYXJkKTsgfSk7CiAgfSk7CiAgY2FyZC5hZGRFdmVudExpc3RlbmVyKCdjaGFuZ2UnLCBzYXZlU3RhdGUpOwogIGNhcmQuYWRkRXZlbnRMaXN0ZW5lcignaW5wdXQnLCBzYXZlU3RhdGUpOwp9KTsKY29uc3QgZnMgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnZnMnKTsKY29uc3QgZnNCb2R5ID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2ZzLWJvZHknKTsKZnVuY3Rpb24gb3BlbkZzKHZpZXdlcikgewogIGZzQm9keS5pbm5lckhUTUwgPSAnJzsKICBjb25zdCBjbG9uZSA9IHZpZXdlci5jbG9uZU5vZGUodHJ1ZSk7CiAgY2xvbmUuY2xhc3NMaXN0LmFkZCgnZnMtdmlld2VyJyk7CiAgZnNCb2R5LmFwcGVuZENoaWxkKGNsb25lKTsKICBmcy5jbGFzc0xpc3QuYWRkKCdvcGVuJyk7Cn0KZnVuY3Rpb24gY2xvc2VGcygpIHsKICBmcy5jbGFzc0xpc3QucmVtb3ZlKCdvcGVuJyk7CiAgZnNCb2R5LmlubmVySFRNTCA9ICcnOwp9CmRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy52aWV3ZXInKS5mb3JFYWNoKGZ1bmN0aW9uICh2aWV3ZXIpIHsKICB2aWV3ZXIuYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCBmdW5jdGlvbiAoZXYpIHsKICAgIGlmIChldi50YXJnZXQgJiYgZXYudGFyZ2V0LmNsb3Nlc3QgJiYgZXYudGFyZ2V0LmNsb3Nlc3QoJ3NlbGVjdCcpKSByZXR1cm47CiAgICBvcGVuRnModmlld2VyKTsKICB9KTsKfSk7CmZzLmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgZnVuY3Rpb24gKCkgeyBjbG9zZUZzKCk7IH0pOwpkb2N1bWVudC5hZGRFdmVudExpc3RlbmVyKCdrZXlkb3duJywgZnVuY3Rpb24gKGV2KSB7CiAgaWYgKGV2LmtleSA9PT0gJ0VzY2FwZScpIGNsb3NlRnMoKTsKfSk7CmRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdleHBvcnQnKS5vbmNsaWNrID0gZnVuY3Rpb24gKCkgewogIGNvbnN0IGl0ZW1zID0gY29sbGVjdEl0ZW1zKCk7CiAgY29uc3QgcGF5bG9hZCA9IHtzY2hlbWE6ICdhNzMtZXZhbC1yZXZpZXctdjEnLCBwYWdlOiBQQUdFLCBpdGVtczogaXRlbXN9OwogIGNvbnN0IGJsb2IgPSBuZXcgQmxvYihbSlNPTi5zdHJpbmdpZnkocGF5bG9hZCwgbnVsbCwgMSldLCB7dHlwZTogJ2FwcGxpY2F0aW9uL2pzb24nfSk7CiAgY29uc3QgYSA9IGRvY3VtZW50LmNyZWF0ZUVsZW1lbnQoJ2EnKTsKICBhLmhyZWYgPSBVUkwuY3JlYXRlT2JqZWN0VVJMKGJsb2IpOwogIGEuZG93bmxvYWQgPSBFWFBPUlRfTkFNRTsKICBhLmNsaWNrKCk7CiAgVVJMLnJldm9rZU9iamVjdFVSTChhLmhyZWYpOwp9Owpkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgncmVzZXQnKS5vbmNsaWNrID0gZnVuY3Rpb24gKCkgewogIGlmICghY29uZmlybSgnUmVzZXQgYWxsIGNob2ljZXM/JykpIHJldHVybjsKICB0cnkgeyBsb2NhbFN0b3JhZ2UucmVtb3ZlSXRlbShTVE9SQUdFX0tFWSk7IH0gY2F0Y2ggKGUpIHt9CiAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnLmNhcmQnKS5mb3JFYWNoKGZ1bmN0aW9uIChjYXJkKSB7CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJ3NlbGVjdFtkYXRhLWJveF0nKS5mb3JFYWNoKGZ1bmN0aW9uIChzZWwpIHsKICAgICAgc2VsLnZhbHVlID0gJ2NvcnJlY3QnOwogICAgfSk7CiAgICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJ2lucHV0LnZhbltkYXRhLWJveF0nKS5mb3JFYWNoKGZ1bmN0aW9uIChjYikgewogICAgICBjYi5jaGVja2VkID0gZmFsc2U7CiAgICB9KTsKICAgIGNvbnN0IG1pc3NlZEVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubWlzc2VkX24nKTsKICAgIGlmIChtaXNzZWRFbCkgbWlzc2VkRWwudmFsdWUgPSAwOwogICAgY29uc3Qgbm90ZUVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubm90ZScpOwogICAgaWYgKG5vdGVFbCkgbm90ZUVsLnZhbHVlID0gJyc7CiAgICBjb25zdCBkb25lRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5kb25lJyk7CiAgICBpZiAoZG9uZUVsKSBkb25lRWwuY2hlY2tlZCA9IGZhbHNlOwogIH0pOwogIHVwZGF0ZURvbmVDb3VudCgpOwp9OwpyZXN0b3JlU3RhdGUoKTsK"


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def box_area(xyxy: list[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_height(xyxy: list[float]) -> float:
    return max(0.0, float(xyxy[3]) - float(xyxy[1]))


def height_bucket(h: float) -> str:
    if h < 25:
        return "<25"
    if h < 65:
        return "25-64"
    return ">=64"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    refuse_overwrite(path)
    partial = Path(str(path) + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


def cluster_frame(models: dict, iou_thr: float) -> list[dict]:
    """Greedy class-agnostic clustering; at most one box per model per cluster."""
    items: list[tuple[float, str, dict]] = []
    for model_name, boxes in (models or {}).items():
        for b in boxes or []:
            conf = float(b.get("confidence") or 0.0)
            items.append((conf, model_name, b))
    items.sort(key=lambda t: (-t[0], t[1]))
    clusters: list[dict] = []
    for conf, model_name, b in items:
        xyxy = [float(v) for v in b["xyxy"]]
        label = str(b.get("label") or "")
        joined = False
        for cl in clusters:
            if model_name in cl["members"]:
                continue
            if iou_xyxy(xyxy, cl["rep_xyxy"]) >= iou_thr:
                cl["members"][model_name] = {
                    "label": label,
                    "confidence": conf,
                    "xyxy": xyxy,
                }
                if conf > float(cl["max_conf"]):
                    cl["max_conf"] = conf
                    cl["rep_xyxy"] = list(xyxy)
                    cl["_max_box_label"] = label
                cl["_label_conf"][label] = cl["_label_conf"].get(label, 0.0) + conf
                joined = True
                break
        if not joined:
            clusters.append({
                "rep_xyxy": list(xyxy),
                "max_conf": conf,
                "members": {
                    model_name: {"label": label, "confidence": conf, "xyxy": list(xyxy)},
                },
                "_label_conf": {label: conf},
                "_max_box_label": label,
            })
    out: list[dict] = []
    for cl in clusters:
        label_conf = cl["_label_conf"]
        best_sum = max(label_conf.values()) if label_conf else 0.0
        tied = [lab for lab, s in label_conf.items() if s == best_sum]
        if len(tied) == 1:
            vote_label = tied[0]
        else:
            vote_label = cl["_max_box_label"]
        out.append({
            "rep_xyxy": cl["rep_xyxy"],
            "label": vote_label,
            "max_conf": float(cl["max_conf"]),
            "members": cl["members"],
        })
    return order_clusters(out)


def order_clusters(clusters: list[dict]) -> list[dict]:
    def sort_key(cl: dict) -> tuple:
        lab = str(cl.get("label") or "")
        area = box_area(cl["rep_xyxy"])
        if lab in ROAD_USERS:
            group = 0
        elif lab in SIGNAGE:
            group = 1
        else:
            group = 2
        return (group, -area)

    return sorted(clusters, key=sort_key)


def cmd_union(*, preds_path: Path, iou: float, out: Path) -> int:
    rows = load_jsonl(preds_path)
    out_rows = []
    for row in rows:
        clusters = cluster_frame(row.get("models") or {}, iou)
        out_rows.append({
            "frame_file": row["frame_file"],
            "image_wh": row.get("image_wh"),
            "clusters": clusters,
        })
    write_jsonl(out, out_rows)
    print(json.dumps({"wrote": str(out), "n": len(out_rows), "iou": iou}))
    return 0


def _eval_box_options(selected: str = "correct") -> str:
    q = chr(34)
    values = ["correct"] + ["wrong_class:" + c for c in BDD_10] + ["false_positive", "duplicate"]
    if selected not in values:
        selected = "correct"
    return "".join(
        "<option value=" + q + v + q + (" selected" if v == selected else "") + ">" + v + "</option>"
        for v in values
    )


_PROPOSALS_TOP = (
    "Trang này chỉ gồm box ĐỀ XUẤT cho vật bị sót; box xám nét đứt là vật đã "
    "có nhãn. Box đúng vật bị sót → correct/wrong_class; còn lại false_positive/duplicate. "
    "Sửa ô 'Số đối tượng bị sót' thành số vật VẪN chưa có box."
)


def _eval_instructions_panel(top_line: str | None = None) -> str:
    q = chr(34)
    lines = [
        "<div class=" + q + "instructions" + q + ">",
    ]
    if top_line:
        lines.append("<div>" + html_mod.escape(top_line) + "</div>")
    lines.extend([
        "<b>Hướng dẫn đánh giá (eval pooled)</b>",
        "<div>correct — box đúng lớp đã gắn.</div>",
        "<div>wrong_class:&lt;lớp&gt; — đúng vị trí nhưng sai lớp; chọn lớp đúng.</div>",
        "<div>false_positive — không có đối tượng thật tại box.</div>",
        "<div>duplicate — hai box cùng một đối tượng: đánh box kém hơn là duplicate.</div>",
        "<div>Bảng hiệu, biển quảng cáo KHÔNG phải traffic sign.</div>",
        "<div>Xe khách 9–16 chỗ (Transit, Solati...): chọn correct nếu nhãn là car hoặc bus, và tick 9–16 chỗ;"
        " nhãn khác thì wrong_class theo xe gần nhất (car) và vẫn tick.</div>",
        "<div>Người ngồi trên xe máy = rider.</div>",
        "<div>Đối tượng cao &lt; 25 px: không bắt buộc đếm vào bị sót.</div>",
        "<div>Chỉ đếm bị sót cho đối tượng thuộc 10 lớp BDD không có box nào.</div>",
        "</div>",
    ])
    return chr(10).join(lines)


def _page_script(page: int, n_sample: int, frame_hash: str, page_label: str | None = None) -> str:
    raw = base64.b64decode(_JS_B64).decode("utf-8")
    return (
        raw.replace("__PAGE_PAD__", page_label or "%02d" % page)
        .replace("__PAGE__", str(page))
        .replace("__N__", str(n_sample))
        .replace("__FRAME_HASH__", repr(frame_hash))
    )


def _page_style() -> str:
    hl = "".join(
        ".viewer.hl-" + str(i) + " .obox[data-box='" + str(i) + "']{opacity:1;stroke-width:6}"
        ".viewer.hl-" + str(i) + " .olabel[data-box='" + str(i) + "']{opacity:1}"
        for i in range(80)
    )
    return (
        "*,*::before,*::after{box-sizing:border-box}"
        "html,body{max-width:100%;overflow-x:hidden}"
        "body{font-family:system-ui,sans-serif;margin:1rem;background:#111;color:#eee}"
        "img,svg,input,select{max-width:100%}"
        ":root{--bar-h:48px}"
        ".instructions{background:#1a2a1a;border:1px solid #3a5a3a;padding:.6rem .8rem;"
        "margin:0 0 1rem;line-height:1.45;font-size:.92rem;max-width:100%}"
        ".pagelinks{display:flex;flex-wrap:wrap;gap:.5rem;margin:0 0 1rem}"
        ".pagelinks a{color:#8cf;text-decoration:none;padding:.2rem .5rem;border:1px solid #345}"
        ".pagelinks a.current{background:#234;border-color:#8cf}"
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
        + hl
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
        ".field .missed_n{width:4.5rem;margin-left:.35rem}"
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


def _render_page(
    *,
    page: int,
    n_pages: int,
    cards_html: str,
    n_sample: int,
    frame_hash: str,
    out_path: Path,
    page_label: str | None = None,
    sibling_labels: list[str] | None = None,
    instructions_top: str | None = None,
) -> None:
    refuse_overwrite(out_path)
    q = chr(34)
    label = page_label or "%02d" % page
    labels = sibling_labels or ["%02d" % pnum for pnum in range(1, n_pages + 1)]
    links = []
    for lab in labels:
        name = "a73_eval_review_p" + lab + ".html"
        cls = " current" if lab == label else ""
        links.append(
            "<a class=" + q + ("pagelink" + cls).strip() + q
            + " href=" + q + name + q + ">p" + lab + "</a>"
        )
    link_row = "<div class=" + q + "pagelinks" + q + ">" + "".join(links) + "</div>"
    bar = (
        "<div id=" + q + "bar" + q + "><strong>A73 eval review</strong> (page "
        + (label if page_label else "%02d/%02d" % (page, n_pages)) + ")"
        + "<span id=" + q + "done-count" + q + ">done 0 / " + str(n_sample) + "</span>"
        + "<button type=" + q + "button" + q + " id=" + q + "reset" + q + ">Reset all</button>"
        + "<button type=" + q + "button" + q + " id=" + q + "export" + q + ">Export JSON</button></div>"
    )
    script = _page_script(page, n_sample, frame_hash, page_label)
    html = (
        "<!DOCTYPE html>\n"
        + "<html lang=" + q + "vi" + q + "><head><meta charset=" + q + "utf-8" + q
        + "/><title>A73 eval review p" + label + "</title>\n"
        + "<style>" + _page_style() + "</style></head><body>\n"
        + bar + "\n"
        + link_row + "\n"
        + _eval_instructions_panel(instructions_top) + "\n"
        + "<div class=" + q + "grid" + q + ">" + cards_html + "</div>\n"
        + "<div id=" + q + "fs" + q + "><div id=" + q + "fs-body" + q + "></div></div>\n"
        + "<script>\n" + script + "</script>\n"
        + "</body></html>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")


def _context_rects_svg(boxes: list[dict]) -> str:
    """Thin grey dashed rects for already-labelled objects. No tag, no data-box, no select."""
    q = chr(34)
    parts: list[str] = []
    for b in boxes:
        xyxy = b.get("xyxy")
        if not xyxy or len(xyxy) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        parts.append(
            "<rect class=" + q + "context" + q
            + " x=" + q + str(x1) + q
            + " y=" + q + str(y1) + q
            + " width=" + q + str(bw) + q
            + " height=" + q + str(bh) + q
            + " fill=" + q + "none" + q
            + " stroke=" + q + "grey" + q
            + " stroke-width=" + q + "1" + q
            + " stroke-dasharray=" + q + "4 3" + q
            + "/>"
        )
    return "".join(parts)


def _card_html(
    rec: dict,
    obj_by: dict,
    lighting_map: dict,
    a_root: Path,
    prefill: dict | None = None,
    context_boxes: list | None = None,
) -> str:
    """One review card. ``prefill`` = an exported item (boxes/van/missed_n/note) to start from; done is not carried.

    ``context_boxes`` defaults to None (output unchanged). When given, each box is a thin grey dashed rectangle
    with no tag and no select, and the meta line shows the earlier missed count in bold.
    """
    q = chr(34)
    pre = prefill or {}
    pre_boxes = list(pre.get("boxes") or [])
    pre_van = list(pre.get("van") or [])
    ff = rec["frame_file"]
    clusters = list(rec.get("clusters") or [])
    boxes_for_svg = [{"label": c.get("label"), "xyxy": c.get("rep_xyxy")} for c in clusters]
    jpg, orig_w, orig_h = _encode_review_jpeg(Path(a_root) / ff)
    b64 = base64.b64encode(jpg).decode("ascii")
    svg = _svg_overlay(boxes_for_svg, orig_w, orig_h)
    if context_boxes:
        extra = _context_rects_svg(list(context_boxes))
        if extra:
            svg = svg.replace("</svg>", extra + "</svg>", 1)
    box_html = []
    for i, c in enumerate(clusters):
        lab = str(c.get("label") or "")
        conf = c.get("max_conf")
        conf_s = ("%.2f" % float(conf)) if conf is not None else "?"
        color = BOX_COLORS[i % len(BOX_COLORS)]
        verdict = str(pre_boxes[i]) if i < len(pre_boxes) else "correct"
        van_checked = " checked" if (i < len(pre_van) and pre_van[i]) else ""
        box_html.append(
            "<label class=" + q + "box-row" + q + " data-box=" + q + str(i) + q
            + " tabindex=" + q + "0" + q + ">"
            + "<span class=" + q + "swatch" + q + " style=" + q + "background:" + color + q + "></span>"
            + "#" + str(i) + " " + html_mod.escape(lab)
            + " (" + conf_s + ") "
            + "<select data-box=" + q + str(i) + q + ">" + _eval_box_options(verdict) + "</select>"
            + "<label><input type=" + q + "checkbox" + q + " class=" + q + "van" + q
            + " data-box=" + q + str(i) + q + van_checked + "/> 9–16 chỗ</label>"
            + "</label>"
        )
    obj = obj_by.get(ff) or {}
    source = str(obj.get("source") or "")
    light = lighting_map.get(ff, "")
    missed_n = int(pre.get("missed_n") or 0)
    note = html_mod.escape(str(pre.get("note") or ""), quote=True)
    return (
        "<div class=" + q + "card" + q + " data-frame=" + q + html_mod.escape(ff, quote=True) + q + ">"
        + "<div class=" + q + "card-media" + q + ">"
        + "<div class=" + q + "viewer" + q + " tabindex=" + q + "0" + q + ">"
        + "<img src=" + q + "data:image/jpeg;base64," + b64 + q + " alt=" + q
        + html_mod.escape(ff, quote=True) + q + "/>"
        + svg
        + "</div></div>"
        + "<div class=" + q + "card-side" + q + ">"
        + "<div class=" + q + "meta" + q + "><b>" + html_mod.escape(ff) + "</b><br/>source="
        + html_mod.escape(source) + " lighting=" + html_mod.escape(str(light))
        + " boxes=" + str(len(clusters))
        + ("" if context_boxes is None else
           "<br/><b>missed (counted earlier) = " + str(missed_n) + "</b>")
        + "</div>"
        + "<div class=" + q + "boxes" + q + ">" + "".join(box_html) + "</div>"
        + "<label class=" + q + "field" + q + ">Số đối tượng bị sót"
        + "<input type=" + q + "number" + q + " class=" + q + "missed_n" + q
        + " min=" + q + "0" + q + " value=" + q + str(missed_n) + q + "/></label>"
        + "<label class=" + q + "field" + q + ">Ghi chú <input type=" + q + "text" + q
        + " class=" + q + "note" + q + " value=" + q + note + q + "/></label>"
        + "<label class=" + q + "field" + q + "><input type=" + q + "checkbox" + q
        + " class=" + q + "done" + q + "/> done</label>"
        + "</div></div>"
    )


def cmd_split(
    *,
    a_root: Path,
    union_path: Path,
    objects_path: Path,
    queue_path: Path | None,
    review_path: Path | None,
    page: int,
    chunk: int,
    parts: int,
    out_dir: Path,
) -> int:
    """Split the NOT-done frames of one page into ``parts`` pages (balanced by box count, order kept), prefilled
    with the partial choices from ``review_path``. Pages are named p<NN>a, p<NN>b, ... with their own storage key and
    export file name; ``score`` prefers done items, so all exports can be passed in any order."""
    if parts < 1 or chunk <= 0:
        raise SystemExit("--parts must be >= 1 and --chunk > 0")
    union_rows = load_jsonl(union_path)
    page_rows = union_rows[(page - 1) * chunk:page * chunk]
    # no export yet (page never started) -> every frame of the page is still to do
    items = json.loads(Path(review_path).read_text(encoding="utf-8")).get("items") or {} if review_path else {}
    todo = [r for r in page_rows if not (items.get(r["frame_file"]) or {}).get("done")]
    if not todo:
        print(json.dumps({"wrote": [], "todo": 0}))
        return 0
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)}
    lighting_map = load_queue_lighting(queue_path)
    weights = [max(1, len(r.get("clusters") or [])) for r in todo]
    total = float(sum(weights))
    groups: list[list[dict]] = [[] for _ in range(parts)]
    acc = 0.0
    for r, w in zip(todo, weights):
        gi = min(parts - 1, int(acc * parts / total))
        groups[gi].append(r)
        acc += w
    labels = ["%02d%s" % (page, chr(ord("a") + k)) for k in range(parts)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrote = []
    for label, rows in zip(labels, groups):
        frame_files = [str(r["frame_file"]) for r in rows]
        frame_hash = hashlib.sha256(chr(10).join(frame_files).encode("utf-8")).hexdigest()[:16]
        cards = [_card_html(r, obj_by, lighting_map, a_root, items.get(r["frame_file"])) for r in rows]
        out_path = out_dir / ("a73_eval_review_p" + label + ".html")
        _render_page(page=page, n_pages=parts, cards_html="".join(cards), n_sample=len(rows),
                     frame_hash=frame_hash, out_path=out_path, page_label=label, sibling_labels=labels)
        wrote.append({"page": label, "frames": len(rows), "boxes": sum(len(r.get("clusters") or []) for r in rows),
                      "out": str(out_path)})
    print(json.dumps({"wrote": wrote, "todo": len(todo), "done_kept": len(page_rows) - len(todo)}, ensure_ascii=False))
    return 0


def cmd_html(
    *,
    a_root: Path,
    union_path: Path,
    objects_path: Path,
    queue_path: Path | None,
    chunk: int,
    seed: int,
    out_dir: Path,
) -> int:
    _ = seed  # pages follow union order; seed kept for CLI parity
    a_root = Path(a_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    union_rows = load_jsonl(union_path)
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)}
    lighting_map = load_queue_lighting(queue_path)
    if chunk <= 0:
        raise SystemExit("--chunk must be > 0")
    n_pages = max(1, (len(union_rows) + chunk - 1) // chunk) if union_rows else 1
    q = chr(34)
    wrote = []
    for pi in range(n_pages):
        chunk_rows = union_rows[pi * chunk:(pi + 1) * chunk]
        page = pi + 1
        frame_files = [str(r["frame_file"]) for r in chunk_rows]
        frame_hash = hashlib.sha256(chr(10).join(frame_files).encode("utf-8")).hexdigest()[:16]
        cards = [_card_html(rec, obj_by, lighting_map, a_root) for rec in chunk_rows]
        out_path = out_dir / ("a73_eval_review_p%02d.html" % page)
        _render_page(
            page=page,
            n_pages=n_pages,
            cards_html="".join(cards),
            n_sample=len(chunk_rows),
            frame_hash=frame_hash,
            out_path=out_path,
        )
        wrote.append(str(out_path))
    print(json.dumps({"wrote": wrote, "n_pages": n_pages, "n_frames": len(union_rows)}))
    return 0

def _truth_from_verdict(verdict: str, cluster_label: str) -> tuple[bool, str | None]:
    """Return (is_object, true_class_or_None)."""
    if verdict == "correct":
        return True, cluster_label
    if isinstance(verdict, str) and verdict.startswith("wrong_class:"):
        return True, verdict.split(":", 1)[1]
    if verdict in ("false_positive", "duplicate"):
        return False, None
    return False, None


def _member_is_tp(member_label: str, true_class: str | None, is_van: bool) -> bool:
    if true_class is None:
        return False
    if is_van:
        return member_label in VAN_OK
    return member_label == true_class


def _prec_dict(tp: int, n: int) -> float | None:
    return (tp / n) if n else None


def _match_v1_vehicle_type(obj_row: dict, member_xyxy: list[float]) -> str | None:
    best_iou = 0.0
    best_vt = None
    for b in obj_row.get("boxes") or []:
        xy = b.get("xyxy") or b.get("bbox_xyxy_px")
        if not xy:
            continue
        ov = iou_xyxy(member_xyxy, xy)
        if ov >= 0.5 and ov > best_iou:
            best_iou = ov
            best_vt = b.get("vehicle_type")
    return best_vt


def _object_groups(
    clusters: list[dict], judgments: list, vans: list, dedup_iou: float
) -> tuple[list[str | None], dict[int, list[int]]]:
    """Truth token per cluster (``van`` or true class, else None) and the dedup union-find groups of ``_dedup_objects``."""
    truth: list[str | None] = []
    for i, cl in enumerate(clusters):
        verdict = judgments[i] if i < len(judgments) else "correct"
        is_obj, true_class = _truth_from_verdict(verdict, str(cl.get("label") or ""))
        is_van = bool(vans[i]) if i < len(vans) else False
        truth.append(("van" if is_van else true_class) if is_obj and true_class is not None else None)
    parent = list(range(len(clusters)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    if dedup_iou > 0:
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if truth[i] is not None and truth[i] == truth[j] and \
                        iou_xyxy(clusters[i]["rep_xyxy"], clusters[j]["rep_xyxy"]) >= dedup_iou:
                    parent[find(j)] = find(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(truth):
        if t is not None:
            groups[find(i)].append(i)
    return truth, groups


def _dedup_objects(
    clusters: list[dict], judgments: list, vans: list, dedup_iou: float
) -> tuple[set[tuple[int, str]], int]:
    """Group clusters judged as the SAME real object: both objects, same true class (vans: car/bus-equivalent), rep-box
    IoU >= dedup_iou. Class-wise NMS lets one model emit two boxes of different classes on one object, which the pooling
    keeps as two clusters; reviewers may then mark both as objects. Like COCO matching, each model gets at most one TP
    per object: its highest-confidence TP member; its other TP members in the group are demoted to duplicates (FP).
    Returns (demoted {(cluster_index, model)}, number of distinct objects). dedup_iou <= 0 disables grouping."""
    truth, groups = _object_groups(clusters, judgments, vans, dedup_iou)
    demoted: set[tuple[int, str]] = set()
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        per_model: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for i in idxs:
            for m, memb in (clusters[i].get("members") or {}).items():
                tc = truth[i]
                ok = (str(memb.get("label") or "") in VAN_OK) if tc == "van" else str(memb.get("label") or "") == tc
                if ok:
                    per_model[m].append((float(memb.get("confidence") or 0.0), i))
        for m, lst in per_model.items():
            for _, i in sorted(lst, reverse=True)[1:]:
                demoted.add((i, m))
    return demoted, len(groups)


def _context_objects(clusters: list[dict], entry: dict, dedup_iou: float) -> list[dict]:
    """One ``{xyxy, label}`` per distinct reviewed object. Vans are labelled ``car``. Non-objects are omitted.

    Groups are the same ones ``_dedup_objects`` collapses; the representative box is the earliest cluster in the group.
    """
    judgments = list(entry.get("boxes") or [])
    vans = list(entry.get("van") or [])
    truth, groups = _object_groups(clusters, judgments, vans, dedup_iou)
    context: list[dict] = []
    for idxs in groups.values():
        i0 = idxs[0]
        token = truth[i0]
        label = "car" if token == "van" else token
        context.append({"xyxy": list(clusters[i0]["rep_xyxy"]), "label": label})
    return context


def _merge_reviews(review_paths: list[Path]) -> dict[str, dict]:
    """Same merge as ``cmd_score``: a done item is never overwritten by a not-done copy."""
    reviews: dict[str, dict] = {}
    for rp in review_paths:
        doc = json.loads(Path(rp).read_text(encoding="utf-8"))
        for ff, entry in (doc.get("items") or {}).items():
            if ff in reviews and reviews[ff].get("done") and not entry.get("done"):
                continue
            reviews[ff] = entry
    return reviews


def _overlaps_reviewed(xyxy: list[float], reviewed: list[dict], iou: float) -> bool:
    for cl in reviewed:
        rep = cl.get("rep_xyxy")
        if rep and iou_xyxy(xyxy, rep) >= iou:
            return True
    return False


def cmd_score(
    *,
    union_path: Path,
    preds_path: Path,
    objects_path: Path,
    queue_path: Path | None,
    review_paths: list[Path],
    out: Path,
    dedup_iou: float = 0.5,
) -> int:
    refuse_overwrite(out)
    union_rows = load_jsonl(union_path)
    _ = load_jsonl(preds_path)
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)}
    lighting_map = load_queue_lighting(queue_path)

    # a page export holds every frame of the page (defaults for untouched ones): a done item from a split
    # page must not be overwritten by the not-done copy in the original page export, whatever the order
    reviews = _merge_reviews(review_paths)

    model_names: set[str] = set()
    for row in union_rows:
        for cl in row.get("clusters") or []:
            model_names.update((cl.get("members") or {}).keys())
    model_names_l = sorted(model_names)

    stats = {
        m: {
            "tp": 0,
            "n_members": 0,
            "wrong_class": 0,
            "fp": 0,
            "per_class": defaultdict(lambda: {"tp": 0, "n": 0}),
            "per_source": defaultdict(lambda: {"tp": 0, "n": 0}),
            "per_lighting": defaultdict(lambda: {"tp": 0, "n": 0}),
            "per_height": {k: {"tp": 0, "n": 0} for k in ("<25", "25-64", ">=64")},
        }
        for m in model_names_l
    }

    object_clusters_correctable = 0
    missed_n_sum = 0
    verdict_counts: Counter[str] = Counter()
    frames_done = 0
    frames_undone = 0
    frames_in_review = 0
    van_clusters = 0
    van_model_labels: dict[str, Counter[str]] = {m: Counter() for m in model_names_l}
    v1_vehicle_type: Counter[str] = Counter()
    tp_for_recall = {m: 0 for m in model_names_l}
    dedup_extra_tp_demoted = 0

    for row in union_rows:
        ff = row["frame_file"]
        obj = obj_by.get(ff) or {}
        source = str(obj.get("source") or "")
        lighting = str(lighting_map.get(ff, obj.get("lighting") or ""))
        entry = reviews.get(ff)
        clusters = list(row.get("clusters") or [])
        if entry is None:
            continue
        frames_in_review += 1
        if entry.get("done"):
            frames_done += 1
        else:
            frames_undone += 1
        judgments = list(entry.get("boxes") or [])
        vans = list(entry.get("van") or [])
        missed_n = int(entry.get("missed_n") or 0)
        missed_n_sum += missed_n
        demoted, n_objects = _dedup_objects(clusters, judgments, vans, dedup_iou)
        object_clusters_correctable += n_objects
        dedup_extra_tp_demoted += len(demoted)

        for i, cl in enumerate(clusters):
            verdict = judgments[i] if i < len(judgments) else "correct"
            is_van = bool(vans[i]) if i < len(vans) else False
            if isinstance(verdict, str) and verdict.startswith("wrong_class:"):
                verdict_counts["wrong_class"] += 1
            else:
                verdict_counts[str(verdict)] += 1
            is_obj, true_class = _truth_from_verdict(verdict, str(cl.get("label") or ""))
            if is_van:
                van_clusters += 1

            members = cl.get("members") or {}
            for m, memb in members.items():
                mlab = str(memb.get("label") or "")
                xyxy = memb.get("xyxy") or cl.get("rep_xyxy")
                hb = height_bucket(box_height(xyxy))
                st = stats[m]
                st["n_members"] += 1
                st["per_class"][mlab]["n"] += 1
                st["per_source"][source]["n"] += 1
                st["per_lighting"][lighting]["n"] += 1
                st["per_height"][hb]["n"] += 1
                if is_van:
                    van_model_labels[m][mlab] += 1
                if not is_obj or (i, m) in demoted:
                    # demoted = this model already has a better TP box on the same object (duplicate detection)
                    st["fp"] += 1
                    continue
                if _member_is_tp(mlab, true_class, is_van):
                    st["tp"] += 1
                    tp_for_recall[m] += 1
                    st["per_class"][mlab]["tp"] += 1
                    st["per_source"][source]["tp"] += 1
                    st["per_lighting"][lighting]["tp"] += 1
                    st["per_height"][hb]["tp"] += 1
                else:
                    st["wrong_class"] += 1

                if is_van and m == "v1":
                    vt = _match_v1_vehicle_type(obj, memb.get("xyxy") or cl["rep_xyxy"])
                    # objects_v2 stores vehicle_type as {"label", "confidence", "model_id"} or null
                    vt_label = vt.get("label") if isinstance(vt, dict) else vt
                    v1_vehicle_type[str(vt_label) if vt_label is not None else "none"] += 1

    denom_pool = object_clusters_correctable + missed_n_sum
    models_out = {}
    for m in model_names_l:
        st = stats[m]
        prec = _prec_dict(st["tp"], st["n_members"])
        recall = (tp_for_recall[m] / denom_pool) if denom_pool else None
        recall_pool_only = (
            tp_for_recall[m] / object_clusters_correctable
            if object_clusters_correctable else None
        )

        def _freeze(d):
            return {
                k: {"tp": v["tp"], "n": v["n"], "precision": _prec_dict(v["tp"], v["n"])}
                for k, v in sorted(d.items(), key=lambda kv: kv[0])
            }

        models_out[m] = {
            "tp": st["tp"],
            "fp": st["fp"],
            "wrong_class": st["wrong_class"],
            "n_members": st["n_members"],
            "precision": prec,
            "recall": recall,
            "recall_pool_only": recall_pool_only,
            "per_class": _freeze(st["per_class"]),
            "per_source": _freeze(st["per_source"]),
            "per_lighting": _freeze(st["per_lighting"]),
            "per_height": {
                k: {
                    "tp": st["per_height"][k]["tp"],
                    "n": st["per_height"][k]["n"],
                    "precision": _prec_dict(st["per_height"][k]["tp"], st["per_height"][k]["n"]),
                }
                for k in ("<25", "25-64", ">=64")
            },
        }

    result = {
        "schema": "a73-eval-score-v1",
        "models": models_out,
        "pooled_recall_denominator": denom_pool,
        "object_clusters": object_clusters_correctable,
        "van": {
            "n_clusters": van_clusters,
            "model_labels": {m: dict(van_model_labels[m]) for m in model_names_l},
            "v1_vehicle_type": dict(v1_vehicle_type),
        },
        "dedup": {"iou": dedup_iou, "extra_tp_boxes_demoted": dedup_extra_tp_demoted},
        "review_stats": {
            "verdict_counts": dict(verdict_counts),
            "missed_n_sum": missed_n_sum,
            "frames_reviewed": frames_in_review,
            "frames_done": frames_done,
            "frames_undone": frames_undone,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(out) + ".partial")
    partial.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    partial.replace(out)
    print(json.dumps({"wrote": str(out), "models": model_names_l}))
    return 0


def cmd_proposals(
    *,
    union_path: Path,
    preds_path: Path,
    review_paths: list[Path],
    iou: float,
    out: Path,
    min_conf: float = 0.0,
    min_height_px: float = 0.0,
    contain_same_class: float = 0.0,
) -> int:
    """New low-conf clusters that do not match any already-reviewed box, for frames with missed_n > 0.

    Filters (all off by default): ``min_conf`` on the cluster max confidence, ``min_height_px`` on the rep box height
    (objects < 25 px were optional for 'missed' in the review rules), and ``contain_same_class`` > 0 drops a proposal
    lying at least that fraction inside an already-labelled object of the SAME class (TTA-shifted copy of a known
    object; different-class containment such as a rider inside a motorcycle box is kept)."""
    union_by = {r["frame_file"]: r for r in load_jsonl(union_path)}
    reviews = _merge_reviews(review_paths)
    out_rows: list[dict] = []
    for row in load_jsonl(preds_path):
        ff = row["frame_file"]
        entry = reviews.get(ff)
        if not entry:
            continue
        missed_n = int(entry.get("missed_n") or 0)
        if missed_n <= 0:
            continue
        reviewed = list((union_by.get(ff) or {}).get("clusters") or [])
        context = _context_objects(reviewed, entry, iou)

        def _inside_same_class(cl: dict) -> bool:
            b = cl["rep_xyxy"]
            for c in context:
                x = c["xyxy"]
                if c["label"] != cl.get("label"):
                    continue
                ix = max(0.0, min(b[2], x[2]) - max(b[0], x[0]))
                iy = max(0.0, min(b[3], x[3]) - max(b[1], x[1]))
                small = max(1e-9, min(box_area(b), box_area(x)))
                if ix * iy / small >= contain_same_class:
                    return True
            return False

        kept = [
            cl for cl in cluster_frame(row.get("models") or {}, iou)
            if not _overlaps_reviewed(cl["rep_xyxy"], reviewed, iou)
            and float(cl.get("max_conf") or 0.0) >= min_conf
            and box_height(cl["rep_xyxy"]) >= min_height_px
            and not (contain_same_class > 0 and _inside_same_class(cl))
        ]
        out_rows.append({
            "frame_file": ff,
            "image_wh": row.get("image_wh"),
            "missed_n": missed_n,
            "clusters": order_clusters(kept),
            "context": context,
        })
    write_jsonl(out, out_rows)
    per_frame = [{"frame_file": r["frame_file"], "proposals": len(r["clusters"])} for r in out_rows]
    print(json.dumps({
        "frames": len(out_rows),
        "sum_missed_n": sum(int(r["missed_n"]) for r in out_rows),
        "proposals_per_frame": per_frame,
        "total_proposals": sum(item["proposals"] for item in per_frame),
    }, ensure_ascii=False))
    return 0


def cmd_html_proposals(
    *,
    a_root: Path,
    proposals_path: Path,
    objects_path: Path,
    queue_path: Path | None,
    label: str,
    out_dir: Path,
) -> int:
    a_root = Path(a_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(proposals_path)
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)}
    lighting_map = load_queue_lighting(queue_path)
    cards = []
    for rec in rows:
        prefill = {"missed_n": int(rec.get("missed_n") or 0)}
        cards.append(_card_html(
            rec, obj_by, lighting_map, a_root, prefill,
            context_boxes=list(rec.get("context") or []),
        ))
    frame_files = [str(r["frame_file"]) for r in rows]
    frame_hash = hashlib.sha256(chr(10).join(frame_files).encode("utf-8")).hexdigest()[:16]
    out_path = out_dir / ("a73_eval_review_p" + label + ".html")
    _render_page(
        page=0,
        n_pages=1,
        cards_html="".join(cards),
        n_sample=len(rows),
        frame_hash=frame_hash,
        out_path=out_path,
        page_label=label,
        sibling_labels=[label],
        instructions_top=_PROPOSALS_TOP,
    )
    print(json.dumps({"wrote": str(out_path), "frames": len(rows), "label": label}))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("subcommand required: union | html | score | split | proposals | html-proposals")
    cmd = argv[0]
    if cmd == "union":
        ap = argparse.ArgumentParser(description="Pool multi-model boxes into clusters")
        ap.add_argument("cmd")
        ap.add_argument("--preds", type=Path, required=True)
        ap.add_argument("--iou", type=float, default=0.5)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_union(preds_path=a.preds, iou=a.iou, out=a.out)
    if cmd == "html":
        ap = argparse.ArgumentParser(description="Build chunked eval review HTML pages")
        ap.add_argument("cmd")
        ap.add_argument("--a-root", type=Path, required=True)
        ap.add_argument("--union", type=Path, required=True)
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--queue", type=Path, default=None)
        ap.add_argument("--chunk", type=int, default=100)
        ap.add_argument("--seed", type=int, default=17)
        ap.add_argument("--out-dir", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_html(
            a_root=a.a_root,
            union_path=a.union,
            objects_path=a.objects,
            queue_path=a.queue,
            chunk=a.chunk,
            seed=a.seed,
            out_dir=a.out_dir,
        )
    if cmd == "score":
        ap = argparse.ArgumentParser(description="Score models from pooled human review")
        ap.add_argument("cmd")
        ap.add_argument("--union", type=Path, required=True)
        ap.add_argument("--preds", type=Path, required=True)
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--queue", type=Path, default=None)
        ap.add_argument("--review", type=Path, nargs="+", required=True)
        ap.add_argument("--dedup-iou", type=float, default=0.5,
                        help="merge clusters judged as the same object (same true class, IoU >= this); 0 = off")
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_score(
            union_path=a.union,
            preds_path=a.preds,
            objects_path=a.objects,
            queue_path=a.queue,
            review_paths=a.review,
            dedup_iou=a.dedup_iou,
            out=a.out,
        )
    if cmd == "split":
        ap = argparse.ArgumentParser(description="Split the not-done frames of one page into N prefilled pages")
        ap.add_argument("cmd")
        ap.add_argument("--a-root", type=Path, required=True)
        ap.add_argument("--union", type=Path, required=True)
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--queue", type=Path, default=None)
        ap.add_argument("--review", type=Path, default=None,
                        help="export of that page (a73_eval_review_pNN.json); omit when the page was never started")
        ap.add_argument("--page", type=int, required=True)
        ap.add_argument("--chunk", type=int, default=100)
        ap.add_argument("--parts", type=int, default=2)
        ap.add_argument("--out-dir", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_split(a_root=a.a_root, union_path=a.union, objects_path=a.objects, queue_path=a.queue,
                         review_path=a.review, page=a.page, chunk=a.chunk, parts=a.parts, out_dir=a.out_dir)
    if cmd == "proposals":
        ap = argparse.ArgumentParser(description="Propose low-conf boxes for frames that still have missed objects")
        ap.add_argument("cmd")
        ap.add_argument("--union", type=Path, required=True)
        ap.add_argument("--preds", type=Path, required=True)
        ap.add_argument("--review", type=Path, nargs="+", required=True)
        ap.add_argument("--iou", type=float, default=0.5)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--min-conf", type=float, default=0.0)
        ap.add_argument("--min-height-px", type=float, default=0.0)
        ap.add_argument("--contain-same-class", type=float, default=0.0,
                        help="drop proposals >= this fraction inside a labelled object of the same class (0 = off)")
        a = ap.parse_args(argv)
        return cmd_proposals(
            union_path=a.union, preds_path=a.preds, review_paths=a.review, iou=a.iou, out=a.out,
            min_conf=a.min_conf, min_height_px=a.min_height_px, contain_same_class=a.contain_same_class,
        )
    if cmd == "html-proposals":
        ap = argparse.ArgumentParser(description="Review page for missed-object proposals")
        ap.add_argument("cmd")
        ap.add_argument("--a-root", type=Path, required=True)
        ap.add_argument("--proposals", type=Path, required=True)
        ap.add_argument("--objects", type=Path, required=True)
        ap.add_argument("--queue", type=Path, default=None)
        ap.add_argument("--label", required=True)
        ap.add_argument("--out-dir", type=Path, required=True)
        a = ap.parse_args(argv)
        return cmd_html_proposals(
            a_root=a.a_root, proposals_path=a.proposals, objects_path=a.objects,
            queue_path=a.queue, label=a.label, out_dir=a.out_dir,
        )
    raise SystemExit("unknown subcommand %r" % (cmd,))


if __name__ == "__main__":
    raise SystemExit(main())
