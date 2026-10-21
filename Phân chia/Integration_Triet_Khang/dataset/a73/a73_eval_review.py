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
  python a73_eval_review.py score-model --union eval_union.jsonl --reviews R.json \
    --preds new_preds.jsonl --model NAME [--frames frames.txt] [--iou 0.5] [--remap on|off|rider-only] \
    --out score.json [--unjudged-out unjudged.jsonl] [--min-conf 0.25] \
    [--auto-mislocalized 0.1] \
    [--unjudged-union page.html.union.jsonl --unjudged-reviews U.json --run-name NAME]
  python a73_eval_review.py html-unjudged --unjudged NAME=unjudged.jsonl --a-root A --out page.html \
    [--page-label uj_A] [--min-conf 0.25] [--auto-mislocalized 0.1]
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

_JS_B64 = "Y29uc3QgUEFHRSA9IF9fUEFHRV9fOwpjb25zdCBOID0gX19OX187CmNvbnN0IEZSQU1FX0hBU0ggPSBfX0ZSQU1FX0hBU0hfXzsKY29uc3QgU1RPUkFHRV9LRVkgPSAnYTczLWV2YWwtcmV2aWV3LXBfX1BBR0VfUEFEX18tJyArIEZSQU1FX0hBU0g7CmNvbnN0IEVYUE9SVF9OQU1FID0gJ2E3M19ldmFsX3Jldmlld19wX19QQUdFX1BBRF9fLmpzb24nOwpmdW5jdGlvbiBjb2xsZWN0SXRlbXMoKSB7CiAgY29uc3QgaXRlbXMgPSB7fTsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgIGNvbnN0IGZmID0gY2FyZC5nZXRBdHRyaWJ1dGUoJ2RhdGEtZnJhbWUnKTsKICAgIGNvbnN0IGJveGVzID0gW107CiAgICBjb25zdCB2YW4gPSBbXTsKICAgIGNvbnN0IHVqSWRzID0gW107CiAgICBsZXQgaGFzVWogPSBmYWxzZTsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnc2VsZWN0W2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKHNlbCkgewogICAgICBib3hlcy5wdXNoKHNlbC52YWx1ZSk7CiAgICAgIGNvbnN0IHVqID0gc2VsLmdldEF0dHJpYnV0ZSgnZGF0YS11ai1pZCcpOwogICAgICBpZiAodWopIGhhc1VqID0gdHJ1ZTsKICAgICAgdWpJZHMucHVzaCh1aiB8fCAnJyk7CiAgICB9KTsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnaW5wdXQudmFuW2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKGNiKSB7CiAgICAgIHZhbi5wdXNoKCEhY2IuY2hlY2tlZCk7CiAgICB9KTsKICAgIGNvbnN0IG1pc3NlZEVsID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcubWlzc2VkX24nKTsKICAgIGxldCBtaXNzZWRfbiA9IDA7CiAgICBpZiAobWlzc2VkRWwpIHsKICAgICAgbWlzc2VkX24gPSBwYXJzZUludChtaXNzZWRFbC52YWx1ZSwgMTApOwogICAgICBpZiAoaXNOYU4obWlzc2VkX24pIHx8IG1pc3NlZF9uIDwgMCkgbWlzc2VkX24gPSAwOwogICAgfQogICAgY29uc3QgaXRlbSA9IHsKICAgICAgYm94ZXM6IGJveGVzLAogICAgICB2YW46IHZhbiwKICAgICAgbWlzc2VkX246IG1pc3NlZF9uLAogICAgICBub3RlOiAoY2FyZC5xdWVyeVNlbGVjdG9yKCcubm90ZScpICYmIGNhcmQucXVlcnlTZWxlY3RvcignLm5vdGUnKS52YWx1ZSkgfHwgJycsCiAgICAgIGRvbmU6ICEhKGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKSAmJiBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5kb25lJykuY2hlY2tlZCkKICAgIH07CiAgICBpZiAoaGFzVWopIGl0ZW0udWpfaWRzID0gdWpJZHM7CiAgICBpdGVtc1tmZl0gPSBpdGVtOwogIH0pOwogIHJldHVybiBpdGVtczsKfQpmdW5jdGlvbiB1cGRhdGVEb25lQ291bnQoKSB7CiAgbGV0IGQgPSAwOwogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5jYXJkIC5kb25lJykuZm9yRWFjaChmdW5jdGlvbiAoY2IpIHsKICAgIGlmIChjYi5jaGVja2VkKSBkKys7CiAgfSk7CiAgY29uc3QgZWwgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnZG9uZS1jb3VudCcpOwogIGlmIChlbCkgZWwudGV4dENvbnRlbnQgPSAnZG9uZSAnICsgZCArICcgLyAnICsgTjsKfQpmdW5jdGlvbiBzYXZlU3RhdGUoKSB7CiAgdHJ5IHsKICAgIGxvY2FsU3RvcmFnZS5zZXRJdGVtKFNUT1JBR0VfS0VZLCBKU09OLnN0cmluZ2lmeSh7aXRlbXM6IGNvbGxlY3RJdGVtcygpfSkpOwogIH0gY2F0Y2ggKGUpIHt9CiAgdXBkYXRlRG9uZUNvdW50KCk7Cn0KZnVuY3Rpb24gcmVzdG9yZVN0YXRlKCkgewogIHRyeSB7CiAgICBjb25zdCByYXcgPSBsb2NhbFN0b3JhZ2UuZ2V0SXRlbShTVE9SQUdFX0tFWSk7CiAgICBpZiAoIXJhdykgcmV0dXJuOwogICAgY29uc3QgZGF0YSA9IEpTT04ucGFyc2UocmF3KTsKICAgIGNvbnN0IGl0ZW1zID0gKGRhdGEgJiYgZGF0YS5pdGVtcykgfHwge307CiAgICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgICAgY29uc3QgZmYgPSBjYXJkLmdldEF0dHJpYnV0ZSgnZGF0YS1mcmFtZScpOwogICAgICBjb25zdCBlbnRyeSA9IGl0ZW1zW2ZmXTsKICAgICAgaWYgKCFlbnRyeSkgcmV0dXJuOwogICAgICBjb25zdCBzZWxzID0gY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCdzZWxlY3RbZGF0YS1ib3hdJyk7CiAgICAgIGNvbnN0IGJveGVzID0gZW50cnkuYm94ZXMgfHwgW107CiAgICAgIHNlbHMuZm9yRWFjaChmdW5jdGlvbiAoc2VsLCBpKSB7CiAgICAgICAgaWYgKGJveGVzW2ldICE9IG51bGwpIHNlbC52YWx1ZSA9IGJveGVzW2ldOwogICAgICB9KTsKICAgICAgY29uc3QgdmFucyA9IGVudHJ5LnZhbiB8fCBbXTsKICAgICAgY2FyZC5xdWVyeVNlbGVjdG9yQWxsKCdpbnB1dC52YW5bZGF0YS1ib3hdJykuZm9yRWFjaChmdW5jdGlvbiAoY2IsIGkpIHsKICAgICAgICBjYi5jaGVja2VkID0gISF2YW5zW2ldOwogICAgICB9KTsKICAgICAgY29uc3QgbWlzc2VkRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5taXNzZWRfbicpOwogICAgICBpZiAobWlzc2VkRWwpIG1pc3NlZEVsLnZhbHVlID0gKGVudHJ5Lm1pc3NlZF9uICE9IG51bGwgPyBlbnRyeS5taXNzZWRfbiA6IDApOwogICAgICBjb25zdCBub3RlRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJyk7CiAgICAgIGlmIChub3RlRWwpIG5vdGVFbC52YWx1ZSA9IGVudHJ5Lm5vdGUgfHwgJyc7CiAgICAgIGNvbnN0IGRvbmVFbCA9IGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKTsKICAgICAgaWYgKGRvbmVFbCkgZG9uZUVsLmNoZWNrZWQgPSAhIWVudHJ5LmRvbmU7CiAgICB9KTsKICB9IGNhdGNoIChlKSB7fQogIHVwZGF0ZURvbmVDb3VudCgpOwp9CmZ1bmN0aW9uIHNldEhpZ2hsaWdodChjYXJkLCBpZHgpIHsKICBjb25zdCB2aWV3ZXIgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy52aWV3ZXInKTsKICBpZiAoIXZpZXdlcikgcmV0dXJuOwogIHZpZXdlci5jbGFzc05hbWUgPSAndmlld2VyJzsKICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJy5ib3gtcm93JykuZm9yRWFjaChmdW5jdGlvbiAocm93KSB7CiAgICByb3cuY2xhc3NMaXN0LnJlbW92ZSgnaGwnKTsKICB9KTsKICBpZiAoaWR4ID09PSBudWxsIHx8IGlkeCA9PT0gdW5kZWZpbmVkIHx8IGlkeCA9PT0gJycpIHJldHVybjsKICB2aWV3ZXIuY2xhc3NMaXN0LmFkZCgnaGwtJyArIGlkeCk7CiAgY29uc3Qgcm93ID0gY2FyZC5xdWVyeVNlbGVjdG9yKCcuYm94LXJvd1tkYXRhLWJveD0iJyArIGlkeCArICciXScpOwogIGlmIChyb3cpIHJvdy5jbGFzc0xpc3QuYWRkKCdobCcpOwp9CmZ1bmN0aW9uIGNsZWFySGlnaGxpZ2h0KGNhcmQpIHsgc2V0SGlnaGxpZ2h0KGNhcmQsIG51bGwpOyB9CmRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5jYXJkJykuZm9yRWFjaChmdW5jdGlvbiAoY2FyZCkgewogIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnLmJveC1yb3cnKS5mb3JFYWNoKGZ1bmN0aW9uIChyb3cpIHsKICAgIGNvbnN0IGlkeCA9IHJvdy5nZXRBdHRyaWJ1dGUoJ2RhdGEtYm94Jyk7CiAgICByb3cuYWRkRXZlbnRMaXN0ZW5lcignbW91c2VlbnRlcicsIGZ1bmN0aW9uICgpIHsgc2V0SGlnaGxpZ2h0KGNhcmQsIGlkeCk7IH0pOwogICAgcm93LmFkZEV2ZW50TGlzdGVuZXIoJ21vdXNlbGVhdmUnLCBmdW5jdGlvbiAoKSB7IGNsZWFySGlnaGxpZ2h0KGNhcmQpOyB9KTsKICAgIHJvdy5hZGRFdmVudExpc3RlbmVyKCdmb2N1c2luJywgZnVuY3Rpb24gKCkgeyBzZXRIaWdobGlnaHQoY2FyZCwgaWR4KTsgfSk7CiAgICByb3cuYWRkRXZlbnRMaXN0ZW5lcignZm9jdXNvdXQnLCBmdW5jdGlvbiAoKSB7IGNsZWFySGlnaGxpZ2h0KGNhcmQpOyB9KTsKICB9KTsKICBjYXJkLnF1ZXJ5U2VsZWN0b3JBbGwoJy5vYm94LCAub2xhYmVsJykuZm9yRWFjaChmdW5jdGlvbiAoZWwpIHsKICAgIGNvbnN0IGlkeCA9IGVsLmdldEF0dHJpYnV0ZSgnZGF0YS1ib3gnKTsKICAgIGVsLmFkZEV2ZW50TGlzdGVuZXIoJ21vdXNlZW50ZXInLCBmdW5jdGlvbiAoKSB7IHNldEhpZ2hsaWdodChjYXJkLCBpZHgpOyB9KTsKICAgIGVsLmFkZEV2ZW50TGlzdGVuZXIoJ21vdXNlbGVhdmUnLCBmdW5jdGlvbiAoKSB7IGNsZWFySGlnaGxpZ2h0KGNhcmQpOyB9KTsKICB9KTsKICBjYXJkLmFkZEV2ZW50TGlzdGVuZXIoJ2NoYW5nZScsIHNhdmVTdGF0ZSk7CiAgY2FyZC5hZGRFdmVudExpc3RlbmVyKCdpbnB1dCcsIHNhdmVTdGF0ZSk7Cn0pOwpjb25zdCBmcyA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdmcycpOwpjb25zdCBmc0JvZHkgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnZnMtYm9keScpOwpmdW5jdGlvbiBvcGVuRnModmlld2VyKSB7CiAgZnNCb2R5LmlubmVySFRNTCA9ICcnOwogIGNvbnN0IGNsb25lID0gdmlld2VyLmNsb25lTm9kZSh0cnVlKTsKICBjbG9uZS5jbGFzc0xpc3QuYWRkKCdmcy12aWV3ZXInKTsKICBmc0JvZHkuYXBwZW5kQ2hpbGQoY2xvbmUpOwogIGZzLmNsYXNzTGlzdC5hZGQoJ29wZW4nKTsKfQpmdW5jdGlvbiBjbG9zZUZzKCkgewogIGZzLmNsYXNzTGlzdC5yZW1vdmUoJ29wZW4nKTsKICBmc0JvZHkuaW5uZXJIVE1MID0gJyc7Cn0KZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnLnZpZXdlcicpLmZvckVhY2goZnVuY3Rpb24gKHZpZXdlcikgewogIHZpZXdlci5hZGRFdmVudExpc3RlbmVyKCdjbGljaycsIGZ1bmN0aW9uIChldikgewogICAgaWYgKGV2LnRhcmdldCAmJiBldi50YXJnZXQuY2xvc2VzdCAmJiBldi50YXJnZXQuY2xvc2VzdCgnc2VsZWN0JykpIHJldHVybjsKICAgIG9wZW5Gcyh2aWV3ZXIpOwogIH0pOwp9KTsKZnMuYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCBmdW5jdGlvbiAoKSB7IGNsb3NlRnMoKTsgfSk7CmRvY3VtZW50LmFkZEV2ZW50TGlzdGVuZXIoJ2tleWRvd24nLCBmdW5jdGlvbiAoZXYpIHsKICBpZiAoZXYua2V5ID09PSAnRXNjYXBlJykgY2xvc2VGcygpOwp9KTsKZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2V4cG9ydCcpLm9uY2xpY2sgPSBmdW5jdGlvbiAoKSB7CiAgY29uc3QgaXRlbXMgPSBjb2xsZWN0SXRlbXMoKTsKICBjb25zdCBwYXlsb2FkID0ge3NjaGVtYTogJ2E3My1ldmFsLXJldmlldy12MScsIHBhZ2U6IFBBR0UsIGl0ZW1zOiBpdGVtc307CiAgY29uc3QgYmxvYiA9IG5ldyBCbG9iKFtKU09OLnN0cmluZ2lmeShwYXlsb2FkLCBudWxsLCAxKV0sIHt0eXBlOiAnYXBwbGljYXRpb24vanNvbid9KTsKICBjb25zdCBhID0gZG9jdW1lbnQuY3JlYXRlRWxlbWVudCgnYScpOwogIGEuaHJlZiA9IFVSTC5jcmVhdGVPYmplY3RVUkwoYmxvYik7CiAgYS5kb3dubG9hZCA9IEVYUE9SVF9OQU1FOwogIGEuY2xpY2soKTsKICBVUkwucmV2b2tlT2JqZWN0VVJMKGEuaHJlZik7Cn07CmRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdyZXNldCcpLm9uY2xpY2sgPSBmdW5jdGlvbiAoKSB7CiAgaWYgKCFjb25maXJtKCdSZXNldCBhbGwgY2hvaWNlcz8nKSkgcmV0dXJuOwogIHRyeSB7IGxvY2FsU3RvcmFnZS5yZW1vdmVJdGVtKFNUT1JBR0VfS0VZKTsgfSBjYXRjaCAoZSkge30KICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuY2FyZCcpLmZvckVhY2goZnVuY3Rpb24gKGNhcmQpIHsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnc2VsZWN0W2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKHNlbCkgewogICAgICBzZWwudmFsdWUgPSAnY29ycmVjdCc7CiAgICB9KTsKICAgIGNhcmQucXVlcnlTZWxlY3RvckFsbCgnaW5wdXQudmFuW2RhdGEtYm94XScpLmZvckVhY2goZnVuY3Rpb24gKGNiKSB7CiAgICAgIGNiLmNoZWNrZWQgPSBmYWxzZTsKICAgIH0pOwogICAgY29uc3QgbWlzc2VkRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5taXNzZWRfbicpOwogICAgaWYgKG1pc3NlZEVsKSBtaXNzZWRFbC52YWx1ZSA9IDA7CiAgICBjb25zdCBub3RlRWwgPSBjYXJkLnF1ZXJ5U2VsZWN0b3IoJy5ub3RlJyk7CiAgICBpZiAobm90ZUVsKSBub3RlRWwudmFsdWUgPSAnJzsKICAgIGNvbnN0IGRvbmVFbCA9IGNhcmQucXVlcnlTZWxlY3RvcignLmRvbmUnKTsKICAgIGlmIChkb25lRWwpIGRvbmVFbC5jaGVja2VkID0gZmFsc2U7CiAgfSk7CiAgdXBkYXRlRG9uZUNvdW50KCk7Cn07CnJlc3RvcmVTdGF0ZSgpOwo="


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
    path.parent.mkdir(parents=True, exist_ok=True)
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
        uj = c.get("uj_id")
        uj_attr = ""
        if uj:
            uj_attr = " data-uj-id=" + q + html_mod.escape(str(uj), quote=True) + q
        box_html.append(
            "<label class=" + q + "box-row" + q + " data-box=" + q + str(i) + q
            + " tabindex=" + q + "0" + q + ">"
            + "<span class=" + q + "swatch" + q + " style=" + q + "background:" + color + q + "></span>"
            + "#" + str(i) + " " + html_mod.escape(lab)
            + " (" + conf_s + ") "
            + "<select data-box=" + q + str(i) + q + uj_attr + ">" + _eval_box_options(verdict) + "</select>"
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


def _centre_inside(xyxy: list[float], other: list[float]) -> bool:
    cx = (float(xyxy[0]) + float(xyxy[2])) / 2.0
    cy = (float(xyxy[1]) + float(xyxy[3])) / 2.0
    x1, y1, x2, y2 = (float(v) for v in other)
    return x1 <= cx <= x2 and y1 <= cy <= y2


def _object_xyxy(obj) -> list[float] | None:
    if isinstance(obj, dict):
        rep = obj.get("xyxy") or obj.get("rep_xyxy")
    else:
        rep = obj
    if not rep or len(rep) != 4:
        return None
    return [float(v) for v in rep]


def _mislocalized_against(xyxy: list[float], objects: list, iou: float) -> bool:
    """True when an unmatched box is a mislocalized duplicate of a reviewed object.

    The reason is ``mislocalized``: IoU with any true-object box is >= ``iou``, or the
    box centre lies inside such a box. Class is ignored.
    """
    for obj in objects:
        rep = _object_xyxy(obj)
        if rep is None:
            continue
        if iou_xyxy(xyxy, rep) >= float(iou) or _centre_inside(xyxy, rep):
            return True
    return False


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


def class_truth_count(counts: dict | None, label: str) -> int:
    """Truth objects of ``label``. A ``van`` counts toward every ``VAN_OK`` class."""
    if not counts:
        return 0
    total = int(counts.get(label) or 0)
    if label in VAN_OK:
        total += int(counts.get("van") or 0)
    return total


def frame_class_truth(clusters: list[dict], judgments: list, vans: list, added: list[dict], dedup_iou: float) -> dict[str, int]:
    """Distinct truth objects on one frame, after unjudged-review additions.

    Keys are true classes. ``van`` is its own key (see ``class_truth_count``).
    Unlabeled ``missed_n`` is not a class and is not included.
    """
    truth, groups = _object_groups(clusters, judgments, vans, dedup_iou)
    counts: dict[str, int] = {}

    def add(label: str) -> None:
        if not label:
            return
        counts[label] = counts.get(label, 0) + 1

    for idxs in groups.values():
        token = truth[idxs[0]] if idxs else None
        if token:
            add(str(token))
    for obj in added:
        if obj.get("is_van"):
            add("van")
        else:
            add(str(obj.get("true_class") or ""))
    return counts


def _average_precision(pairs: list[tuple], n_objects: int | None) -> tuple[float, list[dict]]:
    """All-point interpolated AP, same definition as the pooled-review PR bootstrap.

    ``pairs`` are ``(confidence, is_tp)``. ``n_objects is None`` keeps the legacy
    per-class curve that normalises recall by the model's own true-positive count.
    An int, including 0, is the recall denominator (0 truths => AP 0).
    """
    ordered = sorted(pairs, key=lambda item: -float(item[0]))
    if not ordered:
        return 0.0, []
    tp_cum = 0
    precision: list[float] = []
    tps: list[int] = []
    for rank, item in enumerate(ordered, start=1):
        tp_cum += 1 if item[1] else 0
        tps.append(tp_cum)
        precision.append(tp_cum / rank)
    if n_objects is None:
        denom = max(1, tps[-1] if tps else 1)
        recall = [t / float(denom) for t in tps]
    elif n_objects <= 0:
        recall = [0.0 for _t in tps]
    else:
        recall = [t / float(n_objects) for t in tps]
    envelope = [0.0] * len(precision)
    running = 0.0
    for i in range(len(precision) - 1, -1, -1):
        running = precision[i] if precision[i] > running else running
        envelope[i] = running
    ap = 0.0
    prev = 0.0
    points: list[dict] = []
    for rec, env in zip(recall, envelope):
        ap += (rec - prev) * env
        prev = rec
        points.append({"recall": rec, "precision": env})
    return float(ap), points


def _vn_class_remap():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "runtime" / "vn_class_remap.py"
    spec = importlib.util.spec_from_file_location("vn_class_remap_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.vn_class_remap


def _read_frame_list(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if name:
            names.append(name)
    return set(names)


def _boxes_for_model(pred_rows: list[dict], model: str) -> tuple[dict[str, list[dict]], dict[str, str]]:
    by: dict[str, list[dict]] = defaultdict(list)
    source: dict[str, str] = {}
    for row in pred_rows:
        ff = str(row.get("frame_file") or "")
        if not ff:
            continue
        if row.get("source"):
            source[ff] = str(row["source"])
        models = row.get("models") if isinstance(row.get("models"), dict) else None
        raw = None
        if models is not None and model in models:
            raw = models.get(model) or []
        elif str(row.get("model") or "") == model:
            raw = row.get("boxes") or []
        if raw is None:
            continue
        for box in raw:
            conf = box.get("confidence")
            if conf is None:
                conf = box.get("conf") or 0.0
            by[ff].append({
                "label": str(box.get("label") or ""),
                "confidence": float(conf),
                "xyxy": [float(v) for v in box["xyxy"]],
            })
    return by, source


def _greedy_cluster_match(boxes: list[dict], clusters: list[dict], iou_thr: float) -> list[int | None]:
    """Greedy class-agnostic match, highest confidence first. One cluster is used at most once."""
    order = sorted(range(len(boxes)), key=lambda i: (-float(boxes[i]["confidence"]), i))
    used: set[int] = set()
    assigned: list[int | None] = [None] * len(boxes)
    for bi in order:
        best_i = None
        best_ov = float(iou_thr)
        xy = boxes[bi]["xyxy"]
        for ci, cl in enumerate(clusters):
            if ci in used:
                continue
            ov = iou_xyxy(xy, cl["rep_xyxy"])
            if ov >= iou_thr and (best_i is None or ov > best_ov):
                best_i = ci
                best_ov = ov
        if best_i is not None:
            used.add(best_i)
            assigned[bi] = best_i
    return assigned


def _judge_box(label: str, verdict: str, is_van: bool, cluster_label: str) -> tuple[str, bool]:
    """Return ``('tp'|'fp', is_tp)`` for a box matched to a reviewed verdict."""
    is_obj, true_class = _truth_from_verdict(verdict, cluster_label)
    if not is_obj:
        return "fp", False
    if _member_is_tp(label, true_class, is_van):
        return "tp", True
    return "fp", False


def _xyxy_close(a: list[float], b: list[float], tol: float = 0.01) -> bool:
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _verdict_for_uj(entry: dict, uj_id: str) -> tuple[str, bool] | None:
    ids = [str(item) for item in (entry.get("uj_ids") or [])]
    if not uj_id or uj_id not in ids:
        return None
    index = ids.index(uj_id)
    boxes = list(entry.get("boxes") or [])
    if index >= len(boxes):
        return None
    vans = list(entry.get("van") or [])
    is_van = bool(vans[index]) if index < len(vans) else False
    return str(boxes[index]), is_van


def _run_member_xyxy(cluster: dict, run_name: str | None) -> list[float] | None:
    if not run_name:
        return None
    member = (cluster.get("members") or {}).get(run_name)
    if not isinstance(member, dict):
        return None
    xy = member.get("xyxy") or []
    if len(xy) != 4:
        return None
    return [float(v) for v in xy]


def _unjudged_additions(
    reviews: dict[str, dict],
    union_rows: list[dict] | None,
) -> tuple[dict[str, list[dict]], dict[str, dict[str, list[list[float]]]]]:
    """Ground truth the pooled review missed, plus per-run false-positive boxes.

    A ``correct`` or ``wrong_class`` cluster is one real object, even when several
    runs contributed a box. Every ``drawn`` box is another object unless it overlaps
    an added object at IoU 0.5. ``false_positive`` and ``duplicate`` are not objects;
    those boxes are false positives only for the runs that produced them.
    """
    added: dict[str, list[dict]] = {}
    fp_boxes: dict[str, dict[str, list[list[float]]]] = {}
    for row in union_rows or []:
        ff = str(row.get("frame_file") or "")
        entry = reviews.get(ff) or {}
        if not ff or not entry.get("done"):
            continue
        for cl in row.get("clusters") or []:
            verdict = _verdict_for_uj(entry, str(cl.get("uj_id") or ""))
            if verdict is None:
                continue
            text, is_van = verdict
            is_obj, true_class = _truth_from_verdict(text, str(cl.get("label") or ""))
            xy = _object_xyxy(cl)
            if is_obj and true_class and xy is not None:
                added.setdefault(ff, []).append({
                    "xyxy": xy,
                    "true_class": true_class,
                    "is_van": is_van,
                    "members": cl.get("members") or {},
                })
                continue
            if text not in ("false_positive", "duplicate") or xy is None:
                continue
            for run_name, member in (cl.get("members") or {}).items():
                member_xy = member.get("xyxy") if isinstance(member, dict) else None
                if not member_xy or len(member_xy) != 4:
                    continue
                fp_boxes.setdefault(ff, {}).setdefault(str(run_name), []).append(
                    [float(v) for v in member_xy]
                )
    for ff, entry in reviews.items():
        if not isinstance(entry, dict):
            continue
        existing = [obj["xyxy"] for obj in added.get(ff, [])]
        for drawn in entry.get("drawn") or []:
            if not isinstance(drawn, dict):
                continue
            xy = _object_xyxy(drawn)
            if xy is None:
                continue
            if any(iou_xyxy(xy, prev) >= 0.5 for prev in existing):
                continue
            is_van = bool(drawn.get("van"))
            label = str(drawn.get("label") or "")
            if is_van and not label:
                label = "car"
            if not label:
                continue
            added.setdefault(ff, []).append({
                "xyxy": xy,
                "true_class": label,
                "is_van": is_van,
                "members": {},
            })
            existing.append(xy)
    return added, fp_boxes


def _match_added_objects(boxes: list[dict], objects: list[dict]) -> dict[int, int]:
    """Greedy IoU match. A box is a TP only when IoU >= 0.5 and ``_member_is_tp`` accepts it."""
    order = sorted(range(len(boxes)), key=lambda i: (-float(boxes[i]["confidence"]), i))
    claimed: set[int] = set()
    assigned: dict[int, int] = {}
    for bi in order:
        box = boxes[bi]
        best_j = None
        best_ov = 0.5
        for j, obj in enumerate(objects):
            if j in claimed:
                continue
            if not _member_is_tp(box["label"], obj["true_class"], bool(obj["is_van"])):
                continue
            ov = iou_xyxy(box["xyxy"], obj["xyxy"])
            if ov >= 0.5 and (best_j is None or ov > best_ov):
                best_j = j
                best_ov = ov
        if best_j is not None:
            claimed.add(best_j)
            assigned[bi] = best_j
    return assigned


def score_model_document(
    *,
    union_rows: list[dict],
    reviews: dict[str, dict],
    pred_rows: list[dict],
    model: str,
    iou: float = 0.5,
    remap: str = "off",
    frame_filter: set[str] | None = None,
    unjudged_reviews: dict[str, dict] | None = None,
    obj_by: dict | None = None,
    unjudged_union_rows: list[dict] | None = None,
    run_name: str | None = None,
    min_conf: float = 0.0,
    auto_mislocalized: float | None = None,
) -> tuple[dict, list[dict]]:
    """Score ``model`` against the pooled review. Returns ``(score_doc, unjudged_rows)``.

    Boxes with confidence below ``min_conf`` are removed before remap and matching,
    so they are not TP, FP, or unjudged. ``0.0`` keeps every box.

    When ``auto_mislocalized`` is set, an unmatched box whose IoU with any reviewed
    true-object box of the frame is >= that value, or whose centre lies inside such
    a box, is an FP with reason ``mislocalized`` and leaves the unjudged bucket.
    ``None`` leaves that rule off.

    ``correct`` / ``wrong_class`` boxes in ``unjudged_reviews``, and every drawn box
    in that export, are real objects added to this frame for every model. They raise
    the recall denominator (``added_objects``). A box with IoU >= 0.5 that passes
    ``_member_is_tp`` is a TP; a model with no such box takes a false negative.
    ``false_positive`` / ``duplicate`` boxes are FP only for the run that produced them.
    One union cluster is one object.
    """
    boxes_by, pred_source = _boxes_for_model(pred_rows, model)
    threshold = float(min_conf)
    for ff in list(boxes_by):
        boxes_by[ff] = [box for box in boxes_by[ff] if box["confidence"] >= threshold]
    if remap in ("on", "rider-only"):
        remap_fn = _vn_class_remap()
        bicycle = remap == "on"
        for ff, boxes in list(boxes_by.items()):
            boxes_by[ff], _stats = remap_fn(boxes, bicycle_to_motorcycle=bicycle)
    obj_by = obj_by or {}
    unjudged_reviews = unjudged_reviews or {}
    added_by_frame, fp_by_frame = _unjudged_additions(unjudged_reviews, unjudged_union_rows)
    tp = fp = unjudged_n = auto_mislocalized_n = added_objects_n = 0
    truth_totals: Counter[str] = Counter()
    auto_thr = None if auto_mislocalized is None else float(auto_mislocalized)
    missed_sum = 0
    object_n = 0
    per_class: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0})
    per_source: dict[str, dict] = {
        "A73": {"tp": 0, "fp": 0, "unjudged": 0, "n_obj": 0, "pairs": []},
        "dashcam": {"tp": 0, "fp": 0, "unjudged": 0, "n_obj": 0, "pairs": []},
    }
    per_frame: list[dict] = []
    unjudged_rows: list[dict] = []
    all_pairs: list[tuple] = []

    for row in union_rows:
        ff = str(row["frame_file"])
        if frame_filter is not None and ff not in frame_filter:
            continue
        entry = reviews.get(ff)
        if not entry or not entry.get("done"):
            continue
        clusters = list(row.get("clusters") or [])
        judgments = list(entry.get("boxes") or [])
        vans = list(entry.get("van") or [])
        _demoted, n_objects = _dedup_objects(clusters, judgments, vans, iou)
        missed = int(entry.get("missed_n") or 0)
        frame_added = list(added_by_frame.get(ff) or [])
        n_added = len(frame_added)
        n_obj = n_objects + missed + n_added
        object_n += n_objects
        missed_sum += missed
        added_objects_n += n_added
        _truth, groups = _object_groups(clusters, judgments, vans, iou)
        group_of: dict[int, int] = {}
        for gid, idxs in groups.items():
            for ci in idxs:
                group_of[ci] = gid
        source = str(
            row.get("source")
            or pred_source.get(ff)
            or (obj_by.get(ff) or {}).get("source")
            or ""
        )
        boxes = list(boxes_by.get(ff) or [])
        assigned = _greedy_cluster_match(boxes, clusters, iou) if boxes else []
        claimed_tp: set[int] = set()
        frame_recs: list[tuple] = []
        unmatched: list[dict] = []
        for box, ci in zip(boxes, assigned):
            if ci is None:
                unmatched.append(box)
                continue
            verdict = str(judgments[ci]) if ci < len(judgments) else "correct"
            is_van = bool(vans[ci]) if ci < len(vans) else False
            _kind, is_tp = _judge_box(box["label"], verdict, is_van, str(clusters[ci].get("label") or ""))
            gid = group_of.get(ci)
            if is_tp and gid is not None and gid in claimed_tp:
                is_tp = False
            if is_tp and gid is not None:
                claimed_tp.add(gid)
            frame_recs.append((float(box["confidence"]), is_tp, box["label"]))
        fp_xys = list((fp_by_frame.get(ff) or {}).get(run_name or "") or [])
        pending: list[dict] = []
        for box in unmatched:
            if any(_xyxy_close(box["xyxy"], xy) for xy in fp_xys):
                frame_recs.append((float(box["confidence"]), False, box["label"]))
                continue
            pending.append(box)
        assigned_added = _match_added_objects(pending, frame_added)
        still = []
        for bi, box in enumerate(pending):
            if bi in assigned_added:
                frame_recs.append((float(box["confidence"]), True, box["label"]))
                continue
            member_xy = None
            judged_member = False
            for obj in frame_added:
                member_xy = _run_member_xyxy(obj, run_name)
                if member_xy is not None and _xyxy_close(box["xyxy"], member_xy):
                    judged_member = True
                    break
            if judged_member:
                frame_recs.append((float(box["confidence"]), False, box["label"]))
                continue
            still.append(box)
        context = _context_objects(clusters, entry, iou)
        for obj in frame_added:
            context.append({"xyxy": list(obj["xyxy"]), "label": obj["true_class"]})
        for box in still:
            if auto_thr is not None and _mislocalized_against(box["xyxy"], context, auto_thr):
                frame_recs.append((float(box["confidence"]), False, box["label"]))
                auto_mislocalized_n += 1
                continue
            unjudged_n += 1
            if source in per_source:
                per_source[source]["unjudged"] += 1
            unjudged_rows.append({
                "frame_file": ff,
                "xyxy": [float(v) for v in box["xyxy"]],
                "label": box["label"],
                "conf": float(box["confidence"]),
                "context": context,
            })
        frame_recs.sort(key=lambda item: -item[0])
        for conf, is_tp, label in frame_recs:
            if is_tp:
                tp += 1
                per_class[label]["tp"] += 1
            else:
                fp += 1
                per_class[label]["fp"] += 1
            if source in per_source:
                per_source[source]["tp" if is_tp else "fp"] += 1
                per_source[source]["pairs"].append((conf, is_tp))
            all_pairs.append((conf, is_tp, label))
        if source in per_source:
            per_source[source]["n_obj"] += n_obj
        frame_truth = frame_class_truth(clusters, judgments, vans, frame_added, iou)
        truth_totals.update(frame_truth)
        per_frame.append({
            "frame_file": ff,
            "source": source,
            "n_obj": n_obj,
            "n_obj_by_class": frame_truth,
            "conf": [c for c, _t, _l in frame_recs],
            "tp": [1 if t else 0 for _c, t, _l in frame_recs],
            "fp": [0 if t else 1 for _c, t, _l in frame_recs],
            "label": [lab for _c, _t, lab in frame_recs],
        })

    judged_n = tp + fp
    pooled = object_n + missed_sum + added_objects_n
    ap, pr = _average_precision([(c, t) for c, t, _l in all_pairs], pooled)
    per_class_out = {}
    labels = set(per_class)
    for key, n_key in truth_totals.items():
        if not n_key:
            continue
        if key == "van":
            labels.update(VAN_OK)
        else:
            labels.add(key)
    for label in sorted(labels):
        st = per_class[label]
        n = st["tp"] + st["fp"]
        n_truth = class_truth_count(truth_totals, label)
        class_pairs = [(c, t) for c, t, lab in all_pairs if lab == label]
        class_ap, _pts = _average_precision(class_pairs, n_truth)
        own_ap, _own_pts = _average_precision(class_pairs, None)
        per_class_out[label] = {
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": max(0, n_truth - st["tp"]),
            "n": n,
            "n_truth": n_truth,
            "precision": _prec_dict(st["tp"], n),
            "ap": class_ap,
            "per_class_ap_own_tp_scaled": own_ap,
        }
    per_source_out = {}
    for name, st in per_source.items():
        n = st["tp"] + st["fp"]
        src_ap, _pts = _average_precision(st["pairs"], st["n_obj"])
        per_source_out[name] = {
            "tp": st["tp"],
            "fp": st["fp"],
            "unjudged": st["unjudged"],
            "n_obj": st["n_obj"],
            "precision": _prec_dict(st["tp"], n),
            "recall": (st["tp"] / st["n_obj"]) if st["n_obj"] else None,
            "ap": src_ap,
        }
    doc = {
        "schema": "a73-score-model-v1",
        "model": model,
        "remap": remap,
        "iou": iou,
        "min_conf": threshold,
        "tp": tp,
        "fp": fp,
        "unjudged": unjudged_n,
        "auto_mislocalized": auto_mislocalized_n,
        "precision": _prec_dict(tp, judged_n),
        "precision_unjudged_all_fp": _prec_dict(tp, judged_n + unjudged_n),
        "precision_unjudged_all_tp": _prec_dict(tp + unjudged_n, judged_n + unjudged_n),
        "recall": (tp / pooled) if pooled else None,
        "object_count": object_n,
        "missed_n": missed_sum,
        "added_objects": added_objects_n,
        "pooled_object_count": pooled,
        "per_class": per_class_out,
        "per_source": per_source_out,
        "ap": ap,
        "pr": pr,
        "per_frame": per_frame,
    }
    return doc, unjudged_rows


def cmd_score_model(
    *,
    union_path: Path,
    review_paths: list[Path],
    preds_path: Path,
    model: str,
    out: Path,
    frames_path: Path | None = None,
    iou: float = 0.5,
    remap: str = "off",
    unjudged_out: Path | None = None,
    unjudged_review_paths: list[Path] | None = None,
    objects_path: Path | None = None,
    unjudged_union_path: Path | None = None,
    run_name: str | None = None,
    min_conf: float = 0.0,
    auto_mislocalized: float | None = None,
) -> int:
    refuse_overwrite(out)
    if unjudged_out is not None:
        refuse_overwrite(unjudged_out)
    if unjudged_union_path is not None and not run_name:
        raise SystemExit("score-model --unjudged-union requires --run-name NAME")
    obj_by = {r["frame_file"]: r for r in load_objects(objects_path)} if objects_path else {}
    doc, unjudged_rows = score_model_document(
        union_rows=load_jsonl(union_path),
        reviews=_merge_reviews(review_paths),
        pred_rows=load_jsonl(preds_path),
        model=model,
        iou=iou,
        remap=remap,
        frame_filter=_read_frame_list(frames_path),
        unjudged_reviews=_merge_reviews(unjudged_review_paths or []),
        obj_by=obj_by,
        unjudged_union_rows=load_jsonl(unjudged_union_path) if unjudged_union_path else None,
        run_name=run_name,
        min_conf=min_conf,
        auto_mislocalized=auto_mislocalized,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(out) + ".partial")
    partial.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    partial.replace(out)
    if unjudged_out is not None:
        write_jsonl(unjudged_out, unjudged_rows)
    print(json.dumps({
        "wrote": str(out),
        "model": model,
        "tp": doc["tp"],
        "fp": doc["fp"],
        "unjudged": doc["unjudged"],
        "auto_mislocalized": doc["auto_mislocalized"],
        "added_objects": doc["added_objects"],
        "ap": doc["ap"],
    }))
    return 0


def _dedupe_context(boxes: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    out: list[dict] = []
    for box in boxes:
        xy = box.get("xyxy")
        if not xy or len(xy) != 4:
            continue
        key = (str(box.get("label") or ""), tuple(round(float(v), 4) for v in xy))
        if key in seen:
            continue
        seen.add(key)
        out.append({"xyxy": [float(v) for v in xy], "label": box.get("label")})
    return out


def _parse_unjudged_spec(text: str) -> tuple[str, Path]:
    """``NAME=path.jsonl`` or a bare path whose run name is the file stem."""
    raw = str(text)
    if "=" in raw:
        name, rest = raw.split("=", 1)
        if name and rest and "/" not in name and "\\" not in name:
            return name, Path(rest)
    path = Path(raw)
    return path.stem, path


def _union_clusters(frame_file: str, clusters: list[dict]) -> list[dict]:
    """Stable ids in card order. ``xyxy`` is the cluster representative."""
    tagged = []
    for k, cl in enumerate(clusters):
        members = {}
        for run_name, member in (cl.get("members") or {}).items():
            members[str(run_name)] = {
                "xyxy": [float(v) for v in member["xyxy"]],
                "label": str(member.get("label") or ""),
                "confidence": float(member.get("confidence") or 0.0),
            }
        tagged.append({
            "uj_id": "%s#%d" % (frame_file, k),
            "label": str(cl.get("label") or ""),
            "xyxy": [float(v) for v in cl["rep_xyxy"]],
            "members": members,
            "rep_xyxy": [float(v) for v in cl["rep_xyxy"]],
            "max_conf": cl.get("max_conf"),
        })
    return tagged


def cmd_html_unjudged(
    *,
    unjudged_runs: list[tuple[str, Path]],
    a_root: Path,
    out: Path,
    page_label: str = "uj_A",
    min_conf: float = 0.0,
    auto_mislocalized: float | None = None,
) -> int:
    """One review card per frame for the class-agnostic union (IoU 0.5) of unjudged boxes.

    Also writes ``<out>.union.jsonl`` with one row per frame and ``uj_id`` per cluster.
    """
    a_root = Path(a_root)
    out = Path(out)
    union_path = Path(str(out) + ".union.jsonl")
    refuse_overwrite(out)
    refuse_overwrite(union_path)
    by_frame: dict[str, dict] = {}
    frame_order: list[str] = []
    for run_name, path in unjudged_runs:
        for row in load_jsonl(path):
            conf = row.get("conf")
            if conf is None:
                conf = row.get("confidence") or 0.0
            if float(conf) < float(min_conf):
                continue
            xyxy = [float(v) for v in row["xyxy"]]
            if auto_mislocalized is not None and _mislocalized_against(
                xyxy, list(row.get("context") or []), float(auto_mislocalized),
            ):
                continue
            ff = str(row["frame_file"])
            slot = by_frame.get(ff)
            if slot is None:
                slot = {"models": {}, "context": []}
                by_frame[ff] = slot
                frame_order.append(ff)
            slot["models"].setdefault(run_name, []).append({
                "label": str(row.get("label") or ""),
                "confidence": float(conf),
                "xyxy": xyxy,
            })
            slot["context"].extend(list(row.get("context") or []))
    cards: list[str] = []
    union_rows: list[dict] = []
    for ff in frame_order:
        slot = by_frame[ff]
        tagged = _union_clusters(ff, order_clusters(cluster_frame(slot["models"], 0.5)))
        union_rows.append({
            "frame_file": ff,
            "clusters": [
                {
                    "uj_id": cl["uj_id"],
                    "label": cl["label"],
                    "xyxy": cl["xyxy"],
                    "members": cl["members"],
                }
                for cl in tagged
            ],
        })
        rec = {"frame_file": ff, "clusters": tagged}
        context = _dedupe_context(slot["context"])
        cards.append(_card_html(
            rec, {}, {}, a_root,
            context_boxes=context if context else None,
        ))
    frame_hash = hashlib.sha256(chr(10).join(frame_order).encode("utf-8")).hexdigest()[:16]
    write_jsonl(union_path, union_rows)
    _render_page(
        page=0,
        n_pages=1,
        cards_html="".join(cards),
        n_sample=len(frame_order),
        frame_hash=frame_hash,
        out_path=out,
        page_label=page_label,
        sibling_labels=[page_label],
    )
    print(json.dumps({
        "wrote": str(out),
        "union": str(union_path),
        "frames": len(frame_order),
        "page_label": page_label,
    }))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(
            "subcommand required: union | html | score | split | proposals | html-proposals | score-model | html-unjudged"
        )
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
    if cmd == "score-model":
        ap = argparse.ArgumentParser(description="Score a model that was not part of the pooled review")
        ap.add_argument("cmd")
        ap.add_argument("--union", type=Path, required=True)
        ap.add_argument("--reviews", type=Path, nargs="+", required=True)
        ap.add_argument("--preds", type=Path, required=True)
        ap.add_argument("--model", required=True)
        ap.add_argument("--frames", type=Path, default=None)
        ap.add_argument("--iou", type=float, default=0.5)
        ap.add_argument("--remap", choices=("on", "off", "rider-only"), default="off")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--unjudged-out", type=Path, default=None)
        ap.add_argument("--unjudged-reviews", type=Path, nargs="*", default=None)
        ap.add_argument("--unjudged-union", type=Path, default=None)
        ap.add_argument("--run-name", default=None)
        ap.add_argument("--objects", type=Path, default=None,
                        help="object_frames.jsonl; supplies source (A73/dashcam) when the union row has none")
        ap.add_argument("--min-conf", type=float, default=0.0,
                        help="drop model boxes below this confidence before matching")
        ap.add_argument("--auto-mislocalized", type=float, default=None,
                        help="unmatched box with IoU >= this against any reviewed object, "
                             "or whose centre lies inside one, is FP reason mislocalized")
        a = ap.parse_args(argv)
        return cmd_score_model(
            union_path=a.union, review_paths=a.reviews, preds_path=a.preds, model=a.model, out=a.out,
            frames_path=a.frames, iou=a.iou, remap=a.remap, unjudged_out=a.unjudged_out,
            unjudged_review_paths=a.unjudged_reviews, objects_path=a.objects,
            unjudged_union_path=a.unjudged_union, run_name=a.run_name,
            min_conf=a.min_conf, auto_mislocalized=a.auto_mislocalized,
        )
    if cmd == "html-unjudged":
        ap = argparse.ArgumentParser(description="Review page for unjudged boxes from one or more runs")
        ap.add_argument("cmd")
        ap.add_argument("--unjudged", nargs="+", required=True,
                        help="NAME=path.jsonl, or a bare path whose run name is the file stem")
        ap.add_argument("--a-root", type=Path, required=True)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--page-label", default="uj_A")
        ap.add_argument("--min-conf", type=float, default=0.0,
                        help="drop unjudged boxes below this confidence")
        ap.add_argument("--auto-mislocalized", type=float, default=None,
                        help="drop boxes that overlap a context object at >= this IoU, "
                             "or whose centre lies inside one")
        a = ap.parse_args(argv)
        return cmd_html_unjudged(
            unjudged_runs=[_parse_unjudged_spec(item) for item in a.unjudged],
            a_root=a.a_root, out=a.out, page_label=a.page_label, min_conf=a.min_conf,
            auto_mislocalized=a.auto_mislocalized,
        )
    raise SystemExit("unknown subcommand %r" % (cmd,))


if __name__ == "__main__":
    raise SystemExit(main())
