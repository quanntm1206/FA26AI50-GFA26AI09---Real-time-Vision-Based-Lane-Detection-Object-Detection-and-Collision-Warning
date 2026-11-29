"""prototype_v2_alerts: README for a recorded demo: every alert_* event of the run at its clip time + the owner label of the matching onset.

  python scripts/phone/demo_readme.py --demo D:/FA26AI71_demo_v2/one120/demo1_20261004_082052_0000 --seg 20261004_082052 --t0 0 \
      --recording rec2_v2sound_Screen_Recording_20261126_123219.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loso_eval as le  # noqa: E402
import stats_s0_s12 as st  # noqa: E402

KIND = {"alert_advisory_on": "CHÚ Ý (vàng)", "alert_imminent_on": "KHẨN hiện (đỏ)", "alert_imminent_sound": "KHẨN kêu",
        "alert_imminent_off": "hết khẩn", "alert_tailgate_on": "bám đuôi"}
LABEL = {"valid": "V+Y (đúng, có nguy hiểm)", "invalid": "I (báo sai)", "neutral": "V+N / U (trung tính)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--t0", type=float, required=True, help="clip start in the original LaneTeach video (s)")
    ap.add_argument("--recording", required=True)
    a = ap.parse_args(argv)
    run = a.demo / "run"
    ev = pd.read_csv(run / "events.csv")
    m = pd.read_csv(run / "metrics.csv", usecols=["t_ns", "video_ms"]).dropna().sort_values("t_ns")
    labels = le.load_labels(st.LABELS)
    lab = labels[labels.segment.astype(str) == a.seg]
    rows = []
    for _, r in ev[ev.kind.isin(KIND) & (ev.kind != "alert_imminent_off")].iterrows():
        j = int(np.clip(np.searchsorted(m.t_ns.to_numpy(), r.t_ns), 0, len(m) - 1))
        clip_s = float(m.video_ms.iloc[j]) / 1000.0
        orig = a.t0 + clip_s
        k = lab[(lab.t_s - orig).abs() <= 1.5]
        lb = LABEL.get(k.iloc[(k.t_s - orig).abs().argmin()]["kind"], "?") if len(k) else "chưa gán"
        det = dict(x.split("=", 1) for x in str(r.detail).split() if "=" in x)
        ttc = det.get("ttc_s", "")
        rows.append(f"| {clip_s:6.1f} | {KIND[r.kind]} | {float(ttc):.1f} |" if ttc else f"| {clip_s:6.1f} | {KIND[r.kind]} | |")
        rows[-1] += f" {lb} |"
    hj = (run / "headless.json").read_text(encoding="utf-8")
    txt = f"""# Demo prototype v2: cảnh báo 2 tầng có âm thanh (A73, 2026-11-26)

**File quay:** `{a.recording}` (Samsung Screen recorder, âm thanh media). Clip nguồn `clip.mp4` = `LaneTeach_{a.seg}.mp4` từ giây {a.t0:.0f}, dài 120 s,
phát lại theo thời gian thực trong app AdasTest (build đo của amendment 74, lane trên HTP) với `demo=1`.

- **Stack:** mặc định của app (D-d, lane student, v2m, ekf_h, on40, geo_hold, S12), luật cảnh báo không đổi.
- **Âm** (protocol `prototype_v2_alerts` + addendum_b):
  - Tiếng "ting" khi bắt đầu CHÚ Ý (TTC ≤ 2.7 s), tối đa 1 lần / 3 s.
  - Chuỗi bíp ~0.7 s khi KHẨN (TTC ≤ 1.5 s) giữ ≥ 0.5 s và xe > 15 km/h, tối đa 1 lần / 3 s. Còn lại chỉ nháy đỏ.
- Phát qua luồng media (`alert_stream=media`) để trình quay màn hình thu được; app thật dùng luồng ALARM.

**Lưu ý:**
- Đây là **demo đã chọn lọc**: cửa sổ được `scripts/phone/pick_demo_windows.py` chọn theo nhãn bro đã gán (`picks.csv`). Không phải số liệu đo.
- Phát lại theo thời gian thực nên mỗi lần chạy có thể lệch vài cảnh báo.
- FPS khi quay màn hình thấp hơn lượt đo 74 (xem `run/metrics.csv`).
- Mức khẩn chưa đạt gate amendment 64.
- Bản quay trước (`../rec1_v1sound_*.mp4`) dùng âm cũ: 3 chuỗi bíp, chữ "PHANH!". Sau khi owner thấy quá gắt thì đổi sang âm hiện tại.

## Các cảnh báo trong lượt quay
Cột thời gian là thời gian trong clip (s). Mốc 0 của bản quay màn hình sớm hơn vài giây vì có thời gian khởi động app.
Nhãn là nhãn owner gán trên lượt chạy gốc của amendment 74, khớp trong ±1.5 s.

| t clip (s) | cảnh báo | TTC (s) | nhãn owner |
|---|---|---|---|
""" + "\n".join(rows) + f"""

## File
- `clip.mp4`, `gps.csv`: đầu vào (GPS dịch mốc theo clip, có lat/lon cho S12).
- `run/`: log của lượt quay (`events.csv` có các dòng `alert_*`, `tracks.csv`, `metrics.csv`, `headless.json`).

headless.json: `{hj[:400].replace(chr(10), ' ')}...`
"""
    (a.demo.parent / "README.md").write_text(txt, encoding="utf-8")
    print(f"{len(rows)} alert rows -> {a.demo.parent / 'README.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
