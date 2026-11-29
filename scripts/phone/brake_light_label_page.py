"""amendment 69d: ~150 A73 lead crops for the owner to label brake light on / off / unclear (TEST set only, never trained on).

Sampling (deterministic, numpy rng 69): lead rows (is_lead == 1) of the 11 test runs with range 5-30 m, half at warning onsets (lead level
0 -> >= 1), half random; balanced car-like (car / truck / bus / van) vs two-wheeler (motorcycle / bicycle / rider) when available.
Crop = the box + 25 % margin from LaneTeach_<segment>.mp4 at video_ms (frame within 40 ms), saved 160 px. Page: one card per crop,
radio on / off / unclear, progress in localStorage (key brake69_<page>), button exports labels_brake.csv (crop_id, label).

  python scripts/phone/brake_light_label_page.py --runs E:/week_runs/tier2/T --video-root E:/A73_raw/drive_20261004/raw/Movies/LaneTeach \
      --out E:/week_runs/label_brake --n 150
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAR = {"car", "truck", "bus", "van"}
TWO = {"motorcycle", "bicycle", "rider", "motor", "bike"}
SEG_RE = re.compile(r"\d{8}_\d{6}")
MARGIN = 1.25
OUT_PX = 160


def onset_rows(lead: pd.DataFrame) -> pd.DataFrame:
    lead = lead.sort_values(["video_ms", "level"], ascending=[True, False]).drop_duplicates("video_ms")
    prev = lead["level"].shift(1).fillna(0)
    return lead[(prev == 0) & (lead["level"] >= 1)]


def sample(runs: Path, n: int, rng: np.random.Generator) -> pd.DataFrame:
    pool_on, pool_rand = [], []
    for run in sorted(p for p in runs.iterdir() if (p / "tracks.csv").is_file()):
        m = SEG_RE.search(run.name)
        if not m:
            continue
        tr = pd.read_csv(run / "tracks.csv", usecols=["video_ms", "track_id", "cls", "x1", "y1", "x2", "y2", "range_m", "level", "is_lead"])
        lead = tr[(tr.is_lead == 1) & tr.range_m.between(5, 30)].copy()
        lead["segment"] = m.group(0)
        lead["group"] = np.where(lead.cls.isin(TWO), "two_wheeler", np.where(lead.cls.isin(CAR), "car", "other"))
        lead = lead[lead.group != "other"]
        pool_on.append(onset_rows(lead))
        pool_rand.append(lead)
    on, rnd = pd.concat(pool_on), pd.concat(pool_rand)
    picks = []
    for src, k in ((on, n // 2), (rnd, n - n // 2)):
        for g, kk in (("car", k // 2), ("two_wheeler", k - k // 2)):
            sub = src[src.group == g]
            if len(sub):
                picks.append(sub.iloc[rng.choice(len(sub), size=min(kk, len(sub)), replace=False)].assign(source="onset" if src is on else "random"))
    out = pd.concat(picks).drop_duplicates(["segment", "video_ms", "track_id"]).reset_index(drop=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    out["crop_id"] = [f"bl{i:03d}" for i in range(len(out))]
    return out


def cut(video: Path, rows: pd.DataFrame, out_dir: Path) -> list[bool]:
    cap = cv2.VideoCapture(str(video))
    ok = []
    for r in rows.sort_values("video_ms").itertuples():
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, r.video_ms - 200.0))
        frame, best = None, 1e9
        for _ in range(12):
            g, img = cap.read()
            if not g:
                break
            d = abs(cap.get(cv2.CAP_PROP_POS_MSEC) - r.video_ms)
            if d < best:
                best, frame = d, img
        if frame is None or best > 40:
            ok.append(False)
            continue
        h, w = frame.shape[:2]
        cxx, cyy, bw, bh = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, (r.x2 - r.x1) * MARGIN, (r.y2 - r.y1) * MARGIN
        x1, y1, x2, y2 = int(max(0, cxx - bw / 2)), int(max(0, cyy - bh / 2)), int(min(w, cxx + bw / 2)), int(min(h, cyy + bh / 2))
        if x2 - x1 < 8 or y2 - y1 < 8:
            ok.append(False)
            continue
        crop = frame[y1:y2, x1:x2]
        s = OUT_PX / max(crop.shape[:2])
        cv2.imwrite(str(out_dir / f"{r.crop_id}.jpg"), cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s))))
        ok.append(True)
    cap.release()
    return ok


PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Gán đèn phanh (amendment 69d)</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.c{background:#222;border-radius:8px;padding:8px}.c img{width:100%;image-rendering:pixelated;border-radius:4px;background:#000}.c.done{outline:2px solid #3a3}
label{margin-right:8px}button{font-size:16px;padding:8px 14px}.top{position:sticky;top:0;background:#111;padding:8px 0;z-index:2}</style></head><body>
<div class="top"><b>Đèn phanh xe phía trước</b>: chọn <b>bật</b> nếu đèn phanh (đèn đỏ đuôi xe sáng lên do phanh) đang sáng, <b>tắt</b> nếu không,
<b>không rõ</b> nếu không thấy đuôi xe / quá mờ / ngược sáng. Chỉ để KIỂM TRA model, không dùng để train.
<span id="p"></span> <button onclick="exp()">Xuất labels_brake.csv</button></div><div class="g" id="g"></div>
<script>const D=__DATA__;const K='brake69_'+location.pathname.split('/').pop();let S={};try{S=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(S))}catch(e){}prog()}
function prog(){document.getElementById('p').textContent=Object.keys(S).length+'/'+D.length+' đã gán';
for(const d of D){const c=document.getElementById('c_'+d);if(c)c.classList.toggle('done',!!S[d])}}
const g=document.getElementById('g');for(const d of D){const c=document.createElement('div');c.className='c';c.id='c_'+d;
c.innerHTML=`<img src="crops/${d}.jpg"><div>${d}</div>`+['on','off','unclear'].map(v=>`<label><input type="radio" name="${d}" value="${v}" ${S[d]===v?'checked':''}>${{on:'bật',off:'tắt',unclear:'không rõ'}[v]}</label>`).join('');
c.addEventListener('change',e=>{S[d]=e.target.value;save()});g.appendChild(c)}prog();
function exp(){const rows=['crop_id,label'].concat(D.map(d=>d+','+(S[d]||'')));const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([rows.join('\\n')+'\\n'],{type:'text/csv'}));a.download='labels_brake.csv';a.click()}</script></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args(argv)
    (a.out / "crops").mkdir(parents=True, exist_ok=True)
    rows = sample(a.runs, a.n, np.random.default_rng(69))
    keep = []
    for seg, g in rows.groupby("segment"):
        ok = cut(a.video_root / f"LaneTeach_{seg}.mp4", g, a.out / "crops")
        keep += list(g.sort_values("video_ms")["crop_id"][ok])
    rows = rows[rows.crop_id.isin(keep)]
    rows[["crop_id", "segment", "video_ms", "track_id", "cls", "group", "range_m", "source"]].to_csv(a.out / "crops_index.csv", index=False)
    ids = sorted(rows.crop_id)
    (a.out / "label.html").write_text(PAGE.replace("__DATA__", json.dumps(ids)), encoding="utf-8")
    (a.out / "README.md").write_text("Mở label.html bằng trình duyệt (cùng thư mục với crops/), gán bật / tắt / không rõ, bấm Xuất labels_brake.csv "
                                     "rồi lưu file vào thư mục này. Chỉ dùng để kiểm tra model đèn phanh (amendment 69d).\n", encoding="utf-8")
    print(json.dumps({"crops": len(ids), "by_group": rows.group.value_counts().to_dict(), "by_source": rows.source.value_counts().to_dict()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
