"""W1 / D5 step 5: blind human check of the agent verdicts. Samples N tiles (one per frame, distinct frames, seed 17) from
sheets_v1/index.json, renders each crop exactly as on the agent sheets (candidate red, already-judged boxes thin green, proposed
label + conf shown, agent verdict NOT shown) into one self-contained offline HTML page (EgoBlur-anonymised images, internal use).
The page keeps answers in localStorage and exports d5_blind_v1.json {tile: verdict}. Score with agreement.py.
  python blind_page.py --out D:/FA26AI71_d4/d5/blind_v1 [--n 100]"""
import argparse, base64, io, json, os, random
from pathlib import Path

from PIL import Image, ImageDraw

D = Path(r"D:\FA26AI71_d4") if os.name == "nt" else Path("/mnt/d/FA26AI71_d4")
IMG = Path(r"F:\d4\anon_h_v2\images")
SEVEN = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle"]
TILE = 360


def crop(ff, xyxy, judged):
    im = Image.open(IMG / ff).convert("RGB"); W, H = im.size
    x0, y0, x1, y1 = xyxy; side = max(160.0, 2.5 * max(x1 - x0, y1 - y0)); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    L, T = int(max(0, min(W - side, cx - side / 2))), int(max(0, min(H - side, cy - side / 2)))
    c = im.crop((L, T, int(L + side), int(T + side))).resize((TILE, TILE)); s = TILE / side; d = ImageDraw.Draw(c)
    for b in judged:
        d.rectangle([(b[0] - L) * s, (b[1] - T) * s, (b[2] - L) * s, (b[3] - T) * s], outline=(0, 200, 0), width=1)
    d.rectangle([(x0 - L) * s, (y0 - T) * s, (x1 - L) * s, (y1 - T) * s], outline="red", width=2)
    buf = io.BytesIO(); c.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=D / "d5/sheets_v1/index.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    index = json.loads(a.index.read_text(encoding="utf-8"))
    judged = {}
    for p in [Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1\eval_union.jsonl")] + \
             [D / f"eval_7c_{f}/merged_gt3c/union.jsonl" for f in "AB"]:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            judged.setdefault(r["frame_file"], []).extend(c.get("rep_xyxy") or c["xyxy"] for c in r["clusters"])
    by_frame = {}
    for tid in sorted(index):
        by_frame.setdefault(index[tid]["frame_file"], []).append(tid)
    rng = random.Random(a.seed)
    frames = sorted(by_frame); rng.shuffle(frames)
    sample = [rng.choice(by_frame[ff]) for ff in frames[:a.n]]
    opts = ["correct"] + ["wrong_class:" + c for c in SEVEN] + ["false_positive", "duplicate"]
    cards = []
    for i, tid in enumerate(sample):
        t = index[tid]
        sel = "".join(f'<option value="{o}">{o}</option>' for o in [""] + opts)
        cards.append(f'<div class="card"><div class="hd">#{i + 1:03d} &middot; {tid} &middot; proposed <b>{t["label"]}</b> '
                     f'conf {t["max_conf"]:.2f}</div><img src="data:image/jpeg;base64,{crop(t["frame_file"], t["xyxy"], judged.get(t["frame_file"], []))}">'
                     f'<select data-t="{tid}">{sel}</select></div>')
    html = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D5 blind check</title><style>
:root{{--bg:#fafafa;--fg:#111;--card:#fff;--line:#ddd}}
@media (prefers-color-scheme: dark){{:root{{--bg:#151515;--fg:#eee;--card:#222;--line:#444}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0 16px}}
.grid{{display:flex;flex-wrap:wrap;gap:12px}} .card{{background:var(--card);border:1px solid var(--line);padding:6px;width:{TILE}px}}
.card img{{width:100%;display:block}} .card select{{width:100%;margin-top:4px;font-size:14px}} .hd{{font-size:12px;margin-bottom:4px}}
.bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;display:flex;gap:12px;align-items:center;z-index:1}}
</style></head><body>
<h2>D5 blind check &mdash; {len(sample)} candidate boxes</h2>
<p>Box đỏ = box model đề xuất (nhãn ghi ở trên). Box xanh mảnh = vật đã được duyệt trước đó. Chọn cho box đỏ:
<b>correct</b> (đúng vật, đúng lớp) &middot; <b>wrong_class:X</b> (là vật thật nhưng lớp X; người trên xe máy = rider, xe máy = motorcycle)
&middot; <b>false_positive</b> (không phải vật 7 lớp) &middot; <b>duplicate</b> (trùng vật đã có box xanh). Ảnh mờ quá thì chọn theo phán đoán tốt nhất.</p>
<div class="bar"><span id="n"></span><button id="ex">Export d5_blind_v1.json</button></div>
<div class="grid">{''.join(cards)}</div>
<script>
const K='d5_blind_v1';let st={{}};try{{st=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
const sels=[...document.querySelectorAll('select')];
function upd(){{document.getElementById('n').textContent=Object.values(st).filter(Boolean).length+' / '+sels.length+' done'}}
sels.forEach(s=>{{s.value=st[s.dataset.t]||'';s.onchange=()=>{{st[s.dataset.t]=s.value;try{{localStorage.setItem(K,JSON.stringify(st))}}catch(e){{}};upd()}}}});upd();
document.getElementById('ex').onclick=()=>{{const b=new Blob([JSON.stringify({{schema:'d5-blind-v1',answers:st}},null,1)],{{type:'application/json'}});
const u=URL.createObjectURL(b);const l=document.createElement('a');l.href=u;l.download='d5_blind_v1.json';l.click()}};
</script></body></html>"""
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "d5_blind_v1.html").write_text(html, encoding="utf-8")
    (a.out / "sample.json").write_text(json.dumps({"seed": a.seed, "n": len(sample), "tiles": sample}, indent=1), encoding="utf-8")
    print(json.dumps({"tiles": len(sample), "frames": len({index[t]['frame_file'] for t in sample}), "out": str(a.out)}))


if __name__ == "__main__":
    main()
