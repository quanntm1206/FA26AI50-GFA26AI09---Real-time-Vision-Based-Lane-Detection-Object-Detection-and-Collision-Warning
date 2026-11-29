"""W1 / D5 step 2: review sheets for the agent (Claude) — one tile per candidate cluster, 24 tiles per sheet (6 x 4).
Each tile: crop of the EgoBlur-anonymised frame around the candidate (box + 1.5x context, min 160 px), candidate box in red,
already-judged boxes of the same frame in thin green (context), tile id "S###-T##" + proposed label + max conf + support.
Writes sheets/S###.png and sheets/index.json (tile id -> frame, cluster index, box, proposed label) for the verdict file.
  python w1_sheets.py --cand D:/FA26AI71_d4/d5/candidates_v1.jsonl --out D:/FA26AI71_d4/d5/sheets_v1 [--min-conf 0.15] [--judged-root D:/FA26AI71_d4/d5/gt4]"""
import argparse, json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMG = Path(r"F:\d4\anon_h_v2\images")
TILE, COLS, ROWS = 300, 6, 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-conf", type=float, default=0.15)
    ap.add_argument("--judged-root", type=Path, help="dir with <fold>/union.jsonl, drawn as judged boxes too")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    judged = {}   # frame -> boxes already reviewed (any verdict), drawn thin green for context
    for p in [Path(r"E:\FA26AI71_Quan\artifacts\lane\a73_drive_20261004\eval_review_v1\eval_union.jsonl")] + \
             [Path(rf"D:\FA26AI71_d4\eval_7c_{f}\merged_gt3c\union.jsonl") for f in "AB"] + \
             ([a.judged_root / f / "union.jsonl" for f in "AB"] if a.judged_root else []):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            judged.setdefault(r["frame_file"], []).extend(c.get("rep_xyxy") or c["xyxy"] for c in r["clusters"])
    items = []
    for line in open(a.cand, encoding="utf-8"):
        r = json.loads(line)
        for k, c in enumerate(r["clusters"]):
            if c["max_conf"] >= a.min_conf:
                items.append((r["frame_file"], k, c))
    index, per = {}, COLS * ROWS
    for s in range(0, len(items), per):
        sheet = Image.new("RGB", (COLS * TILE, ROWS * (TILE + 22)), "white"); d = ImageDraw.Draw(sheet)
        sid = f"S{s // per:03d}"
        cache = {}
        for t, (ff, k, c) in enumerate(items[s:s + per]):
            if ff not in cache:
                cache = {ff: Image.open(IMG / ff).convert("RGB")}
            im = cache[ff]; W, H = im.size
            x0, y0, x1, y1 = c["xyxy"]; cw, ch = x1 - x0, y1 - y0
            side = max(160.0, 2.5 * max(cw, ch)); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            L, T = int(max(0, min(W - side, cx - side / 2))), int(max(0, min(H - side, cy - side / 2)))
            crop = im.crop((L, T, int(L + side), int(T + side))).resize((TILE, TILE))
            sc = TILE / side; cd = ImageDraw.Draw(crop)
            for b in judged.get(ff, []):
                cd.rectangle([(b[0] - L) * sc, (b[1] - T) * sc, (b[2] - L) * sc, (b[3] - T) * sc], outline=(0, 200, 0), width=1)
            cd.rectangle([(x0 - L) * sc, (y0 - T) * sc, (x1 - L) * sc, (y1 - T) * sc], outline="red", width=2)
            col, row = t % COLS, t // COLS
            sheet.paste(crop, (col * TILE, row * (TILE + 22) + 22))
            tid = f"{sid}-T{t:02d}"
            d.text((col * TILE + 3, row * (TILE + 22) + 3),
                   f"T{t:02d} {c['label']} {c['max_conf']:.2f} s{c['support']} h{int(ch)}", fill="black", font=font)
            index[tid] = {"frame_file": ff, "cluster": k, "xyxy": c["xyxy"], "label": c["label"],
                          "max_conf": c["max_conf"], "support": c["support"]}
        sheet.save(a.out / f"{sid}.png")
    (a.out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(json.dumps({"tiles": len(index), "sheets": (len(items) + per - 1) // per, "out": str(a.out)}))


if __name__ == "__main__":
    main()
