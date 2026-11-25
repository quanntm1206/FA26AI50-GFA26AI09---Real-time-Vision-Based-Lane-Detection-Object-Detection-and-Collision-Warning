"""amendment 64: blind tier-label page (imminent / advisory / unsure) for the valid-threat onsets.

  python scripts/phone/tier_label_page.py \
      --src E:/week_runs/label_dev4/labels_owner_dev4.csv --src E:/week_runs/label_t11/label_F.csv \
      --src E:/week_runs/label_a59/labels.csv --out E:/week_runs/label_tier [--retest]

Rows = label == valid and threat_developed == y (strip / lower) of the union of the sources, deduplicated by onset_id (first source wins).
Writes <out>/clips/<onset_id>.mp4, labels.csv, sample20.csv, label.html, README.md (and with --retest label_retest.html + labels_retest.csv
for the 20 % sample in another order). The page shows no earlier label, no system level and no segment name.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

SHUFFLE_SEED = 64
SAMPLE_SEED = 17
RETEST_SEED = 640
SAMPLE_FRACTION = 0.2
TIERS = ("imminent", "advisory", "unsure")
COLS = ["onset_id", "segment", "t_s", "clip", "tier", "note"]
KEY_PREFIX = "tier64_"
CLIP_PRE_S = 5.0     # label clips start 5 s before the onset (README of the label folders: [t - 5 s, t + 5 s])


# ------------------------------------------------------------------ rows
def read_rows(sources: list[Path]) -> list[dict]:
    """Valid-threat rows of the sources, deduplicated by onset_id (first source wins)."""
    rows: list[dict] = []
    seen: set[str] = set()
    for src in sources:
        src = Path(src)
        with src.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("label") or "").strip().lower() != "valid":
                    continue
                if (r.get("threat_developed") or "").strip().lower() != "y":
                    continue
                seg = (r.get("segment") or "").strip()
                t_s = (r.get("t_s") or "").strip()
                oid = (r.get("onset_id") or "").strip()
                if not oid:
                    oid = f"{seg}_{int(round(float(t_s) * 1000)):07d}"
                if oid in seen:
                    continue
                seen.add(oid)
                clip = (r.get("clip") or "").strip() or f"clips/{oid}.mp4"
                rows.append({"onset_id": oid, "segment": seg, "t_s": t_s, "clip_src": src.parent / clip})
    return rows


def copy_clips(rows: list[dict], out: Path) -> list[str]:
    """Copy every clip to <out>/clips/<onset_id>.mp4 (skip when the same size exists); returns the ids of missing clips."""
    (out / "clips").mkdir(parents=True, exist_ok=True)
    missing = []
    for r in rows:
        r["clip"] = f"clips/{r['onset_id']}.mp4"
        src, dst = Path(r["clip_src"]), out / r["clip"]
        if not src.is_file():
            r["clip_missing"] = 1
            missing.append(r["onset_id"])
            continue
        r["clip_missing"] = 0
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return missing


def shuffled(rows: list[dict], seed: int) -> list[dict]:
    base = sorted(rows, key=lambda r: r["onset_id"])
    perm = np.random.default_rng(seed).permutation(len(base))
    return [base[i] for i in perm]


def sample_ids(rows: list[dict]) -> list[str]:
    base = sorted(r["onset_id"] for r in rows)
    k = round(SAMPLE_FRACTION * len(base))
    pick = np.random.default_rng(SAMPLE_SEED).choice(len(base), size=k, replace=False) if k else []
    return sorted(base[int(i)] for i in pick)


def has_tier(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8-sig") as f:
        return any((r.get("tier") or "").strip() for r in csv.DictReader(f))


def write_labels(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([r["onset_id"], r["segment"], r["t_s"], r["clip"], "", ""])


# ------------------------------------------------------------------ page
PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e2dc;--acc:#2f6fdb;--ok:#1f8a4c;--bad:#c2372d;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--panel:#1d1d1b;--ink:#ecece8;--mute:#9a9a93;--line:#2e2e2b;--acc:#6b9bff;--ok:#4cc27e;--bad:#ff6b5e;--warn:#e0a640}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{display:grid;grid-template-columns:200px 1fr;height:100vh}
aside{border-right:1px solid var(--line);overflow:auto;background:var(--panel)}
aside h1{font-size:13px;margin:0;padding:12px 14px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel)}
.bar{height:4px;background:var(--line);margin:0 14px 10px}.bar i{display:block;height:100%;background:var(--acc);width:0}
.item{display:flex;gap:8px;align-items:center;padding:6px 14px;cursor:pointer;border-left:3px solid transparent;font-variant-numeric:tabular-nums}
.item:hover{background:var(--bg)}.item.cur{border-left-color:var(--acc);background:var(--bg)}
.dot{width:9px;height:9px;border-radius:50%;background:var(--line);flex:none}
.dot.imminent{background:var(--bad)}.dot.advisory{background:var(--ok)}.dot.unsure{background:var(--warn)}
main{display:flex;flex-direction:column;padding:16px 20px;gap:12px;overflow:auto}
video{width:100%;max-height:58vh;background:#000;border-radius:6px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:7px 12px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:6px;cursor:pointer}
button:hover{border-color:var(--acc)}button:focus-visible,textarea:focus-visible,input:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.opt{display:flex;gap:6px;align-items:center;padding:7px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);cursor:pointer}
.opt.on{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc)}
textarea{flex:1;min-width:240px;font:inherit;padding:7px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);resize:vertical;min-height:38px}
.lab{width:90px;color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.meta{color:var(--mute);font-variant-numeric:tabular-nums}
.help{color:var(--mute);font-size:13px;border:1px solid var(--line);border-radius:6px;padding:10px 12px;background:var(--panel)}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font:12px ui-monospace,monospace}
.tag{font-size:11px;padding:1px 6px;border-radius:10px;border:1px solid var(--warn);color:var(--warn)}
@media (max-width:760px){.wrap{grid-template-columns:1fr;height:auto}aside{max-height:30vh}}
</style></head><body>
<div class="wrap">
<aside><h1>Mức cảnh báo · <span id="cnt"></span></h1><div class="bar"><i id="prog"></i></div><div id="list"></div></aside>
<main>
  <div class="help">Xem clip (cảnh báo xảy ra ở mốc đã chọn) rồi chọn mức:<br>
    <b>imminent</b> = nếu tài xế không phản ứng trong ~2 s sau cảnh báo thì sẽ va chạm hoặc phải phanh gấp / đánh lái gấp.<br>
    <b>advisory</b> = đáng chú ý nhưng còn thời gian và khoảng trống.<br>
    <b>unsure</b> = không quyết định được.</div>
  <div class="row"><strong id="title"></strong><span class="meta" id="meta"></span><span id="mt"></span></div>
  <video id="v" controls muted playsinline autoplay loop></video>
  <div class="row"><span class="lab">Tốc độ</span>
    <button data-rate="0.5">0.5×</button><button data-rate="1">1×</button>
    <button id="rw">⏮ Tới cảnh báo <kbd>R</kbd></button><span class="meta" id="ont"></span></div>
  <div class="row"><span class="lab">Mức</span>
    <label class="opt" data-t="imminent"><input type="radio" name="tier" value="imminent"> imminent <kbd>1</kbd></label>
    <label class="opt" data-t="advisory"><input type="radio" name="tier" value="advisory"> advisory <kbd>2</kbd></label>
    <label class="opt" data-t="unsure"><input type="radio" name="tier" value="unsure"> unsure <kbd>3</kbd></label>
    <button id="clr">Bỏ chọn</button></div>
  <div class="row"><span class="lab">Note</span><textarea id="note" placeholder="ghi chú (tuỳ chọn)"></textarea></div>
  <div class="row"><button id="prev">← Trước</button><button id="next">Tiếp →</button>
    <span style="flex:1"></span><button id="exp">Xuất __EXPORT__</button></div>
  <div class="help">Phím: <kbd>1</kbd> imminent, <kbd>2</kbd> advisory, <kbd>3</kbd> unsure, <kbd>←</kbd>/<kbd>→</kbd> chuyển clip,
    <kbd>Space</kbd> phát/dừng. Câu trả lời tự lưu trong trình duyệt; bấm "Xuất" để lưu file.</div>
</main></div>
<script>
const DATA = __DATA__, KEY = "__KEY__", EXPORT = "__EXPORT__", COLS = __COLS__;
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
DATA.forEach(d => { st[d.id] = Object.assign({tier: "", note: ""}, st[d.id] || {}); });
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
let i = 0; const $ = s => document.querySelector(s), v = $("#v");
function list() {
  $("#list").innerHTML = DATA.map((d, k) => `<div class="item ${k===i?'cur':''}" data-k="${k}"><span class="dot ${st[d.id].tier}"></span>#${k+1}</div>`).join("");
  const done = DATA.filter(d => st[d.id].tier).length;
  $("#cnt").textContent = `${done}/${DATA.length}`; $("#prog").style.width = (100*done/DATA.length) + "%";
}
function show(k) {
  i = Math.max(0, Math.min(DATA.length-1, k)); const d = DATA[i], s = st[d.id];
  v.src = d.clip; v.playbackRate = v.playbackRate || 1; v.play().catch(() => {});
  $("#title").textContent = `Clip ${i+1} / ${DATA.length}`; $("#meta").textContent = `${DATA.filter(x => st[x.id].tier).length} đã gán`;
  $("#mt").innerHTML = d.missing ? '<span class="tag">thiếu clip</span>' : '';
  document.querySelectorAll(".opt").forEach(o => { const on = o.dataset.t === s.tier; o.classList.toggle("on", on); o.querySelector("input").checked = on; });
  $("#note").value = s.note || ""; list();
  document.querySelector(".item.cur")?.scrollIntoView({block: "nearest"});
}
function setTier(val) { st[DATA[i].id].tier = val; save(); show(i); }
document.querySelectorAll(".opt").forEach(o => o.querySelector("input").onchange = () => setTier(o.dataset.t));
$("#clr").onclick = () => setTier("");
document.querySelectorAll("[data-rate]").forEach(b => b.onclick = () => { v.playbackRate = +b.dataset.rate; });
$("#note").oninput = e => { st[DATA[i].id].note = e.target.value; save(); };
$("#prev").onclick = () => show(i-1); $("#next").onclick = () => show(i+1);
$("#list").onclick = e => { const it = e.target.closest(".item"); if (it) show(+it.dataset.k); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setTier("imminent"); else if (e.key === "2") setTier("advisory"); else if (e.key === "3") setTier("unsure");
  else if (e.key === "ArrowRight") show(i+1); else if (e.key === "ArrowLeft") show(i-1);
  else if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
  else if (e.key === "r" || e.key === "R") toOnset();
});
function toOnset() { v.currentTime = Math.max(0, DATA[i].on - 0.5); v.play().catch(() => {}); }
$("#rw").onclick = toOnset;
v.addEventListener("timeupdate", () => { const dt = v.currentTime - DATA[i].on;
  $("#ont").textContent = `cảnh báo lúc ${DATA[i].on.toFixed(1)} s · ` + (dt < 0 ? `còn ${(-dt).toFixed(1)} s` : `đã qua ${dt.toFixed(1)} s`); });
$("#exp").onclick = () => {
  const q = x => /[",\n]/.test(x) ? '"' + String(x).replace(/"/g, '""') + '"' : x;
  const out = [COLS.join(",")].concat(DATA.map(d => { const s = st[d.id];
    return COLS.map(c => q(c === "tier" ? s.tier : c === "note" ? s.note : (d.row[c] ?? ""))).join(","); }));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([out.join("\n") + "\n"], {type: "text/csv"}));
  a.download = EXPORT; a.click();
};
show(0);
</script></body></html>
"""


def build_page(rows: list[dict], page_name: str, export_name: str, title: str) -> str:
    # clips are [t - 5 s, t + 5 s] (cut at the video start -> they start at 0): the onset is min(5, t_s) s into the clip
    data = [{"id": r["onset_id"], "clip": r["clip"], "missing": bool(r.get("clip_missing")),
             "on": round(min(CLIP_PRE_S, float(r["t_s"])), 3),
             "row": {"onset_id": r["onset_id"], "segment": r["segment"], "t_s": r["t_s"], "clip": r["clip"]}} for r in rows]
    js = lambda o: json.dumps(o, ensure_ascii=False).replace("</", "<\\/")
    return (PAGE.replace("__TITLE__", title).replace("__EXPORT__", export_name).replace("__KEY__", KEY_PREFIX + page_name)
            .replace("__COLS__", js(COLS)).replace("__DATA__", js(data)))


README = """# Gán mức cảnh báo (amendment 64)

Mỗi clip là một cảnh báo FCW đã được gán "valid, threat developed = y". Việc cần làm: gán mức cho từng clip.

## Cách gán

1. Mở `label.html` bằng trình duyệt, từ chính thư mục này (video nằm trong `clips/`, đường dẫn tương đối).
2. Xem clip (tự lặp; nút 0.5× / 1× đổi tốc độ). Chọn một mức (phím 1 / 2 / 3), ghi chú nếu cần.
3. Câu trả lời tự lưu trong trình duyệt (localStorage, khoá `tier64_label.html`). Bấm "Xuất labels.csv" để lưu file, rồi chép đè `labels.csv` trong thư mục này.
4. Trang không hiện nhãn cũ, mức hệ thống hay tên đoạn video. Chỉ một người gán để đồng nhất.

## Định nghĩa

- **imminent**: nếu tài xế không phản ứng trong ~2 s sau cảnh báo thì sẽ va chạm hoặc phải phanh gấp / đánh lái gấp.
- **advisory**: đáng chú ý nhưng còn thời gian và khoảng trống.
- **unsure**: không quyết định được (loại khỏi kappa).

## Gán lại (test-retest)

`sample20.csv` liệt kê 20 % clip (seed 17). Chạy lại với `--retest` để tạo `label_retest.html` và `labels_retest.csv`
(chỉ các clip mẫu, thứ tự khác, khoá localStorage riêng `tier64_label_retest.html`, xuất file `labels_retest.csv`).
Gán lại trong một phiên riêng, cách phiên đầu ít nhất 1 giờ, không xem lại câu trả lời cũ.
Sau đó tính kappa: `tier_eval.py --tiers labels.csv --retest labels_retest.csv ...`.

`labels.csv` đã có mức nào thì `tier_label_page.py` từ chối ghi đè (thoát mã 1).
"""


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--src", type=Path, action="append", required=True, help="label csv (repeatable, first wins on duplicate onset_id)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--retest", action="store_true", help="also write label_retest.html + labels_retest.csv for the 20 %% sample")
    a = ap.parse_args(argv)

    out = a.out
    labels_csv, retest_csv = out / "labels.csv", out / "labels_retest.csv"
    for p in (labels_csv, retest_csv if a.retest else None):
        if p is not None and has_tier(p):
            print(f"refusing to overwrite {p}: it already has tiers filled")
            return 1

    rows = read_rows(a.src)
    out.mkdir(parents=True, exist_ok=True)
    missing = copy_clips(rows, out)
    if missing:
        print(f"missing clips ({len(missing)}), rows kept with clip_missing=1:")
        for oid in missing:
            print(f"  {oid}")

    ordered = shuffled(rows, SHUFFLE_SEED)
    ids = sample_ids(rows)
    write_labels(labels_csv, ordered)
    (out / "sample20.csv").write_text("onset_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
    (out / "label.html").write_text(build_page(ordered, "label.html", "labels.csv", "Mức cảnh báo FCW"), encoding="utf-8")
    if a.retest:
        by_id = {r["onset_id"]: r for r in rows}
        sample_rows = [by_id[i] for i in ids]
        re_ordered = shuffled(sample_rows, RETEST_SEED)
        write_labels(retest_csv, re_ordered)
        (out / "label_retest.html").write_text(
            build_page(re_ordered, "label_retest.html", "labels_retest.csv", "Mức cảnh báo FCW (gán lại)"), encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    print(f"rows {len(rows)}, sample20 {len(ids)}, missing clips {len(missing)}, out {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
