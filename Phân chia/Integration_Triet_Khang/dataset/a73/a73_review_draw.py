"""Add hand-drawn boxes to an existing A73 review page (HTML produced by a73_eval_review.py html / html-proposals).

  python a73_review_draw.py --html a73_eval_review_pmissed.html --out a73_eval_review_pmissed_draw.html

Each card gets a "Vẽ box" toggle. While it is on, drag on the image to draw a box (original-image pixel coordinates via
the SVG viewBox), pick its BDD class, delete it with ×. Drawn boxes autosave under `<STORAGE_KEY>-drawn` (the page's own
autosave key is untouched, so earlier progress in the same browser is kept) and are exported in the same JSON as
`items[frame_file].drawn = [{"xyxy": [x1, y1, x2, y2], "label": "<class>", "van": bool}]` (van = 9-16 seat tick,
same convention as the predicted boxes). Reset also clears drawn boxes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

MARKER = "<!-- a73-review-draw v1 -->"
BDD_10 = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]

_CSS = """
.draw-btn{margin:.3rem 0;padding:.25rem .6rem;cursor:pointer;background:#333;color:#eee;border:1px solid #777;border-radius:4px}
.draw-btn.on{background:#0a7;border-color:#0f9;color:#000;font-weight:600}
.viewer.drawing{cursor:crosshair}
.viewer.drawing .overlay{pointer-events:auto}
.drawn-list{margin:.3rem 0}
.drawn-row{display:flex;gap:.35rem;align-items:center;font-size:.9rem;margin:.2rem 0;padding:.15rem .3rem;background:#1f2a1f;border-radius:4px}
.drawn-row select{font-size:13px}
.drawn-row button{cursor:pointer}
rect.drawn{fill:rgba(0,255,150,.12);stroke:#00ff96;stroke-width:3;stroke-dasharray:none}
rect.context{vector-effect:non-scaling-stroke;stroke:#ffffff;stroke-width:3;stroke-dasharray:10 5;fill:rgba(255,255,255,.06);filter:drop-shadow(0 0 2px #000) drop-shadow(0 0 1px #000)}
.viewer.hide-context rect.context{display:none}
.ctx-btn{margin:.3rem 0 .3rem .4rem;padding:.25rem .6rem;cursor:pointer;background:#333;color:#eee;border:1px solid #777;border-radius:4px}
rect.drawn-tmp{fill:none;stroke:#00ff96;stroke-width:2;stroke-dasharray:8 4}
"""

_JS = r"""
(function () {
  const CLASSES = __CLASSES__;
  const DRAW_KEY = STORAGE_KEY + '-drawn';
  const drawn = {};
  function loadDrawn() {
    try { const raw = localStorage.getItem(DRAW_KEY); if (raw) Object.assign(drawn, JSON.parse(raw) || {}); } catch (e) {}
  }
  function saveDrawn() { try { localStorage.setItem(DRAW_KEY, JSON.stringify(drawn)); } catch (e) {} }
  function svgPoint(svg, ev) {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const m = svg.getScreenCTM(); return m ? pt.matrixTransform(m.inverse()) : {x: 0, y: 0};
  }
  function render(card) {
    const ff = card.getAttribute('data-frame');
    const svg = card.querySelector('.viewer svg.overlay');
    const list = card.querySelector('.drawn-list');
    if (!svg || !list) return;
    svg.querySelectorAll('rect.drawn').forEach(function (r) { r.remove(); });
    list.innerHTML = '';
    (drawn[ff] || []).forEach(function (b, i) {
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      r.setAttribute('class', 'drawn');
      r.setAttribute('x', b.xyxy[0]); r.setAttribute('y', b.xyxy[1]);
      r.setAttribute('width', b.xyxy[2] - b.xyxy[0]); r.setAttribute('height', b.xyxy[3] - b.xyxy[1]);
      svg.appendChild(r);
      const row = document.createElement('div'); row.className = 'drawn-row';
      const tag = document.createElement('span'); tag.textContent = '✏️ ' + (i + 1);
      const sel = document.createElement('select');
      CLASSES.forEach(function (c) { const o = document.createElement('option'); o.value = c; o.textContent = c; sel.appendChild(o); });
      sel.value = b.label;
      sel.addEventListener('change', function (ev) { ev.stopPropagation(); b.label = sel.value; saveDrawn(); });
      const vanLab = document.createElement('label');
      const van = document.createElement('input'); van.type = 'checkbox'; van.className = 'drawn-van'; van.checked = !!b.van;
      van.addEventListener('change', function (ev) { ev.stopPropagation(); b.van = van.checked; saveDrawn(); });
      vanLab.appendChild(van); vanLab.appendChild(document.createTextNode(' 9–16 chỗ'));
      const del = document.createElement('button'); del.type = 'button'; del.textContent = '×'; del.title = 'Xoá box';
      del.addEventListener('click', function () { drawn[ff].splice(i, 1); saveDrawn(); render(card); });
      row.appendChild(tag); row.appendChild(sel); row.appendChild(vanLab); row.appendChild(del); list.appendChild(row);
    });
  }
  loadDrawn();
  document.querySelectorAll('.card').forEach(function (card) {
    const ff = card.getAttribute('data-frame');
    const viewer = card.querySelector('.viewer');
    const svg = viewer && viewer.querySelector('svg.overlay');
    const side = card.querySelector('.card-side');
    if (!viewer || !svg || !side) return;
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'draw-btn';
    btn.textContent = '✏️ Vẽ box (tắt)';
    const list = document.createElement('div'); list.className = 'drawn-list';
    const boxes = side.querySelector('.boxes');
    side.insertBefore(btn, boxes ? boxes.nextSibling : side.firstChild);
    side.insertBefore(list, btn.nextSibling);
    if (svg.querySelector('rect.context')) {
      // already-labelled objects (white dashed): show/hide toggle
      const ctx = document.createElement('button'); ctx.type = 'button'; ctx.className = 'ctx-btn';
      ctx.textContent = 'Ẩn box đã có nhãn';
      ctx.addEventListener('click', function () {
        const hidden = viewer.classList.toggle('hide-context');
        ctx.textContent = hidden ? 'Hiện box đã có nhãn' : 'Ẩn box đã có nhãn';
      });
      side.insertBefore(ctx, btn.nextSibling);
    }
    let on = false, start = null, tmp = null;
    btn.addEventListener('click', function () {
      on = !on; btn.classList.toggle('on', on); viewer.classList.toggle('drawing', on);
      btn.textContent = on ? '✏️ Vẽ box (BẬT — kéo chuột trên ảnh)' : '✏️ Vẽ box (tắt)';
    });
    // while drawing, block the click-to-fullscreen handler of the page
    viewer.addEventListener('click', function (ev) { if (on) { ev.stopImmediatePropagation(); ev.preventDefault(); } }, true);
    svg.addEventListener('mousedown', function (ev) {
      if (!on || ev.button !== 0) return;
      ev.preventDefault(); ev.stopPropagation();
      start = svgPoint(svg, ev);
      tmp = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      tmp.setAttribute('class', 'drawn-tmp'); svg.appendChild(tmp);
    });
    window.addEventListener('mousemove', function (ev) {
      if (!start || !tmp) return;
      const p = svgPoint(svg, ev);
      tmp.setAttribute('x', Math.min(start.x, p.x)); tmp.setAttribute('y', Math.min(start.y, p.y));
      tmp.setAttribute('width', Math.abs(p.x - start.x)); tmp.setAttribute('height', Math.abs(p.y - start.y));
    });
    window.addEventListener('mouseup', function (ev) {
      if (!start || !tmp) return;
      const p = svgPoint(svg, ev); const vb = svg.viewBox.baseVal;
      const clamp = function (v, hi) { return Math.max(0, Math.min(hi, v)); };
      const x1 = clamp(Math.min(start.x, p.x), vb.width), y1 = clamp(Math.min(start.y, p.y), vb.height);
      const x2 = clamp(Math.max(start.x, p.x), vb.width), y2 = clamp(Math.max(start.y, p.y), vb.height);
      tmp.remove(); tmp = null; start = null;
      if (x2 - x1 < 4 || y2 - y1 < 4) return;  // ignore clicks / accidental drags
      (drawn[ff] = drawn[ff] || []).push({xyxy: [x1, y1, x2, y2].map(function (v) { return Math.round(v * 10) / 10; }), label: 'car'});
      saveDrawn(); render(card);
    });
    render(card);
  });
  // export: the page's own items + drawn boxes in the same file
  document.getElementById('export').onclick = function () {
    const items = collectItems();
    Object.keys(items).forEach(function (ff) { items[ff].drawn = (drawn[ff] || []).map(function (b) { return {xyxy: b.xyxy, label: b.label, van: !!b.van}; }); });
    const payload = {schema: 'a73-eval-review-v1', page: PAGE, items: items};
    const blob = new Blob([JSON.stringify(payload, null, 1)], {type: 'application/json'});
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = EXPORT_NAME; a.click();
    URL.revokeObjectURL(a.href);
  };
  const resetBtn = document.getElementById('reset'); const oldReset = resetBtn.onclick;
  resetBtn.onclick = function () {
    if (oldReset) oldReset();
    Object.keys(drawn).forEach(function (k) { delete drawn[k]; });
    saveDrawn(); document.querySelectorAll('.card').forEach(render);
  };
})();
"""

_HELP = ("<div class=\"instructions\"><b>Vẽ box cho vật bị sót:</b> bấm <b>✏️ Vẽ box</b> ở ảnh đó (nút chuyển sang BẬT), "
         "kéo chuột trên ảnh để vẽ, chọn class ở danh sách bên phải, × để xoá. Tắt nút để bấm ảnh phóng to như cũ. "
         "Vẽ xong nhớ sửa ô 'Số đối tượng bị sót' thành số vật VẪN chưa có box (thường là 0). "
         "Box trắng nét đứt = vật đã có nhãn (không cần chấm); nút 'Ẩn box đã có nhãn' để nhìn ảnh cho thoáng.</div>")


def inject(html: str) -> str:
    if MARKER in html:
        raise ValueError("page already has the drawing tool")
    if "</body>" not in html or "id=\"export\"" not in html or "function collectItems" not in html:
        raise ValueError("not an a73 review page")
    import json as _json
    js = _JS.replace("__CLASSES__", _json.dumps(BDD_10))
    html = html.replace("</head>", "<style>" + _CSS + "</style></head>", 1)
    # context boxes are restyled white (see _CSS); keep the page's own instruction line consistent
    html = html.replace("box xám nét đứt", "box trắng nét đứt")
    # help line right after the instructions panel opener (first occurrence)
    html = html.replace("<div class=\"instructions\">", _HELP + "<div class=\"instructions\">", 1)
    return html.replace("</body>", MARKER + "\n<script>\n" + js + "</script>\n</body>", 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--html", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(inject(a.html.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
