"""amendment 75: blind owner labelling of the NEW A73 warning onsets of all compared systems (no system name on the page).

Onsets with no owner label within loso_eval.MATCH_S (1 s) are taken from every system's A73 run folder (loso_eval.classify -> unlabelled),
merged across systems when within 1.0 s in the same segment, shuffled with seed 75 and renamed x75_0001...; each clip is
[t - 5 s, t + 5 s] of LaneTeach_<seg>.mp4 at 960 px (H.264 via ffmpeg), red border for t >= onset, green box = the warned lead box of
the first system of the cluster (box only, no name). Page = the label_t11 label.html UI with this DATA (same columns: label in
{valid, invalid, unsure}, threat_developed in {y, n}, note; IVBSS definition of amendment 37). The cluster -> systems map is written to a
separate private file (not next to the page).

  python scripts/ext75/label_blind.py --system OURS_PC=/mnt/f/a75_runs/OURS_PC/a73/replay --system LYNE=... \
      --out /mnt/f/a75_label --private /mnt/e/week_runs/a75/label_map_private.csv
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone"))
import loso_eval as le  # noqa: E402
import stats_s0_s12 as st  # noqa: E402

VIDEO = Path("/mnt/e/A73_raw/drive_20261004/raw/Movies/LaneTeach")
TEMPLATE = Path("/mnt/e/week_runs/label_t11/label.html")
MERGE_S, PRE, POST, OUT_W, SEED = 1.0, 5.0, 5.0, 720, 75
SEG_RE = re.compile(r"\d{8}_\d{6}")


def unlabelled(name: str, d: Path, labels: pd.DataFrame) -> list[dict]:
    out = []
    cls = le.classify(le.load_point(d), labels)
    for seg, c in cls.items():
        run = next((p for p in d.iterdir() if seg in p.name and (p / "tracks.csv").is_file()), None)
        tr = pd.read_csv(run / "tracks.csv") if run else None
        if tr is not None:
            tr = tr[pd.to_numeric(tr.is_lead, errors="coerce").fillna(0) == 1]
        for t, _ttc in c["unlabelled"]:
            box = None
            if tr is not None and len(tr):
                k = int(np.argmin(np.abs(pd.to_numeric(tr.video_ms, errors="coerce").to_numpy() / 1000.0 - t)))
                r = tr.iloc[k]
                if all(pd.notna(r[c2]) and str(r[c2]) != "" for c2 in ("x1", "y1", "x2", "y2")):
                    box = [float(r.x1), float(r.y1), float(r.x2), float(r.y2)]
            out.append({"system": name, "segment": seg, "t_s": float(t), "box": box})
    return out


def cluster(items: list[dict]) -> list[dict]:
    items = sorted(items, key=lambda x: (x["segment"], x["t_s"]))
    cl: list[dict] = []
    for it in items:
        c = cl[-1] if cl else None
        if c and c["segment"] == it["segment"] and it["t_s"] - c["t_s"] <= MERGE_S:
            c["systems"].add(it["system"])
            if c["box"] is None:
                c["box"] = it["box"]
            continue
        cl.append({"segment": it["segment"], "t_s": it["t_s"], "box": it["box"], "systems": {it["system"]}})
    return cl


SRC_W = 1920     # LaneTeach frames


def cut_clip(seg: str, t: float, box, dst: Path) -> None:
    """ffmpeg input seek (-ss before -i: keyframe seek, then exact decode) of [t - PRE, t + POST], scaled to OUT_W; drawbox red border from the
    onset on, green lead box within +-0.5 s of the onset (same overlays as before, drawn by ffmpeg instead of OpenCV for speed)."""
    t0 = max(0.0, t - PRE)
    mark = t - t0                                   # onset time inside the clip
    s = OUT_W / SRC_W
    vf = [f"scale={OUT_W}:-2", f"drawbox=x=0:y=0:w=iw:h=ih:color=red:t=6:enable='gte(t,{mark:.3f})'"]
    if box is not None:
        x1, y1, x2, y2 = (int(v * s) for v in box)
        vf.append(f"drawbox=x={x1}:y={y1}:w={max(x2 - x1, 2)}:h={max(y2 - y1, 2)}:color=green:t=2:"
                  f"enable='between(t,{mark - 0.5:.3f},{mark + 0.5:.3f})'")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", str(VIDEO / f"LaneTeach_{seg}.mp4"),
                    "-t", f"{PRE + POST:.3f}", "-an", "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-crf", "28", str(dst)], check=True)


COLS = ["onset_id", "clip", "label", "threat_developed", "note", "nuisance", "error_group", "error_reason"]     # nuisance: 75d; error_*: invalid group (was dropped on export before 2026-11-26)


def page(data: list[dict], rows: list[dict]) -> str:
    """label_t11 label.html with its one-line declaration `const DATA = [...], COLS = [...], RAW = [...], KEY = ...;` rebuilt
    (DATA drives the UI, COLS / RAW the CSV export, KEY the localStorage progress -> a new key so old progress never mixes in)."""
    html = TEMPLATE.read_text(encoding="utf-8")
    i0 = html.index("const DATA = ")
    i1 = html.index(";\n", i0)
    decl = f"const DATA = {json.dumps(data)}, COLS = {json.dumps(COLS)}, RAW = {json.dumps(rows)}, KEY = \"fcw-labels-\" + \"label_a75\""
    return fix_ui(html[:i0] + decl + html[i1:])


# UI fixes of the label_t11 template (2026-11-26, owner report "R jumps around"): every label key re-ran show(), which re-assigned v.src
# and restarted the clip from 0 s; R did not wait for the seek. Blind pages (no seg / t) show the clip id instead of " · 0.0 s".
UI_FIXES = [
    ("v.src = d.clip; v.playbackRate = v.playbackRate || 1; v.play().catch(()=>{});",
     "if (v.dataset.clip !== d.clip) { const r = v.playbackRate || 1; v.dataset.clip = d.clip; v.src = d.clip; v.playbackRate = r; v.play().catch(()=>{}); }"),
    ("`${d.seg.slice(9)} · ${(+d.t).toFixed(1)} s<small>",
     "`${d.seg ? d.seg.slice(9) + ' · ' + (+d.t).toFixed(1) + ' s' : d.id}<small>"),
    ("$(\"#meta\").textContent = `đoạn ${d.seg} · t = ${(+d.t).toFixed(1)} s · ${i+1}/${DATA.length}`;",
     "$(\"#meta\").textContent = d.seg ? `đoạn ${d.seg} · t = ${(+d.t).toFixed(1)} s · ${i+1}/${DATA.length}` "
     ": `${i+1}/${DATA.length} · mốc cảnh báo ${d.mark} s (viền đỏ bật)`;"),
    ("$(\"#jump\").onclick = () => { v.currentTime = DATA[i].mark; v.play(); };",
     "const jump = () => { v.pause(); v.addEventListener(\"seeked\", () => v.play().catch(()=>{}), {once: true}); v.currentTime = DATA[i].mark; };\n"
     "$(\"#jump\").onclick = jump;\n"
     "document.addEventListener(\"click\", e => { if (e.target.closest(\"button\")) e.target.closest(\"button\").blur(); });"),
    ("if (e.target.tagName === \"TEXTAREA\" || e.target.tagName === \"SELECT\") return; const k = e.key.toLowerCase();",
     "if (e.target.tagName === \"TEXTAREA\" || e.target.tagName === \"SELECT\" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return; "
     "const k = e.key.toLowerCase(); if (\"viuynr \".includes(k) || e.key.startsWith(\"Arrow\")) e.preventDefault();"),
    ("else if (k === \"r\") { v.currentTime = DATA[i].mark; v.play(); }", "else if (k === \"r\") jump();"),
    # addendum 75d: optional nuisance flag f, only for valid + threat n
    ("<button class=\"tb th\" data-t=\"n\">No <kbd>N</kbd></button></div>",
     "<button class=\"tb th\" data-t=\"n\">No <kbd>N</kbd></button></div>\n"
     "  <div class=\"row\" id=\"nrow\"><span class=\"lab\">Cảnh báo thừa</span>"
     "<button class=\"nb th\" data-n=\"f\">Thừa – xe ở xa / không tiến lại gần <kbd>F</kbd></button></div>"),
    ("$(\"#grow\").style.display = s.label === \"invalid\" ? \"\" : \"none\"; list();",
     "document.querySelectorAll(\".nb\").forEach(b => b.classList.toggle(\"on\", s.nuis === \"f\")); "
     "$(\"#nrow\").style.display = s.label === \"valid\" && s.threat === \"n\" ? \"\" : \"none\"; "
     "$(\"#grow\").style.display = s.label === \"invalid\" ? \"\" : \"none\"; list();"),
    ("document.querySelectorAll(\".tb\").forEach(b => b.onclick = () => set(\"threat\", b.dataset.t));",
     "document.querySelectorAll(\".tb\").forEach(b => b.onclick = () => set(\"threat\", b.dataset.t));\n"
     "document.querySelectorAll(\".nb\").forEach(b => b.onclick = () => set(\"nuis\", \"f\"));"),
    ("else if (k === \"y\") set(\"threat\", \"y\");",
     "else if (k === \"f\") { const s = st[DATA[i].id]; if (s.label === \"valid\" && s.threat === \"n\") set(\"nuis\", \"f\"); } "
     "else if (k === \"y\") set(\"threat\", \"y\");"),
    ("if (\"viuynr \".includes(k)", "if (\"viuynrf \".includes(k)"),
    ("c === \"error_reason\" ? (s.reason||\"\")",
     "c === \"error_reason\" ? (s.reason||\"\") : c === \"nuisance\" ? (s.label === \"valid\" && s.threat === \"n\" ? (s.nuis||\"\") : \"\")"),
    ("COLS = [\"onset_id\", \"clip\", \"label\", \"threat_developed\", \"note\"]",
     "COLS = [\"onset_id\", \"clip\", \"label\", \"threat_developed\", \"note\", \"nuisance\"]"),
    ("<kbd>R</kbd> về mốc cảnh báo.",
     "<kbd>R</kbd> về mốc cảnh báo, <kbd>F</kbd> cảnh báo thừa (chỉ khi Valid + No: xe ở xa / không tiến lại gần)."),
]


def fix_ui(html: str) -> str:
    for old, new in UI_FIXES:
        if new not in html and old in html:          # idempotent; a template without the old code is left as is
            html = html.replace(old, new)
    return html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args(argv)
    labels = le.load_labels(st.LABELS)
    items = []
    for spec in a.system:
        name, d = spec.split("=", 1)
        items += unlabelled(name, Path(d), labels)
    cl = cluster(items)
    random.Random(SEED).shuffle(cl)
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    data, priv, rows = [], [], []
    for i, c in enumerate(cl, 1):
        oid = f"x75_{i:04d}"
        clip = f"clips/{oid}.mp4"
        if not a.no_clips and not (a.out / clip).is_file():
            cut_clip(c["segment"], c["t_s"], c["box"], a.out / clip)
        data.append({"id": oid, "clip": clip, "seg": "", "t": "", "mark": round(min(PRE, c["t_s"]), 2), "label": "", "threat": "", "note": "",
                     "group": "", "reason": "", "relabel": False})
        rows.append({"onset_id": oid, "clip": clip, "label": "", "threat_developed": "", "note": ""})
        priv.append({"onset_id": oid, "segment": c["segment"], "t_s": round(c["t_s"], 3), "systems": ";".join(sorted(c["systems"]))})
    pd.DataFrame(rows).to_csv(a.out / "labels.csv", index=False)
    a.private.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(priv).to_csv(a.private, index=False)
    (a.out / "label.html").write_text(page(data, rows), encoding="utf-8")
    (a.out / "README.md").write_text(
        "# Gán nhãn cảnh báo mới (amendment 75, ẩn tên hệ thống)\n\nMở label.html trong thư mục này (cùng chỗ với clips/). Mỗi clip là 10 s quanh một lần cảnh báo; "
        "viền đỏ = đang cảnh báo, hộp xanh = đối tượng được cảnh báo. Định nghĩa như các lần trước (IVBSS): valid = có xe / người trong đường đi thực tế "
        "hoặc dự định lúc cảnh báo; invalid = không có / đánh giá sai / nhiễu; unsure khi không chắc. threat_developed = y nếu tình huống nguy hiểm "
        "thực sự xảy ra. Gán xong bấm xuất (export) và lưu file vào thư mục này.\n", encoding="utf-8")
    print(json.dumps({"systems": [s.split("=")[0] for s in a.system], "raw_unlabelled": len(items), "clusters": len(cl)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
