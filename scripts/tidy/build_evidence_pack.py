"""Curated evidence pack for papers, reports and slides, selected from docs/artifacts_index.json (no models, no dataset images).
Images and videos are screened by eye first: `sheets` draws numbered contact sheets, the reviewer writes rejected source paths
to docs/evidence_exclusions.json ({"regex on where:path": "reason"}), `build` copies the rest and writes manifest.json.
Binary documents (.docx/.pdf/.pptx) are left out because their embedded images cannot be screened here; they stay indexed.
  python build_evidence_pack.py sheets <dir>
  python build_evidence_pack.py build <pack dir>
  python build_evidence_pack.py verify <pack dir>"""
import hashlib, json, re, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
ROOTS = {"git": REPO, "local_d4": Path("D:/FA26AI71_d4"), "local_quan": Path("E:/FA26AI71_Quan/artifacts")}
MAX_BYTES = 3_000_000_000
NEVER = re.compile(r"cdp_profile|browser_profile|user.?data|cookies|/\.env|credential|token", re.I)
BINARY_DOC = {".docx", ".pdf", ".pptx"}
VIDEO = {".mp4", ".avi", ".mkv", ".webm", ".mov"}
SIDECARS = ["docs/reports/review2/charts", "docs/reports/task2/Task2_Report_charts", "docs/reports/review2/repro/run_configs",
            "docs/reports/review2/repro/d4_scripts", "docs/key_numbers.json", "docs/ARTIFACTS.md"]
SIDECAR_EXT = {".py", ".sh", ".ps1", ".json", ".csv", ".yaml", ".yml", ".txt", ".md"}
SECRET = re.compile(rb"(api[_-]?key|secret|password|passwd|authorization|bearer\s)[\"'\s:=]+[A-Za-z0-9_\-./+]{12,}", re.I)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def exclusions():
    p = DOCS / "evidence_exclusions.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def rejected(where, path, rules):
    key = f"{where}:{path}"
    return next((r for pat, r in rules.items() if re.search(pat, key)), None)


def candidates():
    doc = json.loads((DOCS / "artifacts_index.json").read_text(encoding="utf-8"))
    rules, keep, skip, seen = exclusions(), [], [], set()
    for f in doc["files"]:
        key = f"{f['where']}:{f['path']}"
        if f["kind"] == "model":
            continue
        if NEVER.search(f["path"]):
            skip.append({"file": key, "reason": "excluded path pattern"}); continue
        if Path(f["path"]).suffix.lower() in BINARY_DOC:
            skip.append({"file": key, "reason": "binary document, images not screened; stays at its indexed location"}); continue
        if f["path"].lower().endswith(".html") and b"data:image" in (ROOTS[f["where"]] / f["path"]).read_bytes():
            skip.append({"file": key, "reason": "HTML with embedded images, not screened; stays at its indexed location"}); continue
        why = rejected(f["where"], f["path"], rules)
        if why:
            skip.append({"file": key, "reason": why}); continue
        if f["sha256"] and f["sha256"] in seen:
            skip.append({"file": key, "reason": "duplicate content"}); continue
        seen.add(f["sha256"])
        keep.append(f)
    return keep, skip


def video_frames(path, n=3):
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, fr = cap.read()
        if ok:
            out.append(fr[:, :, ::-1])
    cap.release()
    return out


def sheets(out):
    from PIL import Image, ImageDraw
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    keep, _ = candidates()
    media = [f for f in keep if f["kind"] in ("demo_media", "figure")]
    media.sort(key=lambda f: (f["kind"], f["where"], f["path"]))
    cols, rows, tw, th = 6, 5, 300, 190
    index, page, cells = {}, 0, []

    def flush():
        nonlocal page, cells
        if not cells:
            return
        sheet = Image.new("RGB", (cols * tw, rows * th), "white")
        d = ImageDraw.Draw(sheet)
        for i, (no, im) in enumerate(cells):
            x, y = i % cols * tw, i // cols * th
            im.thumbnail((tw - 6, th - 22))
            sheet.paste(im.convert("RGB"), (x + 3, y + 18))
            d.text((x + 4, y + 3), str(no), fill="red")
        sheet.save(out / f"sheet_{page:03d}.jpg", quality=80)
        page += 1; cells = []

    no = 0
    for f in media:
        p = ROOTS[f["where"]] / f["path"]
        ext = p.suffix.lower()
        try:
            if ext == ".svg":
                continue
            ims = [Image.fromarray(a) for a in video_frames(p)] if ext in VIDEO else [Image.open(p).convert("RGB")]
        except Exception as e:  # noqa: BLE001
            print("unreadable", p, repr(e)[:80]); continue
        for im in ims:
            index[no] = f"{f['where']}:{f['path']}"
            cells.append((no, im)); no += 1
            if len(cells) == cols * rows:
                flush()
    flush()
    (out / "index.json").write_text(json.dumps(index, indent=0, ensure_ascii=False), encoding="utf-8")
    print(no, "thumbnails on", page, "sheets")


def build(pack):
    pack = Path(pack)
    if pack.exists():
        raise SystemExit(f"{pack} exists; a pack is never overwritten")
    keep, skip = candidates()
    pack.mkdir(parents=True)
    items = []

    def add(src, rel, where):
        dst = pack / where / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if dst.suffix.lower() in (".json", ".md", ".txt", ".yaml", ".yml", ".csv", ".jsonl", ".py", ".sh") and SECRET.search(dst.read_bytes()):
            dst.unlink()
            skip.append({"file": f"{where}:{rel}", "reason": "secret-like string"})
            return
        items.append({"path": f"{where}/{rel}", "source": f"{where}:{rel}", "bytes": dst.stat().st_size, "sha256": sha256(dst)})

    for f in keep:
        add(ROOTS[f["where"]] / f["path"], f["path"], f["where"])
    done = {i["path"] for i in items}
    for entry in SIDECARS:
        root = REPO / entry
        for p in ([root] if root.is_file() else sorted(root.rglob("*"))):
            rel = p.relative_to(REPO).as_posix()
            if p.is_file() and p.suffix.lower() in SIDECAR_EXT and f"git/{rel}" not in done:
                add(p, rel, "git")
    total = sum(i["bytes"] for i in items)
    if total > MAX_BYTES:
        raise SystemExit(f"pack is {total / 1e9:.2f} GB, limit 3 GB")
    manifest = {"built_utc": datetime.now(timezone.utc).isoformat(), "git_commit": __import__("subprocess").run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "total_bytes": total, "files": items, "left_out": skip}
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(items), "files,", round(total / 1e9, 3), "GB,", len(skip), "left out")


def verify(pack):
    pack = Path(pack)
    m = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    bad = [i["path"] for i in m["files"] if not (pack / i["path"]).exists() or sha256(pack / i["path"]) != i["sha256"]]
    extra = {p.relative_to(pack).as_posix() for p in pack.rglob("*") if p.is_file()} - {i["path"] for i in m["files"]} - {"manifest.json"}
    print(f"checked {len(m['files'])}: bad {len(bad)}, extra {len(extra)}")
    if bad or extra:
        raise SystemExit(1)


if __name__ == "__main__":
    {"sheets": sheets, "build": build, "verify": verify}[sys.argv[1]](sys.argv[2])
