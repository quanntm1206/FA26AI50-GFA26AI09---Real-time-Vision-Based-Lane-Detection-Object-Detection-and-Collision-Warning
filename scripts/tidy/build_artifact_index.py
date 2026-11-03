"""Index of the project's evidence for papers, reports and slides: docs/artifacts_index.json + docs/ARTIFACTS.md.
Roots: git-tracked files, D:/FA26AI71_d4, E:/FA26AI71_Quan/artifacts. File-level entries for results, models, figures,
reports and demo media; bulky folders (images, predictions, labels) are rolled up by folder, their contents are not read.
Key numbers come from docs/key_numbers.json: each one names a file and a JSON key path and is checked against that file.
  python build_artifact_index.py build     (re-run after new results)
  python build_artifact_index.py verify    every indexed path exists, sha256 and key numbers still match"""
import hashlib, json, os, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "docs" / "artifacts_index.json"
OUT_MD = REPO / "docs" / "ARTIFACTS.md"
NUMBERS = REPO / "docs" / "key_numbers.json"
ROOTS = {"local_d4": Path("D:/FA26AI71_d4"), "local_quan": Path("E:/FA26AI71_Quan/artifacts")}
ROLLUP_DIRS = {"images", "labels", "frames", "preds", "crops", "anon_h", "anon_smoke5", "datasets", "dataset", "raw",
               "canonical", "unjudged", "exports", "d4_pack_v1", "e5_lane"}
SKIP_DIRS = {".venv", "venv", "site-packages", "__pycache__", "node_modules", ".git", ".pytest_cache", "external"}
HASH_LIMIT = 200_000_000
MEDIA = {".mp4", ".mkv", ".avi", ".webm", ".gif", ".mov"}
IMAGE = {".png", ".jpg", ".jpeg", ".svg"}
DOC = {".md", ".docx", ".pdf", ".pptx", ".html"}
MODEL = {".pt", ".pth", ".onnx", ".tflite", ".engine"}
GENERATED = {"docs/artifacts.md", "docs/branches.md"}


def classify(rel):
    low, ext = rel.lower().replace("\\", "/"), Path(rel).suffix.lower()
    if ".env" in Path(low).name or Path(low).name.endswith(".sha256.json") or low in GENERATED:
        return None
    if ext in MODEL:
        return None if re.search(r"(^|/)(epoch\d+|last)\.pt$", low) else "model"
    if ext in MEDIA:
        return "demo_media"
    if ext in IMAGE:
        if "/demo" in low or "demo/" in low:
            return "demo_media"
        return "figure" if re.search(r"chart|figure|/fig|plot|report|ch5_assets", low) else None
    if ext == ".json" and re.search(r"(^|/|_)(result|decision|metrics|summary|table|bench|latency|gate|box_for_ttc|w\d)[^/]*\.json$", low):
        return "metric"
    if ext in (".csv", ".jsonl") and re.search(r"results\.csv$|metrics", low):
        return "metric"
    if ext in DOC and re.search(r"report|review|docs/|decision|plan_locked", low):
        return "report"
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def entry(where, root, rel, kind):
    p = root / rel
    st = p.stat()
    return {"kind": kind, "where": where, "path": rel.replace("\\", "/"), "bytes": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%d"),
            "sha256": sha256(p) if st.st_size <= HASH_LIMIT else None}


def walk_root(where, root):
    files, rolls = [], {}
    for base, dirs, names in os.walk(root):
        rel_base = os.path.relpath(base, root)
        parts = [] if rel_base == "." else rel_base.replace("\\", "/").split("/")
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        hit = next((i for i, d in enumerate(parts) if d in ROLLUP_DIRS), None)
        key = "/".join(parts[:hit + 1]) if hit is not None else "/".join(parts[:2]) or "."
        roll = rolls.setdefault(key, {"where": where, "folder": key, "files": 0, "bytes": 0, "ext": {}})
        for n in names:
            p = Path(base) / n
            try:
                size = p.stat().st_size
            except OSError:
                continue
            roll["files"] += 1; roll["bytes"] += size
            ext = p.suffix.lower() or "(none)"; roll["ext"][ext] = roll["ext"].get(ext, 0) + 1
            if hit is None:
                rel = os.path.join(rel_base, n) if rel_base != "." else n
                kind = classify(rel)
                if kind:
                    files.append(entry(where, root, rel, kind))
    return files, sorted(rolls.values(), key=lambda r: -r["bytes"])


def git_files():
    names = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    out = []
    for rel in filter(None, names):
        kind = classify(rel)
        if kind:
            out.append(entry("git", REPO, rel, kind))
    return out


def resolve(number):
    root = REPO if number["where"] == "git" else ROOTS[number["where"]]
    value = json.loads((root / number["file"]).read_text(encoding="utf-8"))
    for key in number["key"]:
        value = value[key]
    return value


def check_numbers():
    rows, bad = [], []
    for n in json.loads(NUMBERS.read_text(encoding="utf-8")) if NUMBERS.exists() else []:
        got = resolve(n)
        if abs(float(got) - float(n["value"])) > 1e-9:
            bad.append((n["claim"], n["value"], got))
        rows.append(n)
    return rows, bad


def write_md(doc):
    kinds = {"metric": "Số liệu", "model": "Model", "figure": "Hình báo cáo", "demo_media": "Ảnh/video demo", "report": "Báo cáo, tài liệu"}
    L = ["# Mục lục artifact", "", f"Sinh bằng `scripts/tidy/build_artifact_index.py` ngày {doc['built']}. Bản đầy đủ: `docs/artifacts_index.json`.",
         "", "Nơi lưu: `git` là file trong repo; `local_d4` là `D:/FA26AI71_d4`; `local_quan` là `E:/FA26AI71_Quan/artifacts`.",
         "Dữ liệu trên Drive: xem `DATA_LOCATIONS.md`. Ảnh dataset có license (BDD100K, CULane, CompCars, nuScenes, KITTI) không nằm trong git.",
         "", "## Con số quan trọng", "", "| Nội dung | Giá trị | File | Key | Nguồn |", "|---|---|---|---|---|"]
    for n in doc["key_numbers"]:
        L.append(f"| {n['claim']} | {n['value']} | `{n['where']}:{n['file']}` | `{'.'.join(map(str, n['key']))}` | {n.get('provenance', '')} |")
    L += ["", "## Tổng số theo loại", "", "| Loại | Số file | GB |", "|---|---|---|"]
    for k, label in kinds.items():
        rows = [f for f in doc["files"] if f["kind"] == k]
        L.append(f"| {label} | {len(rows)} | {sum(f['bytes'] for f in rows) / 1e9:.2f} |")
    for k, label in kinds.items():
        rows = sorted((f for f in doc["files"] if f["kind"] == k), key=lambda f: (f["where"], f["path"]))
        L += ["", f"## {label}", "", "| Nơi lưu | Đường dẫn | MB | Ngày |", "|---|---|---|---|"]
        L += [f"| {f['where']} | `{f['path']}` | {f['bytes'] / 1e6:.1f} | {f['mtime']} |" for f in rows[:150]]
        if len(rows) > 150:
            L.append(f"| | còn {len(rows) - 150} file, xem JSON | | |")
    L += ["", "## Thư mục lớn (không liệt kê từng file)", "", "| Nơi lưu | Thư mục | Số file | GB | Loại file chính |", "|---|---|---|---|---|"]
    for r in sorted(doc["folders"], key=lambda r: -r["bytes"])[:80]:
        top = ", ".join(f"{e} {c}" for e, c in sorted(r["ext"].items(), key=lambda x: -x[1])[:3])
        L.append(f"| {r['where']} | `{r['folder']}` | {r['files']} | {r['bytes'] / 1e9:.2f} | {top} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def build():
    files, folders = git_files(), []
    for where, root in ROOTS.items():
        f, r = walk_root(where, root)
        files += f; folders += r
    numbers, bad = check_numbers()
    if bad:
        raise SystemExit(f"key numbers do not match their files: {bad}")
    doc = {"built": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "files": files, "folders": folders, "key_numbers": numbers}
    OUT_JSON.write_text(json.dumps(doc, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    write_md(doc)
    print(len(files), "files,", len(folders), "folders,", len(numbers), "key numbers")


def verify():
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    missing, changed = [], []
    for f in doc["files"]:
        root = REPO if f["where"] == "git" else ROOTS[f["where"]]
        p = root / f["path"]
        if not p.exists():
            missing.append(f["path"])
        elif f["sha256"] and sha256(p) != f["sha256"]:
            changed.append(f["path"])
    _, bad = check_numbers()
    print(f"checked {len(doc['files'])}: missing {len(missing)}, changed {len(changed)}, bad numbers {len(bad)}")
    for p in (missing + changed)[:20]:
        print(" ", p)
    if missing or changed or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    {"build": build, "verify": verify}[sys.argv[1]]()
