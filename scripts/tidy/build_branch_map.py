"""Map for agents looking for a branch or a file after the repo tidy: docs/BRANCHES.md, optional copy elsewhere (--copy).
For every branch of docs/branches_inventory.json, each file at the archived tip is compared with the current reference:
same path + content, moved (same content at another path), changed (same path or a recorded git mv, other content), or only
in the archive tag. File moves come from docs/moved_files.json ({"old": "new"}), renames from docs/branch_renames.json.
  python build_branch_map.py --ref origin/release/fa26ai71-20261104 [--copy C:/Users/Admin/Desktop/FA26AI71_GITHUB_MAP.md]"""
import argparse, json, shutil, subprocess
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout.decode("utf-8")


def tree(ref):
    out = {}
    for rec in git("ls-tree", "-r", "-z", ref).split("\0"):
        if rec:
            meta, path = rec.split("\t", 1)
            out[path] = meta.split()[2]
    return out


def load(name, default):
    p = DOCS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def folder(path):
    return "/".join(path.split("/")[:2]) if "/" in path else "(gốc)"


def compare(tip, ref_tree, by_blob, moved):
    groups = {"same": [], "moved": {}, "changed": {}, "only_tag": []}
    for path, blob in tip.items():
        target = moved.get(path, path)
        if ref_tree.get(path) == blob:
            groups["same"].append(path)
        elif blob in by_blob:
            groups["moved"][path] = sorted(by_blob[blob])[0]
        elif target in ref_tree:
            groups["changed"][path] = target
        else:
            groups["only_tag"].append(path)
    return groups


def write(ref, inventory, renames, moved):
    ref_tree = tree(ref)
    by_blob = {}
    for path, blob in ref_tree.items():
        by_blob.setdefault(blob, []).append(path)
    L = ["# Bản đồ nhánh GitHub FA26AI71", "",
         f"Repo: `quanntm1206/FA26AI71-vision-adas`. So với: `{ref}`. Sinh bằng `scripts/tidy/build_branch_map.py`.",
         "", "Agent: đọc file này trước khi tìm nhánh hoặc file cũ. Không commit trực tiếp vào tag `archive/*`.", "",
         "## Quy tắc tên nhánh", "", "`<mảng>/<loại>-<chủ đề>`", "",
         "- Mảng: `object`, `lane`, `pipeline`, `app`, `tooling`.",
         "- Loại: `dev` (nhánh nền), `train` (nhánh của máy train), `exp` (thí nghiệm), `feat` (tính năng), `release` (bản tổng hợp).",
         "- Chủ đề: chữ thường, nối bằng `-`, không ghi ngày nếu không cần phân biệt.", "",
         "## Tra cứu", "", "```bash", "git fetch origin --tags",
         "git push origin archive/<tên cũ>:refs/heads/<tên cũ>       # khôi phục nhánh đã xoá",
         "git show archive/<tên cũ>:<đường dẫn file>                  # đọc một file từ tag",
         "git log --all --full-history -- <đường dẫn file>             # tìm file đã chuyển hoặc đã xoá", "```", "",
         "## Bảng nhánh", "", "| Tên cũ | Hiện tại | Tag lưu trữ | sha | Ngày | Commit cuối |", "|---|---|---|---|---|---|"]
    details, listed = [], Counter()
    only_seen = {}
    for r in inventory:
        name = r["branch"]
        now = renames.get(name, name if r["action"] == "keep" else "đã xoá, còn tag")
        subject = r["last_subject"].replace("|", "/")
        L.append(f"| `{name}` | `{now}` | `{r['archive_tag']}` | `{r['sha'][:8]}` | {r['date']} | {subject} |")
        g = compare(tree(r["archive_tag"]), ref_tree, by_blob, moved)
        details += ["", f"### `{name}`", "",
                    f"{len(g['same'])} file giữ nguyên, {len(g['moved'])} chuyển chỗ, {len(g['changed'])} khác nội dung, "
                    f"{len(g['only_tag'])} chỉ còn trong tag."]
        if g["moved"]:
            details += ["", "Chuyển chỗ (tối đa 20):"]
            details += [f"- `{a}` → `{b}`" for a, b in sorted(g["moved"].items())[:20]]
        if g["changed"]:
            top = Counter(folder(p) for p in g["changed"]).most_common(6)
            details += ["", "Khác nội dung theo thư mục: " + ", ".join(f"`{d}` {n}" for d, n in top)]
        fresh = [p for p in sorted(g["only_tag"]) if p not in only_seen]
        for p in g["only_tag"]:
            only_seen.setdefault(p, name); listed[p] += 1
        if g["only_tag"]:
            top = Counter(folder(p) for p in g["only_tag"]).most_common(6)
            details += ["", "Chỉ còn trong tag, theo thư mục: " + ", ".join(f"`{d}` {n}" for d, n in top)]
        if fresh:
            details += ["", f"Danh sách ({len(fresh)} file chưa liệt kê ở nhánh trước):"] + [f"- `{p}`" for p in fresh]
    L += ["", "## File đã chuyển bằng git mv", ""]
    L += [f"- `{a}` → `{b}`" for a, b in sorted(moved.items())] or ["Chưa có."]
    L += ["", "## Chi tiết từng nhánh"] + details
    return "\n".join(L) + "\n", len(inventory), len(only_seen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--copy", type=Path)
    a = ap.parse_args()
    text, n, only = write(a.ref, load("branches_inventory.json", []), load("branch_renames.json", {}), load("moved_files.json", {}))
    (DOCS / "BRANCHES.md").write_text(text, encoding="utf-8")
    if a.copy:
        shutil.copyfile(DOCS / "BRANCHES.md", a.copy)
    print(n, "branches,", only, "distinct files only in tags,", len(text) // 1000, "kB")
