"""Archive every GitHub branch as a tag, then delete the finished ones (user decision 2026-10-31). No force, no history edit.
  python archive_branches.py inventory   write docs/branches_inventory.json from origin
  python archive_branches.py tag         create + push archive/<branch> for every branch, check them with ls-remote
  python archive_branches.py delete      delete branches not in KEEP; each delete is leased on the archived sha
Restore a branch: git push origin archive/<name>:refs/heads/<name>"""
import json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INV = REPO / "docs" / "branches_inventory.json"
BASE = "origin/object/d4-20261020-base"
KEEP = {
    "main", "object/d4-20261020-base", "object/e5-phone-students", "object/machines-light-medium-heavy-20261003",
    "object/machine-1-light-yolov10s", "object/machine-2-medium-yolo11s", "object/machine-3-heavy-yolov8s",
    "khang/pipeline-handoff-20261007", "khang/prototype-pipeline-v1", "lane/task2-repro-20261025",
    "quan/rv2-lane-object-20261002", "chore/repo-tidy",
}


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def remote_refs():
    refs = {}
    for line in git("ls-remote", "origin").splitlines():
        sha, ref = line.split("\t")
        refs[ref] = sha
    return refs


def inventory():
    rows = []
    fmt = "%(refname:short)\t%(objectname)\t%(committerdate:short)\t%(authorname)\t%(contents:subject)"
    for line in git("for-each-ref", "--format=" + fmt, "refs/remotes/origin").splitlines():
        ref, sha, date, author, subject = line.split("\t", 4)
        if not ref.startswith("origin/") or ref.endswith("/HEAD"):
            continue
        name = ref[len("origin/"):]
        ahead, behind = git("rev-list", "--left-right", "--count", f"{ref}...{BASE}").split()
        rows.append({"branch": name, "sha": sha, "date": date, "author": author, "last_subject": subject,
                     "commits_not_in_d4_base": int(ahead), "commits_behind_d4_base": int(behind),
                     "archive_tag": "archive/" + name, "action": "keep" if name in KEEP else "delete"})
    INV.write_text(json.dumps(sorted(rows, key=lambda r: r["branch"]), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(rows), "branches,", sum(r["action"] == "delete" for r in rows), "to delete")


def load():
    return json.loads(INV.read_text(encoding="utf-8"))


def tag():
    rows = load()
    for r in rows:
        git("tag", "--no-sign", r["archive_tag"], r["sha"])
    git("push", "origin", *[f"refs/tags/{r['archive_tag']}" for r in rows])
    refs = remote_refs()
    bad = [r["branch"] for r in rows if refs.get("refs/tags/" + r["archive_tag"]) != r["sha"]]
    print("tags on origin:", len(rows) - len(bad), "of", len(rows), "bad:", bad)
    if bad:
        raise SystemExit(1)


def delete():
    rows, refs = load(), remote_refs()
    for r in rows:
        if r["action"] != "delete":
            continue
        ref = "refs/heads/" + r["branch"]
        if ref not in refs:
            print("gone already", r["branch"]); continue
        if refs.get("refs/tags/" + r["archive_tag"]) != r["sha"] or refs[ref] != r["sha"]:
            print("SKIP, branch moved or tag missing:", r["branch"]); continue
        git("push", f"--force-with-lease={ref}:{r['sha']}", "origin", ":" + ref)
        print("deleted", r["branch"])
    print("branches left on origin:", sum(k.startswith("refs/heads/") for k in remote_refs()))


if __name__ == "__main__":
    {"inventory": inventory, "tag": tag, "delete": delete}[sys.argv[1]]()
