#!/usr/bin/env python3
"""Validate and zip a skill for claude.ai upload (skill folder becomes the zip root).

Usage: python skills/package_skill.py skills/drawing-3d-paper-figures [--out skills/dist]
"""
import argparse
import os
import re
import shutil
import sys
import zipfile

ALLOWED = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


def frontmatter(path):
    txt = open(path, encoding="utf-8").read()
    m = re.match(r"^---\n(.*?)\n---\n", txt, re.S)
    if not m:
        sys.exit("SKILL.md has no YAML frontmatter")
    fm = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith(" "):
            k, v = line.split(":", 1)
            fm[k.strip()] = v.strip().strip('"')
    return fm, txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skill_dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = os.path.abspath(a.skill_dir.rstrip("/\\"))
    name = os.path.basename(d)
    fm, txt = frontmatter(os.path.join(d, "SKILL.md"))
    errs = []
    if set(fm) - ALLOWED:
        errs.append(f"frontmatter keys not allowed on claude.ai: {sorted(set(fm) - ALLOWED)}")
    if fm.get("name") != name:
        errs.append(f"name '{fm.get('name')}' must equal folder name '{name}'")
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fm.get("name", "")) or len(fm["name"]) > 64:
        errs.append("name must be lowercase letters/digits/single hyphens, <= 64 chars")
    if any(w in fm.get("name", "") for w in ("claude", "anthropic")):
        errs.append("name may not contain 'claude' or 'anthropic'")
    desc = fm.get("description", "")
    if not desc or len(desc) > 1024 or "<" in desc or ">" in desc:
        errs.append(f"description must be 1..1024 chars without angle brackets (has {len(desc)})")
    body_lines = txt.count("\n")
    if body_lines > 500:
        errs.append(f"SKILL.md has {body_lines} lines (> 500)")
    n_skill = sum(f == "SKILL.md" for _, _, fs in os.walk(d) for f in fs)
    if n_skill != 1:
        errs.append(f"exactly one SKILL.md expected, found {n_skill}")
    if errs:
        print("\n".join("ERROR: " + e for e in errs))
        sys.exit(1)
    for root, dirs, _ in os.walk(d):
        for x in list(dirs):
            if x == "__pycache__":
                shutil.rmtree(os.path.join(root, x))
                dirs.remove(x)
    out_dir = a.out or os.path.join(os.path.dirname(d), "dist")
    os.makedirs(out_dir, exist_ok=True)
    zpath = os.path.join(out_dir, name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(d):
            for f in sorted(files):
                if f.endswith((".pyc", ".DS_Store")):
                    continue
                full = os.path.join(root, f)
                arc = os.path.join(name, os.path.relpath(full, d)).replace(os.sep, "/")
                z.write(full, arc)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    print(f"OK  {zpath}  ({os.path.getsize(zpath) / 1024:.0f} KB, {len(names)} files, description {len(desc)} chars)")


if __name__ == "__main__":
    main()
