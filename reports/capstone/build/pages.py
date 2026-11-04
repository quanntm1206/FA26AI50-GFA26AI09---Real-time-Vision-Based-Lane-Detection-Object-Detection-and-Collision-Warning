"""Find the PDF page of each heading and caption, write pages.json for the second build pass."""
import json
import re
import subprocess
import sys

pdf = sys.argv[1]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
pages = []
for i in range(1, n + 1):
    t = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout
    pages.append(re.sub(r"\s+", " ", t))
items = json.load(open("toc_items.json"))
start = next(i for i, p in enumerate(pages) if "We would like to express our sincere gratitude" in p)


def locate(needles, start, line_start=False):
    out, cur = [], start
    for nd in needles:
        nd = re.sub(r"\s+", " ", nd).strip()
        pat = re.compile(re.escape(nd) + (r"(?!\d)" if nd.endswith(":") is False else ""))
        found = None
        for j in range(cur, n):
            if pat.search(pages[j]):
                found = j
                break
        if found is None:
            out.append("")
            continue
        out.append(found + 1)
        cur = found
    return out


heads = locate([t for _, t in items["headings"]], start)
intro = next(i for i, p in enumerate(pages) if i > start and "I. Project Introduction" in p and "1. Overview" in p)
caps = {k: locate(v, intro) for k, v in items["captions"].items()}
json.dump({"headings": heads, "captions": caps}, open("pages.json", "w"))
print(heads)
print(caps)
