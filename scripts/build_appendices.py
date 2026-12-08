"""Generate the back matter of the thesis from the chapter files (run from the repository root):

  references.md + refs_map.json   IEEE list numbered by first citation (front matter, chapters 1-6 in order); build_docx.py rewrites [key] -> [n]
  appendix_B_trace.md             source files behind the numbers (path, chapters that use it, sha256), from the [src: ...] tags
  appendix_C_moved.md             tables and detail moved out of the body (appendix_moved/*.md), headings renumbered C.1 ...
  appendix_D_terms.md             glossary (from frag/*_glossary.md), naming map, known discrepancies
  appendix_E_repro.md             reproduction notes

  python scripts/build_appendices.py
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/reports/final/capstone_drafts"
CH = ["front_matter.md", "ch1_introduction.md", "ch2_background.md", "ch3_method.md", "ch4a_perception.md", "ch4b_warning.md",
      "ch4c_comparison_a75.md", "ch5_deployment.md", "ch6_conclusion.md"]
BACK = ["appendix_amendments.md", "appendix_C_moved.md"]   # cited after the chapters, so they get the last numbers
TAG = re.compile(r"\[src:\s*([^\]]+)\]")
CITE = re.compile(r"(?<!src: )\[([A-Za-z][A-Za-z0-9_-]*|\d{1,2})\](?!\()")


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def strip_tags(t: str) -> str:
    return TAG.sub("", t)


def references() -> None:
    entries: dict[str, str] = {}
    for f in sorted((D / "frag").glob("*_refs.md")):
        for line in read(f).splitlines():
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            key = cells[0].strip("[] `")
            if key and key.lower() not in ("key", "---") and not set(key) <= set("-: ") and key not in entries:
                entries[key] = cells[1]
    # duplicate entries of one work: the alias is numbered with its canonical key
    alias = {"Bewley2016": "SORT", "Hoiem2006": "HOIEM", "Qin2022": "UFLDV2", "Aharon2022": "BOTSORT", "IVBSS-FOT": "IVBSS2011",
             "Kiefer2003": "CAMP", "Dagan2004": "1", "Comma2k19": "C2K"}
    order: "OrderedDict[str, int]" = OrderedDict()
    for name in CH + BACK:
        text = strip_tags(read(D / name))
        for m in CITE.finditer(text):
            k = alias.get(m.group(1), m.group(1))
            if k in entries and k not in order:
                order[k] = len(order) + 1
    refs_map = dict(order)
    for a, c in alias.items():
        if c in order:
            refs_map[a] = order[c]
    (D / "refs_map.json").write_text(json.dumps(refs_map, indent=1), encoding="utf-8")
    rows = [f"[{n}] {entries[k]}" for k, n in order.items()]
    out = "# References\n\n" + "\n\n".join(rows) + "\n"
    (D / "references.md").write_text(out, encoding="utf-8")
    unknown = sorted({m.group(1) for n in CH for m in CITE.finditer(strip_tags(read(D / n))) if m.group(1) not in entries and not m.group(1).isdigit() and len(m.group(1)) > 4})
    print(f"references: {len(order)} cited; keys cited but not in any refs fragment: {unknown}")


def trace() -> None:
    manifest = json.loads(read(ROOT / "docs/reports/final_RP_data/MANIFEST.json"))
    sha = {f["path"]: f["sha256"] for f in manifest["files"]}
    used: dict[str, set[str]] = {}
    off: dict[str, set[str]] = {}
    for name in CH + ["appendix_amendments.md"]:
        p = D / name
        if not p.is_file():
            continue
        for m in TAG.finditer(read(p)):
            for spec in m.group(1).split("[src:"):
                path = re.sub(r":\d+(-\d+)?$", "", spec.strip().split("#")[0].strip().strip("`"))
                if not path:
                    continue
                (off if path.startswith("offrepo:") or not (ROOT / path).exists() and not (ROOT / "docs/reports/app" / path).exists() else used).setdefault(path, set()).add(name.split("_")[0])
    lines = ["# Appendix B. Traceability of numbers", "",
             "Every number of the body comes from a file of the repository (first table) or from a file kept outside it (second table). The sha256 is the one recorded in `docs/reports/final_RP_data/MANIFEST.json` when the file was copied there, or computed from the working copy.", "",
             "Table B.1. Which repository files carry the numbers?", "", "| Source file | Used in | sha256 (first 16) |", "|---|---|---|"]
    for path in sorted(used):
        rp = path if (ROOT / path).exists() else f"docs/reports/app/{path}"
        key = rp.replace("docs/reports/final_RP_data/", "")
        h = sha.get(key) or (hashlib.sha256((ROOT / rp).read_bytes()).hexdigest() if (ROOT / rp).is_file() else "directory")
        lines.append(f"| `{rp}` | {', '.join(sorted(used[path]))} | {h[:16]} |")
    lines += ["", "Table B.2. Which sources lie outside the repository?", "", "| Source | Used in |", "|---|---|"]
    for path in sorted(off):
        lines.append(f"| `{path}` | {', '.join(sorted(off[path]))} |")
    (D / "appendix_B_trace.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"trace: {len(used)} repo files, {len(off)} off-repo sources")


MOVED = [("ch2_background.md", "Chapter 2: background"), ("ch3_method.md", "Chapter 3: system and method"),
         ("ch4a_perception.md", "Sections 4.1 and 4.2: data and perception"), ("ch4b_warning.md", "Sections 4.3 and 4.4: warning research"),
         ("ch4c_comparison_a75.md", "Section 4.5: comparison with open-source systems"), ("ch5_deployment.md", "Chapter 5: deployment")]


def moved() -> None:
    out = ["# Appendix C. Detail moved out of the body", "",
           "These tables and passages were cut from the chapters to keep the body short. They are complete and unchanged except for heading numbers, and each part names the section it came from.", ""]
    for i, (f, title) in enumerate(MOVED, start=1):
        p = D / "appendix_moved" / f
        if not p.is_file():
            continue
        out.append(f"## C.{i} {title}")
        out.append("")
        k = 0
        src_lines = read(p).splitlines()
        # captions are numbered Table C.<i>.<n> in order, so no two tables of the appendix share a number;
        # references to a table inside the same file follow the new number
        cap_re = re.compile(r"^(\*\*)?Table (C[\d.]*\d)\.(\*\*)? (.*)")
        relabel: dict[str, str] = {}
        for line in src_lines:
            mc = cap_re.match(line)
            if mc and mc.group(2) not in relabel:
                relabel[mc.group(2)] = f"C.{i}.{len(relabel) + 1}"
        print(f"  C.{i} table labels:", relabel)
        ref_re = re.compile(r"Table (C[\d.]*\d)(?![\d])")
        def fix(m: "re.Match[str]") -> str:
            return "Table " + relabel.get(m.group(1), m.group(1))
        src_lines = [ref_re.sub(fix, ln) if not ln.startswith("#") else ln for ln in src_lines]
        for line in src_lines:
            if line.startswith("# "):
                continue
            if line.startswith("## "):
                k += 1
                title2 = re.sub(r"^C[\w.]*\s+", "", line[3:]).strip()
                out.append(f"### C.{i}.{k} {title2}")
            elif line.startswith("### "):
                out.append("#### " + line[4:])
            else:
                out.append(line)
        out.append("")
    (D / "appendix_C_moved.md").write_text("\n".join(out), encoding="utf-8")
    print("moved: appendix_C_moved.md written")


DISCREPANCIES = [
    ("LaneATT CULane F1", "75.09 in its paper; 75.13 in the CLRNet authors' re-measurement", "75.09 (the paper)"),
    ("Detector GFLOPs of D-d", "8.30 in the 17/11 report; 8.32 in the vault note", "8.3"),
    ("Lyne phone frame rate", "14.87 in the run JSON; 14.84 in the CSV", "14.87"),
    ("Amendment 74 runs", "addendum 74a excludes the first OURS run on 082052 (stopped mid-run without a fan)", "`runtime_74.json` holds six OURS runs with the fan, one per segment, 082052 being the rerun; the mean 13.50 Hz is over these six (Section 5.2)"),
    ("False warnings along the PC-to-phone ladder", "ladder v27 and v28 give different values for the same rungs (different scorers)", "v28; v27 kept in Appendix C"),
    ("KITTI sequence sets", "21 (PC replay), 16 clips (phone replay), 18 (17/11 evaluation, which excluded 0018 and 0019; 21 minus 2 is 19, so the 18 is recorded as in the 17/11 report)", "each use names its set (Section 4.1)"),
    ("Detector effect on TTC", "-0.185 s (D1 vs YOLOv10s, 18 sequences) and +0.070 s (D1 vs the model labelled base, 21 sequences)", "both reported; they are different pairs"),
    ("Student detector mAP50 loss", "0.0555 from the two headline values, 0.0444 under the same script", "0.0444 (same scorer)"),
    ("S0 false warnings per hour", "26.2 (amendment 58 count) and 26.9 (amendment 75 count with gap-filled onsets and all owner labels)", "each table states its count"),
    ("OURS vs OURS_PC claim", "interval 0.6 to 16.3 without batch b3; 0.0 to 16.1 with it", "with b3 (addendum 75h); both shown in Section 4.5"),
    ("Closed-loop false warnings", "1.41 per 10 minutes under the frozen rule; 0.938 after a 30 m range gate chosen on the same episodes", "both reported; the second is post-hoc"),
    ("Label pool, folds, quantisation", "pool 6,920 vs 6,064 frames; 23 vs 33 folds; the quantisation claim holds for 16-bit activations with per-channel weights only", "6,064; 23; the narrower claim"),
    ("OURS app build", "the phone runs record model hashes, not an app commit", "stated as a limitation (Section 6.3)"),
]

NAMING = [
    ("Distance and TTC names", "report name = module name: B1 = D0, V2-M = D1, FUc = D2 with the ground cue, LS-5 = T1, EKF-h = T2, T3 = T2 plus the KLT scale cue; L1, L2 (learned heads), OX-M, OX-S and T-M (learned TTC cues) are research rungs outside the app"),
    ("Local labels", "G1-G4, A1/A2, B1/B2, L1/L2, R0-R30 and V1/V2 name different things in different sections (gates, runs, rungs, levels, ablation rows); each section defines its own"),
    ("S0 / shipped stack", "range v2m, TTC ekf_h, on40 gate and geo_hold lead selection, without a map gate"),
    ("S12 / map gate", "offline OpenStreetMap divided-road gate that suppresses onsets on vehicles across a median"),
    ("on40 gate", "leads farther than 40 m are ignored"),
    ("v2m", "range from the vehicle-size prior and the image height of the box (V2-M)"),
    ("ekf_h", "extended Kalman filter on the log image height, which gives TTC"),
    ("geo_hold", "lead selection inside the ego-lane polygon with a hold on the previous lead"),
    ("D-d", "the phone detector (D-b recipe plus A73 fold-A labels), TFLite fp16 544x960"),
    ("tier A / tier B", "a system run with its own warning rule / with its detections fed into our rule"),
    ("LOSO / ABBA", "leave-one-segment-out selection / on-device test in order A1, B1, B2, A2"),
    ("OURS, OURS_PC, NAIVE", "the shipped pipeline replayed from phone runs / its PC replay in the tier B path / the raw box-scale TTC baseline"),
    ("V1, V2", "ablation variants: OURS phone runs with the corridor lead / OURS_PC runs with the geo_hold lead"),
]


def terms() -> None:
    gl: dict[str, tuple[str, str]] = {}
    for f in sorted((D / "frag").glob("*_glossary.md")):
        for line in read(f).splitlines():
            if line.startswith("|"):
                c = [x.strip() for x in line.strip().strip("|").split("|")]
                if len(c) >= 2 and c[0].lower() not in ("term", "---") and not set(c[0]) <= set("-: "):
                    gl.setdefault(c[0], (c[1], c[2] if len(c) > 2 else ""))
    out = ["# Appendix D. Terms, names and known discrepancies", "", "## D.1 Names used in the body", "",
           "Table D.1. Which internal names appear in the body, and what do they mean?", "", "| Name | Meaning |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in NAMING]
    out += ["", "## D.2 Glossary", "", "Table D.2. What do the other terms of the report mean?", "", "| Term | Definition |", "|---|---|"]
    out += [f"| {t} | {d} |" for t, (d, _) in sorted(gl.items(), key=lambda kv: kv[0].lower())]
    out += ["", "## D.3 Known discrepancies between sources", "",
            "Table D.3. Where did two sources disagree, and which value does the report use?", "", "| Item | The two values | Used in the report |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in DISCREPANCIES]
    (D / "appendix_D_terms.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"terms: {len(gl)} glossary terms")


REPRO = """# Appendix E. Reproduction notes

**Data and code availability.** Table E.1 says what the report releases and what it withholds. The numbers of Section 4.5 can be regenerated from the released score files with `python scripts/ext75/ch4c_tables.py`; no video is needed.

Table E.1. What is released with the report, and what is withheld?

| Item | Status | Reason |
|---|---|---|
| Owner and second-labeller labels, onset tables, score files (`docs/reports/final_RP_data`) | released | contain no images or coordinates |
| Evaluation code (`scripts/ext75`, the check scripts, the build scripts of this report) | released | none |
| Hashes of the model weights (Section 3.5 and this appendix) | released | identify the exact models |
| Model weights | on request | size and licence of third-party parts |
| Raw A73 videos and frames | withheld | faces, plates and routes of other road users |
| GPS and IMU logs | withheld | coordinates of the drive |
| Third-party clones used for the comparison | not copied | public repositories; commits are given below |
| Distance and TTC module results (GitHub branches `ttc/dev-oxs-v13-20261121` and `depth/dev-math-model-20261121`, commit 856e08c8, author Khang) | public repository, not copied | cited by branch and commit; the branch is not merged into `final_RP` |

Table E.2. Which seeds are recorded in the sources?

| Item | Seed | Where |
|---|---|---|
| Lane student training, three seeds compared | 17 chosen; the other two are not stated | Section 3.3 |
| CULane baselines | 17, 29, 43 | Table 4.2.1 |
| Detector D-d | 17 (single seed) | Section 3.5 |
| Range and TTC pipeline studies, bootstrap | 17 (2,000 resamples) | Section 4.2 |
| Comparison bootstrap and page shuffle | 74, 75 (10,000 resamples) | Sections 3.4 and 4.5 |
| Calibration images of the HTP export | 17 (300 CULane images) | Section 5.1 |
| Other training runs (D2 student, brake-light classifier, lane fine-tune) | stated for some runs in the appendix tables, not for the others | Appendix C |

**Code and data.** All code is on branch `final_RP` of the project repository. Numbers of Chapter 4.5 are generated from `docs/reports/final_RP_data/a75_scores/score_reviewed_b3.json` and `a76_scores/score_a76b.json` by `scripts/ext75/ch4c_tables.py`; headline numbers are checked by `scripts/check_numbers.py` against `canonical_numbers.json`. The copies of result files carry their sha256 in `docs/reports/final_RP_data/MANIFEST.json` (Appendix B).

**Protocol.** Every experiment is a key of `docs/reports/app/app_fps_protocol_v1.json` (Appendix A). A rule and a gate are registered before the first number of the experiment; later additions are registered as lettered addenda (for example 75h, which was registered after its numbers had been seen, and says so).

**Statistics.** Paired bootstrap over the 11 test segments with 10,000 resamples and seed 74 or 75 by comparison (2,000 resamples and seed 17 in the pipeline studies of Section 4.2); exact Poisson intervals for rates per hour; Wilson intervals for proportions.

**Versions of the compared systems.** openpilot v0.11.2 (commit 6939d172e85e3b91f16d90cc8de72e8f938cc196), flowpilot (commit 59f5cf3ff0fb5ca7b483b146f3bf4fee30239410), open-adas (commit 4b739267d5da402730fcec697b4c8646f39f8ac1), Lyne-ADAS (commit 09da6dc762e6364ada2c5d7a1a3458cee5bd9ad0), Vehicle-CV-ADAS (d292461aba91b4b3a8fef9231c76f45ede82165a), self-driving-ish (b9f72be7143a20212d33550bd23b54364019820b). The OURS phone runs log the detector model hash d830bc8252d97345cf34e04d77d9d13a1b519c30502f127a8a4192bdbf7e5f8f and the lane model hash 71ff14e11b09022874cb6844ea0f69764b29ff652d28d48015257354c1c7a301; no app commit is recorded.

**Hardware.** Phone: Samsung Galaxy A73 (Snapdragon 778G). PC: one RTX 5060 Ti under WSL for the replays and the latency benchmark; an RTX 4060 and a laptop CPU were used for some timings of Section 4.2.

**Checks run before submission.** `python scripts/check_budget.py` (words, tables, figures per chapter), `python scripts/check_numbers.py` (headline numbers), `python docs/reports/final/capstone_drafts/check_sources.py` (source tags), `python -m pytest tests/ext75 -q` (27 passed, 1 skipped at the time of writing).

**Supplementary media.** Figure 1.2 uses three frames from the side-by-side clips in the project Drive folder `ADAS/final_RP_media/a75_sbs` (`phone_vs_phone_20261004_082052_0055.mp4` at 8.4 s, `phone_vs_phone_20261004_082052_0402.mp4` at 8.4 s, `ourspc_vs_oursphone_20261004_132657_0000.mp4`, right panel, at 14.1 s). Faces and licence plates were blurred with Meta EgoBlur Gen2 (Apache-2.0) by `scripts/egoblur_frames.py`; the raw frames were not kept. Figure 5.4 uses six frames of the screen recording `ADAS/final_RP_media/demo_v2/rec2_v2sound_Screen_Recording_20261126_123219.mp4` (video times 60.0, 48.0, 90.0, 104.5, 120.0 and 115.0 s; the replay starts about 30 s into the recording), cropped to the video area and blurred with EgoBlur Gen2. No video is embedded in the report.

**Not reproducible from the repository.** The raw A73 videos, the raw runs under the owner's drives and the third-party clones are not in git; their results are the copied files listed in Appendix B.
"""


def main() -> None:
    moved()
    references()
    trace()
    terms()
    (D / "appendix_E_repro.md").write_text(REPRO, encoding="utf-8")
    print("repro: written")


if __name__ == "__main__":
    main()
