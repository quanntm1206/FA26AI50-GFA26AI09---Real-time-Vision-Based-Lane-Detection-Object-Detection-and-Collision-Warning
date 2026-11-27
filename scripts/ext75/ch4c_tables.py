"""Chapter 4c tables from the final score files (addendum 75h): Tables 6, 6b, 6c, 6d, 6e, 6f, 6g as markdown.

Primary files: score_reviewed_b3.json (A73, CARLA) and score_a76b.json (ablation), both with ALL owner labels (addendum 75h).
Sensitivity files: score_reviewed.json (reviewed labels, no b3), score_full.json (unreviewed second half).

  python scripts/ext75/ch4c_tables.py --patch docs/reports/final/capstone_drafts/ch4c_comparison_a75.md   # replace the table blocks in place
  python scripts/ext75/ch4c_tables.py                                                                   # print the tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "docs/reports/final_RP_data"


def load(p: str) -> dict:
    return json.loads((DATA / p).read_text(encoding="utf-8"))


f1 = lambda x: f"{x:.1f}"
ci = lambda v: f"{v[0]:.1f} to {v[1]:.1f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def build() -> dict[str, str]:
    fin, rev, unr = load("a75_scores/score_reviewed_b3.json"), load("a75_scores/score_reviewed.json"), load("a75_scores/score_full.json")
    ab, ab_a = load("a76_scores/score_a76b.json"), load("a76_scores/score_a76a.json")
    S = fin["systems"]
    t: dict[str, str] = {}
    order = [("OURS", "OURS (shipped)"), ("OURS_PC", "OURS_PC (tier B)"), ("OP", "OP (tier B)"), ("FP", "FP (tier B)"), ("LYNE", "LYNE (tier B)"),
             ("VCA", "VCA (tier B)"), ("SDI", "SDI (tier B)"), ("LYNE_A", "LYNE_A (tier A)"), ("VCA_A", "VCA_A (tier A)"), ("OADAS_A", "OADAS_A (tier A)")]
    rows = []
    for k, l in order:
        a = S[k]["a73"]; s = a["secondary_75d"]
        rows.append([l, f1(a["l1_false_per_h_pess"]["value"]), f1(a["l1_false_per_h_opt"]["value"]), f1(a["l1_false_per_h_est"]),
                     ci(a["l1_false_per_h_pess"]["poisson95"]), str(a["valid_threats_caught"]), f1(s["nuisance"]["per_h_est"]), f"{s['strict_ppv']['value']:.2f}"])
    t["6"] = table(["System", "Pessimistic", "Optimistic", "Estimate", "Poisson 95 % (pessimistic)", "Valid-threat onsets", "Nuisance per hour (75d)", "Strict PPV (75d)"], rows)
    rows = []
    for k, l in [("PHONE_OURS", "PHONE_OURS (phone)"), ("PHONE_NAIVE", "PHONE_NAIVE (phone)"), ("LYNE_PHONE", "LYNE_PHONE (phone)")]:
        a = S[k]["a73"]; s = a["secondary_75d"]
        rows.append([l, f1(a["l1_false_per_h_pess"]["value"]), f1(a["l1_false_per_h_opt"]["value"]), f1(a["l1_false_per_h_est"]), str(s["unlabelled_onsets"]),
                     str(a["valid_threats_caught"]), f1(s["nuisance"]["per_h_est"]), f"{s['strict_ppv']['value']:.2f}"])
    t["6b"] = table(["System (6 segments)", "Pessimistic", "Optimistic", "Estimate", "Unlabelled onsets", "Valid-threat onsets", "Nuisance per hour (75d)", "Strict PPV (75d)"], rows)
    P, PE = fin["paired_OURS_minus"], fin["paired_OURS_minus_est"]
    rows = []
    for k in ["OURS_PC", "OP", "FP", "LYNE", "VCA", "SDI", "LYNE_A", "VCA_A", "OADAS_A", "PHONE_NAIVE", "PHONE_OURS", "LYNE_PHONE"]:
        p, e = P[k], PE[k]
        rows.append([k, str(p["segments"]), f"{f1(p['l1_invalid']['point'])} ({ci(p['l1_invalid']['ci95'])})", ci(p["l1_invalid_opt"]["ci95"]), ci(e["l1_est_diff_ci95"]),
                     p["l1_claim"], f"{p['valid_caught_diff']['point']:.0f} ({p['valid_caught_diff']['ci95'][0]:.0f} to {p['valid_caught_diff']['ci95'][1]:.0f})"])
    t["6c"] = table(["System b", "Segments", "OURS minus b, pessimistic (95 % CI)", "CI optimistic", "CI estimate", "Claim on false level >= 1 per hour",
                     "Valid-threat onsets, OURS minus b (95 % CI)"], rows)
    rows = []
    for k in ["OURS", "OURS_PC", "OP", "FP", "LYNE", "VCA", "SDI"]:
        cells = []
        for d in (unr, rev, fin):
            a = d["systems"][k]["a73"]
            cells.append((a["l1_false_per_h_est"], a["valid_threats_caught"], a["secondary_75d"]["strict_ppv"]["value"]))
        rows.append([k, " / ".join(f"{c[0]:.1f}" for c in cells), " / ".join(str(c[1]) for c in cells), " / ".join(f"{c[2]:.2f}" for c in cells)])
    t["6d"] = table(["System", "False level >= 1 per hour (estimate): unreviewed / reviewed / reviewed + b3", "Valid-threat onsets: unreviewed / reviewed / reviewed + b3",
                     "Strict PPV: unreviewed / reviewed / reviewed + b3"], rows)
    names = [("OURS", "OURS (shipped; PC mirror of the app on the phone logs; geo_hold lead)"), ("V1_OURS_corridor", "V1: OURS on the phone logs, lead = 1.75 m corridor"),
             ("OURS_PC", "OURS_PC (PC runs, corridor lead)"), ("V2_OURS_PC_geo_hold_lanes", "V2: OURS_PC runs, lead = geo_hold + lane polygon")]
    rows = []
    for k, l in names:
        a = ab["systems"][k]; s = a["secondary_75d"]
        rows.append([l, str(a["onsets"]), str(a["unlabelled_onsets"]), str(s["invalid"] + s["unlabelled_onsets"]), str(a["valid_threats_caught"]),
                     f1(a["l1_false_per_h_pess"]["value"]), f1(a["l1_false_per_h_opt"]["value"]), f1(a["l1_false_per_h_est"]), f1(a["aud_false_per_h_est"]), f"{s['strict_ppv']['value']:.2f}"])
    t["6f"] = table(["Row", "Onsets", "Unlabelled", "Invalid (pessimistic)", "Valid-threat onsets", "False L1 per hour, pess.", "opt.", "est.", "False audible per hour, est.", "Strict PPV"], rows)
    pn = [("OURS_minus_V1_OURS_corridor", "OURS - V1 (lead rule changed on the phone logs)"), ("OURS_PC_minus_V2_OURS_PC_geo_hold_lanes", "OURS_PC - V2 (lead rule changed on the PC runs)"),
          ("OURS_minus_V2_OURS_PC_geo_hold_lanes", "OURS - V2 (same lead rule, other perception)"), ("V1_OURS_corridor_minus_OURS_PC", "V1 - OURS_PC (same lead rule, other perception)"),
          ("OURS_minus_OURS_PC", "OURS - OURS_PC (everything differs)")]
    rows = []
    for k, l in pn:
        x = ab["paired"][k]
        rows.append([l, ci(x["l1_invalid"]["ci95"]), ci(x["l1_invalid_opt"]["ci95"]), x["l1_claim"], x["aud_claim"],
                     f"{x['valid_caught_diff']['point']:.0f} ({x['valid_caught_diff']['ci95'][0]:.0f} to {x['valid_caught_diff']['ci95'][1]:.0f})"])
    t["6g"] = table(["Pair (a - b)", "95 % CI of false L1 per hour, pessimistic", "optimistic", "Claim, false L1 per hour", "Claim, false audible per hour", "Valid-threat onsets, a - b (95 % CI)"], rows)
    rows = []
    for k in [k for k in S if S[k].get("carla")]:
        c = S[k]["carla"]; i = c["imminent_LBRAKE_REVEAL_CUTIN"]; n = c["NHTSA"]
        rows.append([k, str(i["n"]), f"{i['warned_l1']:.2f}", f"{i['median_lead_l1_s']:.1f}", f"{i['warned_aud']:.2f}", f"{i['median_lead_aud_s']:.1f}",
                     f"{i['G2_l1_ge_2s']:.2f}", f"{i['G1_aud_ge_1p2s']:.2f}", f"{c['PED']['warned_l1']:.2f}", n["OVERALL"]])
    t["6e"] = table(["System", "Warnable episodes", "Level 1 warned before impact", "Median lead L1 (s)", "Audible warned", "Median lead audible (s)", "Level 1 >= 2.0 s (G2)",
                     "Audible >= 1.2 s (G1)", "Pedestrian level 1 warned", "NHTSA overall"], rows)
    return t


CAPTION = {"6": "Table 6.", "6b": "Table 6b.", "6c": "Table 6c.", "6d": "Table 6d.", "6e": "Table 6e.", "6f": "Table 6f.", "6g": "Table 6g."}


def patch(path: Path, tables: dict[str, str]) -> None:
    raw = open(path, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.replace("\r\n", "\n").split("\n")
    for key, cap in CAPTION.items():
        i = next(n for n, l in enumerate(lines) if l.startswith(cap))
        j = i + 1
        while not lines[j].startswith("|"):
            j += 1
        k = j
        while k < len(lines) and lines[k].startswith("|"):
            k += 1
        lines[j:k] = tables[key].split("\n")
    open(path, "w", encoding="utf-8", newline="").write(nl.join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=Path)
    a = ap.parse_args()
    T = build()
    if a.patch:
        patch(a.patch, T)
        print("patched", a.patch)
    else:
        for k, v in T.items():
            print(f"### Table {k}\n{v}\n")
