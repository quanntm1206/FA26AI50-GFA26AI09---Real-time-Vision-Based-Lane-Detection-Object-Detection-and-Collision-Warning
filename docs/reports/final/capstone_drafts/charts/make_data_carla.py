"""Build charts/data_carla.csv for Fig. 4.B2 from the CARLA closed-loop summary JSONs named in WRITING_BRIEF.md.

Columns: variant, n, avoided, rate, cp_lower, fa_per_10min, ci_low, ci_high, src
Values are copied from the sources. cp_lower is copied when the source has it (cv21c, cv21d);
for rows where the source holds only a Wilson interval (v1) or nothing (34/34), it is computed:
Clopper-Pearson lower bound = Beta.ppf(0.025; k, n-k+1) (k=0 -> 0), inputs n and k from the source.
"""
import csv
import json
from pathlib import Path

from scipy.stats import beta

OUT = Path("E:/wt_report_drafts/docs/reports/final/capstone_drafts/charts/data_carla.csv")
Q = "E:/FA26AI71_Quan/artifacts/crash_eval_20261016/"
G = "G:/My Drive/ADAS/results/crash_v21_20261019/"


def load(p):
    with open(p, encoding="utf-8-sig") as fh:
        return json.load(fh)


def cp_lower(k, n):
    return 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))


v1 = load(Q + "crash_summary_v2.json")
v1_rear = v1["test_highway_b1.0"]["summary"]["REAR_le50"]
v1_fa = v1["fa_carla_v2"]
s3 = load(Q + "score3_test_highway_b1.0.json")
s3_rear = s3["summary"]["REAR_le50"]["denom_conservative"]
c = load(G + "summaries/cv21c_summary.json")
c_rear = c["REAR_le50"]["conservative"]
c_fa = c["FA_pooled"]
d = load(G + "summaries/cv21d_summary.json")
d_rear = d["REAR_le50"]["conservative"]
d_fa = d["FA_pooled"]
d_hw = d["sys_pass2"]
ho = load(G + "mix/p1_fa_holdout_E4R30.json")

rows = []


def add(variant, n, k, rate, cpl, fa, lo, hi, src):
    rows.append(dict(variant=variant, n=n, avoided=k, rate=rate, cp_lower=cpl,
                     fa_per_10min=fa, ci_low=lo, ci_high=hi, src=src))


add("v1 Town04, scoring v2 (rear<=50)", v1_rear["n"], v1_rear["avoided"], v1_rear["avoid_rate"],
    cp_lower(v1_rear["avoided"], v1_rear["n"]),
    v1_fa["per_10min"], v1_fa["ci95_per_10min"][0], v1_fa["ci95_per_10min"][1],
    Q + "crash_summary_v2.json#test_highway_b1.0.summary.REAR_le50 ; fa_carla_v2")
add("v1 Town04, amendment-3 rescoring (rear<=50)", s3_rear["n"], s3_rear["avoided"], s3_rear["avoid_rate"],
    cp_lower(s3_rear["avoided"], s3_rear["n"]),
    v1_fa["per_10min"], v1_fa["ci95_per_10min"][0], v1_fa["ci95_per_10min"][1],
    Q + "score3_test_highway_b1.0.json#summary.REAR_le50.denom_conservative ; crash_summary_v2.json#fa_carla_v2")
add("v2.1 Town13 cv21c (capture defect)", c_rear["n"], c_rear["avoided"], c_rear["avoid_rate"], 0.0,
    c_fa["per_10min"], c_fa["ci95_per_10min"][0], c_fa["ci95_per_10min"][1],
    G + "summaries/cv21c_summary.json#REAR_le50.conservative ; FA_pooled")
add("v2.1 Town13 cv21d, frozen E4 FA + fixed capture", d_rear["n"], d_rear["avoided"], d_rear["avoid_rate"],
    d_rear["cp_lower"], c_fa["per_10min"], c_fa["ci95_per_10min"][0], c_fa["ci95_per_10min"][1],
    G + "summaries/cv21d_summary.json#REAR_le50.conservative ; cv21c_summary.json#FA_pooled (E4 FA of the same 20 episodes)")
add("v2.1 Town13 cv21d + R30 (post-hoc, full pool)", d_rear["n"], d_rear["avoided"], d_rear["avoid_rate"],
    d_rear["cp_lower"], d_fa["per_10min"], d_fa["ci95_per_10min"][0], d_fa["ci95_per_10min"][1],
    G + "summaries/cv21d_summary.json#REAR_le50.conservative ; FA_pooled")
add("R30 tune half (10 episodes)", "", "", "", "",
    ho["tune_E4_R30"]["per_10min"], ho["tune_E4_R30"]["ci95_per_10min"][0], ho["tune_E4_R30"]["ci95_per_10min"][1],
    G + "mix/p1_fa_holdout_E4R30.json#tune_E4_R30")
add("R30 holdout half (10 episodes)", "", "", "", "",
    ho["holdout_E4_R30"]["per_10min"], ho["holdout_E4_R30"]["ci95_per_10min"][0], ho["holdout_E4_R30"]["ci95_per_10min"][1],
    G + "mix/p1_fa_holdout_E4R30.json#holdout_E4_R30")
add("cv21d highway pass-2, all families (34)", d_hw["n"], d_hw["n_avoided"], d_hw["n_avoided"] / d_hw["n"],
    cp_lower(d_hw["n_avoided"], d_hw["n"]), "", "", "",
    G + "summaries/cv21d_summary.json#sys_pass2")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["variant", "n", "avoided", "rate", "cp_lower", "fa_per_10min", "ci_low", "ci_high", "src"])
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(OUT)
for r in rows:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "src"})
