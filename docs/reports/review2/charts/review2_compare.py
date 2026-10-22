"""Paired frame-bootstrap comparison of score-model files (reuses a73_fold_ap.paired_series_report / _ap).
  python review2_compare.py --left "<glob>" --right NAME="<glob>" [--right ...] --label X --out out.json [--rule-ci-gt0]
Left = the proposed variant (several seeds), each right = a baseline (one or more files). With --rule-ci-gt0 the output
gets `accept = CI(left − first right) entirely > 0` (pre-registered single-fold rule)."""
import argparse, glob, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Phân chia" / "Integration_Triet_Khang" / "machine" / "exp"))
import a73_fold_ap as F  # noqa: E402


def load(pattern, tag):
    docs = []
    for p in sorted(glob.glob(pattern)):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        docs.append({"tag": tag, "seed": d.get("seed") or 0, "per_frame": d.get("per_frame") or [], "file": p,
                     "unjudged": d.get("unjudged"), "precision": d.get("precision"), "recall": d.get("recall"),
                     "precision_bounds": [d.get("precision_unjudged_all_fp"), d.get("precision_unjudged_all_tp")]})
    if not docs:
        raise SystemExit(f"no files for {tag}: {pattern}")
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True); ap.add_argument("--right", action="append", required=True)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--bootstrap", type=int, default=2000); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--rule-ci-gt0", action="store_true")
    a = ap.parse_args()
    docs = load(a.left, "LEFT"); rights = []
    for r in a.right:
        name, pat = r.split("=", 1); docs += load(pat, name); rights.append(name)
    rep = F.paired_series_report(docs, left="LEFT", rights=rights, bootstrap=a.bootstrap, seed=a.seed)
    rep["label"] = a.label
    rep["files"] = {k: [d["file"] for d in docs if d["tag"] == k] for k in ["LEFT"] + rights}
    rep["unjudged"] = {k: [d["unjudged"] for d in docs if d["tag"] == k] for k in ["LEFT"] + rights}
    rep["precision"] = {k: [[d["precision"], d["precision_bounds"]] for d in docs if d["tag"] == k] for k in ["LEFT"] + rights}
    if a.rule_ci_gt0:
        ci = rep["overall"][rights[0]]["left_minus_right"]["ci95"]
        rep["accept"] = bool(ci[0] > 0); rep["rule"] = f"CI95(left − {rights[0]}) entirely > 0 (pre-registered)"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    o = rep["overall"]
    print(a.label, "LEFT AP", round(o["LEFT"]["ap"], 4), {r: (round(o[r]["ap"], 4), o[r]["left_minus_right"]) for r in rights},
          "accept" if rep.get("accept") else "")


if __name__ == "__main__":
    main()
