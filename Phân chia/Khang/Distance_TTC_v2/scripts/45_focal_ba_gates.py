"""v5b gates from the outputs of scripts/44_focal_ba.py (no new estimation).

  python scripts/45_focal_ba_gates.py

G2b, G6b from the latest focal_ba_test; G4b from the latest focal_ba_test_s<scale> / _crop<px> runs; paired comparison
with the v5 two-view result (latest focal_eval).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, load_config, out_dir, path_of, write_json  # noqa: E402


def latest(outputs, suffix, name):
    c = sorted(p for p in outputs.glob(f"*_{suffix}") if p.name.endswith(suffix))
    return json.loads((c[-1] / name).read_text(encoding="utf-8")), str(
        c[-1]
    ) if c else (None, None)


def main():
    cfg = load_config()
    fc = cfg["v5_focal"]
    eq = fc["equivariance"]
    g = fc["gates"]
    proto = json.loads(
        (PROJECT_DIR / "protocols" / "protocol_v5b_ba.json").read_text(encoding="utf-8")
    )
    outputs = path_of(cfg, "outputs")
    base, base_dir = latest(outputs, "focal_ba_test", "focal_ba.json")
    v5, v5_dir = latest(outputs, "focal_eval", "focal_eval.json")
    seqs = base["seqs"]
    ok = {s: v for s, v in seqs.items() if v["status"] == "ok"}
    err = {s: abs(v["rel_err_f"]) for s, v in ok.items()}
    res = {"protocol": proto["status"], "base": base_dir, "v5": v5_dir}
    res["G2b"] = {
        "coverage": [len(ok), len(seqs)],
        "abs_rel": err,
        "median": float(np.median(list(err.values()))) if err else None,
        "worst": float(max(err.values())) if err else None,
    }
    res["G2b"]["pass"] = bool(
        err
        and res["G2b"]["median"] <= g["g2_seq_median_rel"]
        and res["G2b"]["worst"] <= g["g2_seq_worst_rel"]
    )

    # G6b
    lo, hi = proto["g6_groups"]["low_f"], proto["g6_groups"]["high_f"]
    a = np.array([v["f"] for v in ok.values() if round(v["true_f"], 1) == lo])
    b = np.array([v["f"] for v in ok.values() if round(v["true_f"], 1) == hi])
    if len(a) >= 2 and len(b) >= 2:
        rng = np.random.default_rng(fc["seed"])
        d = [
            rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
            for _ in range(fc["bootstrap_n"])
        ]
        ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        res["G6b"] = {
            "diff_mean": float(a.mean() - b.mean()),
            "ci95": ci,
            "n_low": len(a),
            "n_high": len(b),
            "pass": ci[1] < 0,
        }
    else:
        res["G6b"] = {"n_low": len(a), "n_high": len(b), "pass": None}

    # G4b: the first 3 ok sequences in list order
    eq_seqs = [s for s in seqs if s in ok][:3]
    g4 = {"seqs": eq_seqs, "scales": {}, "crop": None}
    passes = []
    for s_ in eq["scales"]:
        try:
            r, d_ = latest(outputs, f"focal_ba_test_s{s_}", "focal_ba.json")
        except (IndexError, FileNotFoundError):
            g4["scales"][str(s_)] = "not run"
            passes.append(None)
            continue
        dev = {
            q: (r["seqs"][q]["f"] / (s_ * ok[q]["f"]) - 1)
            if r["seqs"].get(q, {}).get("status") == "ok"
            else None
            for q in eq_seqs
        }
        g4["scales"][str(s_)] = {"dir": d_, "dev": dev}
        passes.append(
            all(v is not None and abs(v) <= eq["max_scale_dev"] for v in dev.values())
        )
    try:
        r, d_ = latest(outputs, f"focal_ba_test_crop{eq['crop_px']}", "focal_ba.json")
        dev = {}
        for q in eq_seqs:
            v = r["seqs"].get(q, {})
            dev[q] = (
                {"f": v["f"] / ok[q]["f"] - 1, "cx_shift": v["cx"] - ok[q]["cx"]}
                if v.get("status") == "ok"
                else None
            )
        g4["crop"] = {"dir": d_, "dev": dev}
        passes.append(
            all(
                v is not None
                and abs(v["f"]) <= eq["max_scale_dev"]
                and abs(v["cx_shift"] + eq["crop_px"]) <= eq["max_cx_dev_px"]
                for v in dev.values()
            )
        )
    except (IndexError, FileNotFoundError):
        g4["crop"] = "not run"
        passes.append(None)
    g4["pass"] = None if (None in passes or len(eq_seqs) < 3) else all(passes)
    res["G4b"] = g4

    # paired comparison with v5 two-view
    pair = {}
    for s, v in seqs.items():
        t = v5["tracking"].get(s, {}).get("twoview", {})
        pair[s] = {
            "true_f": v["true_f"],
            "ba": {
                "status": v["status"],
                "f": v["f"],
                "rel_err_f": v["rel_err_f"],
                "n_ok": v["n_ok"],
                "n_windows": v["n_windows"],
            },
            "twoview": {
                "status": t.get("status"),
                "f": t.get("f"),
                "rel_err_f": t.get("rel_err_f"),
            },
        }
    both = [
        s
        for s, p in pair.items()
        if p["ba"]["status"] == "ok" and p["twoview"]["status"] == "ok"
    ]
    res["paired"] = {
        "per_seq": pair,
        "both_ok": both,
        "coverage_ba": len(ok),
        "coverage_twoview": sum(p["twoview"]["status"] == "ok" for p in pair.values()),
    }
    res["gates"] = {
        k: (
            "PASS"
            if res[k]["pass"]
            else ("NOT EVALUATED" if res[k]["pass"] is None else "FAIL")
        )
        for k in ("G2b", "G4b", "G6b")
    }
    out = out_dir(cfg, "focal_ba_gates")
    write_json(out / "focal_ba_gates.json", res, cfg, seed=fc["seed"])
    print(
        json.dumps({k: res[k] for k in ("gates", "G2b", "G6b")}, indent=1, default=str)
    )
    print("G4b", json.dumps(g4, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
