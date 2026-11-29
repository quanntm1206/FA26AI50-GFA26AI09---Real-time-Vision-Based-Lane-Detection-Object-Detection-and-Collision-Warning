"""W1 / D5 step 6: agent vs human agreement on the blind sample. Reads the human export (blind_page.py) and the agent verdicts.
Reports, on tiles the human answered: raw agreement + Cohen's kappa for (a) the full verdict (10 values) and (b) the binary
"is a new object" (correct / wrong_class vs false_positive / duplicate), each overall and split by the agent's unsure flag,
with a bootstrap 95 % CI (2000, seed 17) over tiles, plus the confusion counts.
  python agreement.py --human d5_blind_v1.json --out D:/FA26AI71_d4/d5/blind_v1/agreement_v1.json"""
import argparse, json, os, random
from collections import Counter
from pathlib import Path

D = Path(r"D:\FA26AI71_d4") if os.name == "nt" else Path("/mnt/d/FA26AI71_d4")


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def stats(pairs, rng):
    if not pairs:
        return {"n": 0}
    boot_a, boot_k = [], []
    for _ in range(2000):
        s = [rng.choice(pairs) for _ in pairs]
        boot_a.append(sum(a == b for a, b in s) / len(s)); k = kappa(s)
        if k is not None:
            boot_k.append(k)
    q = lambda v: [sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1]]
    return {"n": len(pairs), "agreement": sum(a == b for a, b in pairs) / len(pairs), "agreement_ci95": q(boot_a),
            "kappa": kappa(pairs), "kappa_ci95": q(boot_k)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--verdicts", type=Path, default=D / "d5/agent_verdicts_v1.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    hum = {k: v for k, v in json.loads(a.human.read_text(encoding="utf-8"))["answers"].items() if v}
    ag = {}
    for line in open(a.verdicts, encoding="utf-8-sig"):
        if line.strip():
            v = json.loads(line); ag[v["tile"]] = v
    obj = lambda v: "object" if v == "correct" or v.startswith("wrong_class:") else "not_object"
    rng = random.Random(17); res: dict = {"n_human": len(hum)}
    for name, keep in (("all", lambda t: True), ("agent_sure", lambda t: not ag[t]["unsure"]), ("agent_unsure", lambda t: ag[t]["unsure"])):
        ts = sorted(t for t in hum if keep(t))
        res[name] = {"verdict": stats([(ag[t]["verdict"], hum[t]) for t in ts], rng),
                     "is_object": stats([(obj(ag[t]["verdict"]), obj(hum[t])) for t in ts], rng)}
    res["confusion_agent_vs_human"] = {f"{x} -> {y}": c for (x, y), c in
                                       Counter((ag[t]["verdict"], hum[t]) for t in hum).most_common()}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_human", "all")}, indent=1))


if __name__ == "__main__":
    main()
