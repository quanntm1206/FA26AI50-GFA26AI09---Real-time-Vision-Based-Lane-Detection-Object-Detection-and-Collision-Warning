"""Re-run the v6 selection (52) and LODO (53) from the pinned inputs and compare with the committed results.

  /d/adas_work/.venv/Scripts/python.exe scripts/91_verify_reproduce.py

Test D3 is NOT read. Exit code 1 when any compared number differs by more than 1e-9."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtt.config import PROJECT_DIR, RESULTS_DIR, load_config, path_of

TOL = 1e-9


def newest(cfg, name):
    return sorted(path_of(cfg, "outputs").glob(f"*_{name}"))[-1]


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[prefix + k] = float(v)
    return out


def compare(new, ref, keys):
    bad = []
    for k in keys:
        a, b = flat(new).get(k), flat(ref).get(k)
        if a is None or b is None or abs(a - b) > TOL:
            bad.append((k, a, b))
    return bad


def main():
    cfg = load_config()
    py = sys.executable
    pins = json.loads((PROJECT_DIR / "protocols" / "inputs.json").read_text())["pins"]
    env = dict(os.environ)
    for script in ("52_select_v6.py", "53_lodo_v6.py"):
        subprocess.run([py, str(PROJECT_DIR / "scripts" / script)], check=True, env=env, cwd=PROJECT_DIR)
    ref_s = json.loads((RESULTS_DIR / pins["select_v6"] / "select_v6.json").read_text())
    ref_l = json.loads((RESULTS_DIR / pins["lodo_v6"] / "lodo_v6.json").read_text())
    new_s = json.loads((newest(cfg, "select_v6") / "select_v6.json").read_text())
    new_l = json.loads((newest(cfg, "lodo_v6") / "lodo_v6.json").read_text())
    keys_s = [k for k in flat(ref_s["val"]) if k.endswith(".est")]
    bad = compare(new_s["val"], ref_s["val"], keys_s) + compare(new_s["params"], ref_s["params"], list(flat(ref_s["params"])))
    bad += compare(new_l["folds"], ref_l["folds"], [k for k in flat(ref_l["folds"]) if k.endswith(".est")])
    if new_s["cand"] != ref_s["cand"]:
        bad.append(("cand", new_s["cand"], ref_s["cand"]))
    n = len(keys_s) + len(flat(ref_s["params"])) + len([k for k in flat(ref_l["folds"]) if k.endswith(".est")])
    print(f"compared {n} numbers + CAND: {'ALL MATCH' if not bad else f'{len(bad)} DIFFER'}")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
