"""amendment 14 step 5: app asset assets/d5_v13.json for the Kotlin D5 port, from Khang's v13 deploy bundle (Distance_TTC_v2
results/v13_deploy): ladder_params.json (D4 parameters), priors_near_v2m.json (z_hint priors), deploy.json ekf_params and depth block,
plus the sha256 of every source file and the git head of the bundle checkout. Values are copied, not changed.

  python scripts/phone/make_d5_asset.py --dtt D:/FA26AI71_pipe/Distance_TTC_v2 --out apps/android/app/src/proto/assets/d5_v13.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--dtt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    b = a.dtt / "results" / "v13_deploy"
    dep = json.loads((b / "deploy.json").read_text(encoding="utf-8"))
    lad, pri = b / dep["ladder_params"], b / dep["priors_json"]
    head = subprocess.run(["git", "-C", str(a.dtt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"about": "D5 depth (dtt.v13.online.OnlineDepth mode math) parameters, copied from the v13 deploy bundle",
           "ladder": json.loads(lad.read_text(encoding="utf-8")), "priors": json.loads(pri.read_text(encoding="utf-8")),
           "ekf_params": dep["ekf_params"], "depth": dep["depth"],
           "sources": {"dtt_head": head, "deploy.json": sha(b / "deploy.json"), lad.name: sha(lad), pri.name: sha(pri)}}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "bytes": a.out.stat().st_size, **out["sources"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
