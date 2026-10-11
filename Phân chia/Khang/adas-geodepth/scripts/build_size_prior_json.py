"""Write fusion/size_prior_v1.json (handoff FUS-01) from the fitted KITTI-train priors.

Usage: python scripts/build_size_prior_json.py [--priors-key priors_split_day]
"""
from __future__ import annotations

import argparse
import json

from geodepth.config import PROJECT_ROOT, paths
from geodepth.integration.size_prior_export import build_size_prior
from geodepth.io import new_run_dir, run_path, update_runs, write_json

KITTI = ("KITTI Object 3D box labels, train split = calibration group g0 (Geiger et al., CVPR 2012, "
         "https://www.cvlibs.net/datasets/kitti/eval_object.php), statistics by adas-geodepth scripts/fit_priors.py run {run}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors-key", default="priors_split_day")
    args = ap.parse_args()
    pdir = run_path(args.priors_key)
    pri = json.loads((pdir / "priors.json").read_text(encoding="utf-8"))
    tmpl = json.loads((paths()["handoff_root"] / "Phân chia" / "Integration_Triet_Khang" / "contracts" /
                       "size_prior_v1.template.json").read_text(encoding="utf-8"))
    out = build_size_prior(tmpl, pri["priors"], pri["type_priors"], kitti_citation=KITTI.format(run=pdir.name))
    run = new_run_dir(paths()["outputs"], "size_prior_v1")
    write_json(run / "size_prior_v1.json", out)
    update_runs(PROJECT_ROOT / "configs" / "runs.yaml", "size_prior_v1", run)
    print(run)


if __name__ == "__main__":
    main()
