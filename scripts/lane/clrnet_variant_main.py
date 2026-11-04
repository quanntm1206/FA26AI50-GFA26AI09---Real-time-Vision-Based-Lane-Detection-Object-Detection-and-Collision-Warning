"""Runs CLRNet's main.py with a lane_curve_protocol_v1 variant patched in (scripts/lane/clrnet_variants.py).

  CLRNET_VARIANT=laneiou python scripts/lane/clrnet_variant_main.py <clrnet repo>/main.py <config> --gpus 0 --seed 17 ...
Called through scripts/run_seeded_python.py by scripts/train_official_lane.sh --variant.
"""
import os
import runpy
import sys
from pathlib import Path

main_py = Path(sys.argv[1]).resolve()
sys.argv = [str(main_py)] + sys.argv[2:]
sys.path.insert(0, str(main_py.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clrnet_variants  # noqa: E402

variant = os.environ["CLRNET_VARIANT"]
clrnet_variants.install(variant)
print(f"[clrnet_variant_main] variant={variant} installed", flush=True)
runpy.run_path(str(main_py), run_name="__main__")
