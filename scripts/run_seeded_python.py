#!/usr/bin/env python3
"""Seed Python/NumPy/PyTorch before executing an unmodified upstream script."""

from __future__ import annotations

import argparse
import os
import random
import runpy
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.args[1:] if args.args[:1] == ["--"] else args.args
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    try:
        import numpy as np

        np.random.seed(args.seed)
        # imgaug 0.4.0 still imports the removed NumPy alias during CLRNet augmentation.
        if "bool" not in np.__dict__:
            np.bool = np.bool_
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    except ImportError:
        pass
    script = Path(args.script).resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
