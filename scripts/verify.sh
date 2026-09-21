#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8

python -m pytest -q
python -m compileall -q src
python -c "import json,pathlib; [json.loads(p.read_text(encoding='utf-8')) for root in ('configs','notebooks') for p in pathlib.Path(root).rglob('*') if p.suffix in ('.yaml','.ipynb')]"
python -c "from pathlib import Path; from adas_baselines.notebook_smoke import run_notebook; results=[run_notebook(p) for p in sorted(Path('notebooks').glob('*.ipynb'))]; print(f'Notebook smoke: {len(results)} passed')"
