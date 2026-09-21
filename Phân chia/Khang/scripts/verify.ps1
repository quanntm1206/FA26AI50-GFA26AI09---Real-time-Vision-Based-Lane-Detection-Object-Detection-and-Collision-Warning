[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $env:PYTHONPATH = Join-Path $root 'src'
    $env:PYTHONIOENCODING = 'utf-8'

    python -m pytest -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    python -m compileall -q src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    python -c "import json,pathlib; [json.loads(p.read_text(encoding='utf-8')) for root in ('configs','notebooks') for p in pathlib.Path(root).rglob('*') if p.suffix in ('.yaml','.ipynb')]"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    python -c "from pathlib import Path; from adas_baselines.notebook_smoke import run_notebook; results=[run_notebook(p) for p in sorted(Path('notebooks').glob('*.ipynb'))]; print(f'Notebook smoke: {len(results)} passed')"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

