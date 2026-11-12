# Twin of run_loadtest.sh: all logic lives in run_loadtest.py.
$py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
& $py (Join-Path $PSScriptRoot 'run_loadtest.py') @args
exit $LASTEXITCODE
