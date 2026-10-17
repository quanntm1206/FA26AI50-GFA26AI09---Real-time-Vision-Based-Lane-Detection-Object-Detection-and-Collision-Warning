# ttc_proof

Matched-FA FCW rule ablation (A0-A5) for proving scale-TTC (E4) usefulness.

## Commands
`ash
# from repo with PYTHONPATH including machine/exp and runtime
python -c "from ttc_proof.run_ttc_proof import main; main(['all-offline'])"
python -m pytest -q gates/tests/test_ttc_proof.py
`

Phases: synth, repro-gate, calib, test, sensitivity, c1, ccd-prep, ccd-eval, inputs-manifest.

## Data
Expect real crash captures under D:/adas_rtx4060/ttc_proof/data/ after upload to Drive 
esults/crash_v2_20261016/.
Until then, synthetic_v1 drives the smoke pipeline only.
