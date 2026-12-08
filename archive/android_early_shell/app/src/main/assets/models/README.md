# Deployment model assets

The research APK intentionally ships without placeholder predictions.

After validation/export freeze, place the selected ONNX files at:

- `object_detector.onnx`
- `lane_detector.onnx`

Until both files and a valid calibration profile are present, metric warnings
remain disabled and the UI displays null values.

Use `scripts/stage_android_lane_model.py` to stage the frozen UFLD-R18 fallback
with a verified hash. A lane-only manifest enables live lane smoke testing while
the global runtime remains `DEGRADED`; it does not permit `READY` until the
detector asset, calibration and fresh full-pipeline output are also valid.

For a full build, do not pass an unverified ONNX file by itself. Supply Triết's
shared `RunManifest` through `--detector-run-manifest`. The manifest must be
frozen from validation, declare that test was not used for selection, and bind
the `model`, `config`, and `decoder_spec` artifacts by SHA-256. The decoder spec
must emit `xyxy` boxes restored to `original_image_pixels`.

```powershell
python scripts/stage_android_lane_model.py `
  --deployment-manifest "$env:QUAN_ARTIFACT_ROOT\lane\step_b\20260928\deployment_manifest.json" `
  --role fallback `
  --assets-root "android\app\src\main\assets\models" `
  --detector-run-manifest "$env:TRIET_ARTIFACT_ROOT\detection\final\run_manifest.json" `
  --report "$env:QUAN_ARTIFACT_ROOT\lane\android\staging_report.json"
```

`--detector-onnx` is only an optional consistency check against that manifest;
using it without `--detector-run-manifest` fails closed.
