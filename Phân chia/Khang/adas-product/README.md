# adas-product (Task 3 backend)

Inference service (port 9000, FastAPI, vendored ADAS pipeline) and gateway (port 8000, Swagger at /docs).

- `scripts/vendor_sync.py` writes `vendor/` from pinned commits (`git show`); `--check` verifies it.
- `configs/pipeline.yaml`: ADAS config@009d7c4, paths from env (MODELS_DIR, LANE_ARTIFACTS, DATA_DIR, OUT_DIR), FUc on.
- Models are not in git: mount them at MODELS_DIR (`object/yolov8s_best.pt`, `object/d1_rfs_960.onnx`,
  `marking_c16_ensemble.onnx`, `lane_onnx/clrnet-r18.onnx`, plus `lane_artifacts/`).
- Tests: `pip install -r requirements-dev.txt; pytest -q` (CPU, no models; `-m models` with MODELS_DIR + DATA_DIR set).
- Parity vs the original pipeline: `scripts/parity_check.py` (see its docstring); results in `results/`.
