CLRNet-R18 ONNX for ADAS Proto (lane model option).

Expected file: clrnet-r18.onnx
SHA-256: a6f17c53c9da9046323502399e3b6f126623f724295f3fdca4c0c05d68c9f2d4
(source: clrnet_bestval_20260928_r4 export)

Proto flavor includes this directory via sourceSets proto assets.srcDir(src/marking2/assets).
ONNX binaries are gitignored (**/*.onnx); place/link the file here for device builds.
If missing, Proto falls back to UFLD (models/lane_detector.onnx from main assets).
