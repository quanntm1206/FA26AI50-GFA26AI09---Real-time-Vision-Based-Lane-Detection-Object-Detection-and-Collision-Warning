#!/bin/bash
# Separate venv for the TFLite fp16 export + TFLite val (the train venv is left untouched).
# ultralytics 8.4.82 = last release where format='tflite' goes torch -> ONNX -> onnx2tf -> *_float16.tflite
# (8.4.83+ redirects tflite to LiteRT, FP32/INT8 only). CPU torch is enough: export and TFLite val run on CPU.
set -eu
V=~/e5_export_venv
python3.11 -m venv $V
$V/bin/pip install -q --upgrade pip
$V/bin/pip install -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cpu
$V/bin/pip install -q "ultralytics==8.4.82"
# let Ultralytics pull its own pinned export deps (onnx2tf, tensorflow, ...) through a tiny smoke export
cd /tmp && $V/bin/python -c "from ultralytics import YOLO; YOLO('$HOME/e5_weights/yolo11n.pt').export(format='tflite', half=True, imgsz=64)"
$V/bin/python -c "import ultralytics, tensorflow as tf, torch; print('export venv', ultralytics.__version__, tf.__version__, torch.__version__)"
