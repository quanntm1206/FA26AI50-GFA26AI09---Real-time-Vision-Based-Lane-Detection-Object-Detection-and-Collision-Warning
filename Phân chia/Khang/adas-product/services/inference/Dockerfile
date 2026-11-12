# Build context = the product folder:  docker build -f services/inference/Dockerfile -t adas-inference .
#   GPU (default):  docker build -f services/inference/Dockerfile .
#   CPU (CI):       docker build -f services/inference/Dockerfile --build-arg VARIANT=cpu --build-arg BASE=python:3.12-slim .
ARG BASE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
FROM ${BASE}
ARG VARIANT=gpu
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PRODUCT_ROOT=/app \
    MODELS_DIR=/models LANE_ARTIFACTS=/models/lane_artifacts SHARED_DIR=/shared OUT_DIR=/shared/out DATA_DIR=/data

RUN if ! command -v python3 >/dev/null; then \
      apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-pip libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/*; \
    else apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*; fi \
 && python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY services/inference/requirements.txt /tmp/requirements.txt
# torch from the PyTorch index (cu128 for GPU, cpu for CI); the pinned versions are the ones the parity check ran with
RUN if [ "$VARIANT" = "cpu" ]; then \
      pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
      && sed -i 's/^onnxruntime-gpu==/onnxruntime==/' /tmp/requirements.txt; \
    else pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128; fi \
 && pip install -r /tmp/requirements.txt

# onnxruntime-gpu 1.30 links CUDA 13 + cuDNN 9 (torch above brings its own CUDA 12.8 libs); versions = the ones the lane
# CUDA EP was validated with on the dev machine
RUN if [ "$VARIANT" != "cpu" ]; then pip install nvidia-cublas==13.8.0.4 nvidia-cuda-nvrtc==13.4.92       nvidia-cuda-runtime==13.4.92 nvidia-cudnn-cu13==9.27.0.42 nvidia-cufft==12.4.0.43 nvidia-curand==10.4.4.72       nvidia-nvjitlink==13.4.92; fi

# OpenCV (cv2) shared-library deps that neither the CUDA base nor python:slim ships
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 && rm -rf /var/lib/apt/lists/*

COPY vendor /app/vendor
COPY configs /app/configs
COPY scripts/vendor_sync.py /app/scripts/vendor_sync.py
COPY services/inference/app.py services/inference/engine.py /app/services/inference/

RUN useradd --create-home --uid 10001 adas && mkdir -p /shared /models && chown -R adas /shared /app
USER adas
WORKDIR /app/services/inference
EXPOSE 9000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:9000/healthz', timeout=4).status==200 else 1)"
CMD ["python", "-m", "uvicorn", "app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "9000"]
