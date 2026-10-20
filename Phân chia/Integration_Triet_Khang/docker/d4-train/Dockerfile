# D4 fine-tune image. Build context is the repo root (no data, no weights).
# Exact command, from the repo root, after `git rev-parse HEAD`:
#   docker build --build-arg GIT_COMMIT=<full sha> -f "Phân chia/Integration_Triet_Khang/docker/d4-train/Dockerfile" -t fa26ai71-d4:<12-char sha> .
# Digest pinned 2026-10-20 (docker pull python:3.11-slim-bookworm) so both machines build the same base.
FROM python:3.11-slim-bookworm@sha256:0a310eeecf4e1f5a0743f9a6520c90c88d089c903ca5fd283f501e3a805f5f89

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        git \
    && rm -rf /var/lib/apt/lists/*

# Flaky networks: large CUDA wheels sometimes arrive corrupted (pip hash check fails) -> just re-run the build.
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

# Requirements copied alone so the torch/pip layer stays cached when only source changes.
COPY ["Phân chia/Integration_Triet_Khang/env/requirements-integration.txt", "/tmp/requirements-integration.txt"]

RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir -r /tmp/requirements-integration.txt

COPY src/ /repo/src/
COPY ["Phân chia/Integration_Triet_Khang/", "/repo/Phân chia/Integration_Triet_Khang/"]

WORKDIR /repo

ARG GIT_COMMIT=unknown
RUN printf '%s\n' "$GIT_COMMIT" > /repo/GIT_COMMIT
