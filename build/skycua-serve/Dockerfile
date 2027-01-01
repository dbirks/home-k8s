# SkyCUA-27B inference server (Accio-org/SkyCUA + quantized_backbone.patch for NVFP4/FP8/MXFP4).
# Built by .github/workflows/build-skycua-serve.yaml.
ARG BASE_IMAGE=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04
FROM ${BASE_IMAGE}

ARG SKYCUA_REV=41490cd327296e3fdfae4b166487cea679f2cfa6
ENV DEBIAN_FRONTEND=noninteractive \
    UV_HTTP_TIMEOUT=600 \
    UV_LINK_MODE=copy \
    PATH="/opt/skycua/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      git \
      ninja-build \
      python3.12 \
      python3.12-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN git clone --depth 1 https://github.com/Accio-org/SkyCUA.git /workspace/SkyCUA \
 && cd /workspace/SkyCUA \
 && if [ "$(git rev-parse HEAD)" != "${SKYCUA_REV}" ]; then \
      git fetch --depth 1 origin "${SKYCUA_REV}" && git checkout "${SKYCUA_REV}"; \
    fi

COPY quantized_backbone.patch /tmp/quantized_backbone.patch
RUN cd /workspace/SkyCUA \
 && git apply /tmp/quantized_backbone.patch \
 && git status --short \
 && rm /tmp/quantized_backbone.patch \
 && git rev-parse HEAD > /app_SKYCUA_REV

RUN uv venv --python /usr/bin/python3.12 /opt/skycua \
 && cd /workspace/SkyCUA \
 && uv pip install --python /opt/skycua/bin/python --no-cache -r requirements-vllm.txt

WORKDIR /workspace/SkyCUA
ENTRYPOINT []
