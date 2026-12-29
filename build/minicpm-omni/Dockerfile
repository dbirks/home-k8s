# MiniCPM-o 5.5 full-duplex stack (#201): OpenBMB llama.cpp-omni `llama-omni-server` built for CUDA sm_120
# (RTX PRO 6000 / RTX 5090) + the MiniCPM-o-Demo o5.5 Python bridge (cpp/gateway.py + cpp/worker.py).
# One image, three containers in apps/minicpm-o.yaml. Built by .github/workflows/build-minicpm-omni.yaml.
ARG CUDA_VERSION=12.8.1

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
ARG OMNI_REV
ARG DEMO_REV
RUN apt-get update && apt-get install -y --no-install-recommends gcc-14 g++-14 build-essential cmake git ca-certificates \
      libssl-dev libgomp1 && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
WORKDIR /src
RUN git clone https://github.com/openbmb/llama.cpp-omni.git . && git checkout "${OMNI_REV}" && git log -1 --format='%H %ad %s'
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined . \
 && cmake --build build --config Release -j"$(nproc)" --target llama-omni-server
RUN mkdir -p /out/lib && cp build/bin/llama-omni-server /out/ && find build -name '*.so*' -exec cp -P {} /out/lib \; \
 && git rev-parse HEAD > /out/OMNI_REV
RUN git clone https://github.com/OpenBMB/MiniCPM-o-Demo.git /demo && cd /demo && git checkout "${DEMO_REV}" \
 && mkdir -p /out/bridge && cp cpp/gateway.py cpp/worker.py cpp/requirements.txt /out/bridge/ && git rev-parse HEAD > /out/DEMO_REV

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 curl ca-certificates python3 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=build /out /app
RUN uv venv /opt/bridge --python /usr/bin/python3 && VIRTUAL_ENV=/opt/bridge uv pip install --no-cache -r /app/bridge/requirements.txt
ENV LD_LIBRARY_PATH=/app/lib PATH=/opt/bridge/bin:/app:$PATH
WORKDIR /app
