# SGLang-Omni with MiniCPM-o 5.5 + PR #7171 (AWQ/GPTQ quantization exclusions fix)
# + thin ModelBest <-> SGLang-Omni multi-session WebSocket bridge (/app/bridge.py).
# Built by .github/workflows/build-sglang-omni-minicpm.yaml.
ARG BASE_IMAGE=zhaochenyang20/sglang-omni:sglang-1.0.0@sha256:d4ed7e54a7a2c8a0055c2febc473879b973a9073215032f3a95eaa687a3468ef
FROM ${BASE_IMAGE}

ARG SGLANG_OMNI_REV=41b98455865af2b0528abcbce1f9fe9132462b43
ENV SGLANG_OMNI_AUTO_CLONE=0 \
    SGLANG_OMNI_REPO_DIR=/workspace/sglang-omni \
    FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer \
    FLASHINFER_JIT_DEBUG=0

RUN rm -rf /workspace/sglang-omni \
 && git clone https://github.com/sgl-project/sglang-omni.git /workspace/sglang-omni \
 && cd /workspace/sglang-omni \
 && git checkout "${SGLANG_OMNI_REV}"

COPY pr7171.patch /tmp/pr7171.patch
RUN cd /workspace/sglang-omni \
 && git apply /tmp/pr7171.patch \
 && git status --short \
 && rm /tmp/pr7171.patch

RUN uv pip install --python /opt/sglang/bin/python3 --no-deps --no-build-isolation -e /workspace/sglang-omni \
 && uv pip install --python /opt/sglang/bin/python3 "typer>=0.19.0" \
 && git -C /workspace/sglang-omni rev-parse HEAD > /app_SGLANG_OMNI_REV

COPY bridge.py /app/bridge.py
WORKDIR /workspace/sglang-omni
ENTRYPOINT []
