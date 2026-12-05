# ComfyUI + an OpenAI-compatible /v1/images server, for Qwen-Image-2.1-Turbo NVFP4 on the laptop RTX 5090 (#173).
# One image, two containers in the pod (apps/qwen-image.yaml):
#   comfyui : python3 main.py ...            (ENTRYPOINT default; listens on 127.0.0.1:8188 only)
#   api     : python3 -m openai_images       (the OpenAI shim in ./openai_images, port 8000; the only exposed port)
# Pins: CUDA 13.0.3 runtime + torch 2.14.1+cu130. NVFP4 in ComfyUI needs a cu130 torch (Comfy blog), and the laptop's
# R580 (580.178) driver is CUDA 13.0: a newer CUDA runtime's PTX JIT fails on it. ComfyUI v0.46.0 (2026-11-18)
# brings comfy-kitchen 0.2.41 (NVFP4 kernels) via requirements.txt. Models are NOT baked in (PVC qwen-image-models).
FROM nvidia/cuda:13.5.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# gcc + libc headers: Triton JIT-compiles its CUDA launcher stub on first use (comfy-kitchen's NVFP4 text-encoder
# path); without a C compiler it fails "Failed to find C compiler" (first live run, 2026-11-30).
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev git libgl1 libglib2.0-0 ca-certificates \
      gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# cu130 torch FIRST so ComfyUI's unpinned `torch` requirement is already satisfied and never swapped for a CPU/cu12 build.
RUN pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

ARG COMFYUI_REF=v0.46.0
RUN git clone --depth 1 --branch ${COMFYUI_REF} https://github.com/Comfy-Org/ComfyUI /opt/ComfyUI \
    && cd /opt/ComfyUI \
    && pip3 install -r requirements.txt \
    && python3 -c "import torch, comfy_kitchen; assert torch.version.cuda.startswith('13.0'), torch.version.cuda; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# The OpenAI images shim: stdlib + aiohttp + Pillow only, all already installed by ComfyUI's requirements.
COPY openai_images /opt/openai-images/openai_images
ENV PYTHONPATH=/opt/openai-images

WORKDIR /opt/ComfyUI
EXPOSE 8000
ENTRYPOINT ["python3", "main.py"]
