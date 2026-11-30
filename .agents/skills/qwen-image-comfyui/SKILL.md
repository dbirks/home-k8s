---
name: qwen-image-comfyui
description: Operate Qwen-Image-2.1-Turbo NVFP4 on the laptop RTX 5090 (apps/qwen-image.yaml, issue 173) - headless ComfyUI v0.46.0 plus our spec-checked OpenAI /v1/images server (docker/comfyui-qwen-image/openai_images), how to test it with the official openai client, its limits, and why SGLang/vLLM-Omni/stable-diffusion.cpp were not used. Use when calling, debugging, upgrading or extending the image model, or when wiring it into the LLM Collective.
---

# Qwen-Image-2.1-Turbo on ComfyUI (5090)

**Where:** `apps/qwen-image.yaml`. Pod on `talos-8me-tcy` (nodeSelector `home-k8s/egpu: rtx5090`). Two containers
from one image `ghcr.io/dbirks/comfyui-qwen-image` (built by `.github/workflows/build-comfyui-qwen-image.yml` from
`docker/comfyui-qwen-image/`):
- `comfyui`: ComfyUI v0.46.0, torch 2.14.1+cu130, comfy-kitchen 0.2.41. It listens on **127.0.0.1:8188 only**.
- `api`: `python -m openai_images` on :8000. This is the only Service port.

Weights live on PVC `qwen-image-models`, staged by `apps/qwen-image-models-download.yaml`
(Job `-v2`, sha256-verified, marker `/models/.verified-...-vae`). They are BennyDaBall/Qwen-Image-2.1-Turbo-NVFP4:
- DiT: `_BdB_SR` NVFP4, 5.7 GB
- Qwen3-VL-8B encoder: NVFP4, 9.3 GB
- VAE: bf16, 0.7 GB

ComfyUI finds them via the `qwen-image-comfy` ConfigMap (`extra_model_paths.yaml` → `/models/benny/...`).

Licence: Qwen Research License, **non-commercial**. Keep it in-cluster or on the tailnet; never put it on chinese-ai.news.

## Call it
Endpoint `http://qwen-image.default.svc.cluster.local:8000/v1`. Model id `qwen-image-2.1-turbo`; alias `Qwen/Qwen-Image-2.1-Turbo`.
```bash
kubectl --context admin@home port-forward svc/qwen-image 18000:8000 &
uv run --with openai==3.60.0 python - <<'EOF'
from openai import OpenAI; c = OpenAI(base_url="http://127.0.0.1:18000/v1", api_key="x")
r = c.images.generate(model="qwen-image-2.1-turbo", prompt="a red panda reading a newspaper", size="1024x1024",
                      extra_body={"seed": 7})
open("out.png", "wb").write(__import__("base64").b64decode(r.data[0].b64_json))
EOF
```
Edits: `c.images.edit(image=open(...))` or `image=[f1, f2]` (sent as `image[]`, 1-16 references; refer to them in the
prompt as `<image1>`, `<image2>`). JSON edits take `images: [{"image_url": "data:image/png;base64,..."}]`.

## Measured (2026-11-30, 1024x1024 unless noted)
| Request | Time |
|---|---|
| Cold first request (weights load over Thunderbolt) | ~13-15 s |
| Warm generation | **3.9 s** |
| `n=2` at 1536x1024 JPEG | 6.1 s |
| Edit, 1 reference | ~7.5 s |
| Edit, 2 references | ~10 s |

- VRAM **14.5 GB** of 32 with everything loaded.
- Host RAM: ~2.6 GB anon + ~7.4 GB reclaimable page cache.
- ComfyUI runs one prompt at a time and `n` renders sequentially; concurrent requests queue (300 s `REQUEST_TIMEOUT_S`).

## API contract (what the server does)
Built against `openai/openai-openapi` and tested with the official `openai` client (201 tests in
`docker/comfyui-qwen-image/tests`, run by CI before every image build).
- **Response:** b64_json only. There is no `usage` on non-stream responses (a partial usage object breaks strict SDK
  parsing). `size`, `output_format`, `quality` and `background` are echoed as resolved values.
- **size:** `auto` or `WxH`. Edges must be multiples of 16 in the range 256-2560, at most 4 MP, aspect between 1:3
  and 3:1. Edit `auto` = the first reference's size.
- **Formats:** `output_format` png/jpeg/webp plus `output_compression`.
- **400s:** `mask`, `markup`, `background: transparent`, gif/svg output and `response_format: url`. Errors always use
  the 4-key OpenAI envelope, never 422.
- **stream: true** → SSE `image_generation.completed` / `image_edit.completed` events carrying a full zero `usage`.
- **Headers and cleanup:** every response has `x-request-id`. Temporary input and output files are deleted after each
  request.
- **Seed:** the `seed` extension is accepted (pass via `extra_body`) but not echoed back.

## Gotchas we hit
- **The image needs gcc.** comfy-kitchen's NVFP4 encoder path runs Triton, which JIT-compiles a C launcher on first
  use. A CUDA *runtime* base image has no compiler, so you get `Failed to find C compiler` → HTTP 500 at node 4.
- **Pin cu130.** The laptop's R580 driver is CUDA 13.0, and a newer CUDA runtime's PTX JIT fails on it.
- **SGLang v0.5.23** loads the NVFP4 DiT, but its native Qwen3-VL encoder cannot construct quantized layers. It also
  wants weights inside `transformer/` and `text_encoder/` even with `--component-weights-paths`. It would need the
  BF16 encoder (~26 GB).
- **vLLM-Omni** needs 30-37 GB for 2.1, which does not fit on the 5090.
- **stable-diffusion.cpp** (GGUF, ~9 GB) is fully serial and ~3x slower.
- **Batching** buys only ~5-15% on one card at this size. Real concurrency means a second GPU.
- **Pod startup:** a changed Job needs a new name (pod templates are immutable). Probes only cover `api:/healthz`,
  which proxies ComfyUI `/system_stats`.

## Change / roll back
- **Swap the DiT:** set `UNET_FILE` to `qwen_image_2.1_turbo_nvfp4.safetensors` (the plain variant, also staged).
- **Bump ComfyUI:** change `COMFYUI_REF` in the Dockerfile and the tag in the workflow, then pin the new digest from
  the CI log (`pushing manifest for ...@sha256:...`) in both containers.
- **Shim tests:** `cd docker/comfyui-qwen-image && uv run --group dev pytest -q`.
- **Give the 5090 back to Inkling:** replicas 0 here, then replicas 1 in `apps/inkling2-mini-basalt.yaml` and
  uncomment its Collective blocks.
