---
name: skycua
description: Build, deploy, benchmark, and troubleshoot SkyCUA-27B (NVFP4 dual-speed GUI agent) on the laptop RTX 5090 (talos-8me-tcy, apps/skycua.yaml, issue 205) - why AWQ/SmoothQuant-folded backbones break SkyCUA's frozen PEFT LoRA, the _VllmLinearProxy zero-copy quantized fast path, JIT thread capping on 30 GiB RAM, and the Click Grid + fast/slow benchmark harness. Use when operating, tuning, swapping backbones, upgrading, or rolling back SkyCUA-27B.
---

# SkyCUA-27B NVFP4 on the laptop RTX 5090 (`talos-8me-tcy`)

Single-model dual-speed GUI agent (`Accio-Lab/SkyCUA-27B`, code `Accio-org/SkyCUA`, issue #205) running on the full laptop RTX 5090 (`talos-8me-tcy`, 32,607 MiB VRAM, 30.5 GiB RAM; `valen-decision` and `caesura-tts` parked at `replicas: 0`).

- **Deployment & Service:** `apps/skycua.yaml` (`svc/skycua:8000`, ClusterIP; custom SkyCUA V1 wire API — NOT OpenAI `/v1/chat/completions`)
- **Weights PVC & Download Job:** `apps/skycua-models.yaml` (`skycua-27b-nvfp4-models`, 35 GiB `local-path` on `talos-8me-tcy`)
- **Image build:** `build/skycua-serve/Dockerfile` + `build/skycua-serve/quantized_backbone.patch` via `.github/workflows/build-skycua-serve.yaml` → `ghcr.io/dbirks/skycua:cuda130-nvfp4-v1`
- **Benchmark harness:** `tests/bench_skycua.py`

## How `skycua-serve --backend vllm` works (and why our patch is needed)

Upstream `Qwen35Backend` (`src/skycua/serving/vllm_unified/qwen35_engine.py`) does **not** use vLLM's LoRA path:
1. **Slow path (`native_think` / `native_no_think`):** runs `vllm.LLM(model=..., dtype="bfloat16", ...)` in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
2. **Fast path (`skycua_fast` / `skycua_dual`):** fetches `(live,) = self.llm.apply_model(lambda m: m)`, constructs an empty HF `Qwen3_5ForConditionalGeneration`, zero-copy binds its parameters to `live`, and wraps layers 12–63 + all full-attention layers in **FP32 PEFT LoRA** + 8 latent slots + spatial pointer/offset heads (`policy/model.safetensors`, 1.40 GB FP32).

Upstream rejects quantized backbones because quantized vLLM linear layers don't expose BF16 `(out, in)` `.weight` tensors. `build/skycua-serve/quantized_backbone.patch` fixes this cleanly:
- Replaces quantized HF `nn.Linear` modules with `_VllmLinearProxy(nn.Linear)` delegating directly to the live vLLM quantized modules (`_FusedVllmRunner` shares one fused GEMM across `gate_proj`/`up_proj`, `q_proj`/`k_proj`/`v_proj`, `in_proj_qkv`/`in_proj_z` and returns `.contiguous()` BF16 slices so `qwen35_projection._add_adapter` can safely add FP32 LoRA deltas in-place).
- Relaxes only `FormatSignature.base_model` (the `backbone/config.json` hash) when `SKYCUA_ALLOW_QUANTIZED_BACKBONE=1` and `quantization_config` is present, while keeping strict SHA-256 verification on `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`, `preprocessor_config.json`, and `policy/model.safetensors`.
- Adds env knobs: `SKYCUA_ALLOW_QUANTIZED_BACKBONE`, `SKYCUA_KV_CACHE_DTYPE`, `SKYCUA_KV_CACHE_BYTES`, `SKYCUA_ENFORCE_EAGER`, `SKYCUA_GPU_MEMORY_UTILIZATION`, `SKYCUA_MAX_BATCHED_TOKENS`.

## Critical Trap #1: NEVER use an AWQ / SmoothQuant-folded backbone!

SkyCUA's `policy/model.safetensors` LoRA was trained on **frozen, unsmoothed** `Qwen/Qwen3.8-27B`.
- Any checkpoint that folds `AWQModifier` or SmoothQuant channel scales into `input_layernorm` / `post_attention_layernorm` / `up_proj→down_proj` rescales activations by ~3×–20× while inversely scaling base weights.
- Base inference (`native_no_think` / slow path) cancels this out and stays 100% accurate, **but** SkyCUA's frozen PEFT LoRA sees ~20× blown-up activations and collapses fast-path grounding!
- **Measured proof (2027-01-01):**
  - `RedHatAI/Qwen3.8-27B-NVFP4` (`AWQModifier` folded: `L3.input_layernorm.weight` = `[26.0, 21.25, 28.0, ...]` vs `[0.181, 0.243, 0.198, ...]`): slow path **11/11 (100%)**, fast-path Click Grid **4/16 (25%)**, `entropy=1.89`, `uncertainty=0.86`.
  - `RedHatAI/Qwen3.8-27B-MXFP4` ALSO folds AWQ (`L3.input_layernorm.weight` = `[2.375, 2.375, ...]`) — avoid for fast path!
  - **`Inferact/Qwen3.8-27B-NVFP4`** (`6128240ebaf4eaa7bad2b3d1c72c37d677c5f462`, ModelOpt NVFP4, **zero AWQ folding**, `lm_head` BF16, `visual.*` BF16, all 48 GDN `in_proj_*` BF16; overlaid with SkyCUA's `chat_template.jinja` + `tokenizer_config.json`): fast-path Click Grid **16/16 (100.0%, 9/16 at exact closest 4px grid point = 2.8 px)**, `entropy=0.012`, `uncertainty=0.0125`, **257.6 ms** fast p50, **1,852 ms** slow p50, **10/10** fast/slow toggles, **31,174 MiB** peak VRAM!
- Also note: `nvidia/Qwen3.8-27B-NVFP4` and `unsloth/Qwen3.8-27B-NVFP4` are unsmoothed (good) but quantize `lm_head`, which hits vLLM's `ParallelLMHead.forward` `RuntimeError` unless patched to invoke `lm_head.quant_method.apply`.

## Critical Trap #2: First-boot FlashInfer SM120 JIT OOM & GHCR push

1. **Host RAM OOM during first boot:** `fp4_gemm_cutlass_sm120` compiles many CUTLASS SM120 units in parallel (`nvcc`/`ninja`) and OOMKills a 22 GiB container on 30.5 GiB `talos-8me-tcy`. Fix already in `apps/skycua.yaml`: `MAX_JOBS=2`, `FLASHINFER_NVCC_THREADS=1`, `TORCHINDUCTOR_COMPILE_THREADS=2`, `limits.memory: 27Gi`, `startupProbe.failureThreshold: 240`, and persistent PVC `skycua-cache` mounted at `/cache` + `/root/.cache/{triton,torch}`. Subsequent boots skip CUTLASS compilation and start in **~75 s**.
2. **GHCR new-package `denied` error:** Docker Buildx on `ubuntu-latest` attaches an unlabelled attestation manifest by default; GHCR rejects creating a new package with `denied` on manifest PUT even after all layers push. Always pass `--provenance=false --sbom=false` in `.github/workflows/build-skycua-serve.yaml`.
3. **VRAM sizing on RTX 5090 (32,607 MiB) — two mandatory env vars to prevent mid-episode OOMs:**
   - Base weights (~23.8 GiB) + FP32 policy (~1.3 GiB) + `SKYCUA_KV_CACHE_BYTES=1342177280` (1.25 GiB = 20,480 FP8 KV tokens for `--max-model-len 16384`, including 0.16 GiB encoder cache; do NOT lower below ~1.20 GiB for 16K context).
   - **Trap A (vLLM CUDA graphs = 1.29 GiB):** Without `SKYCUA_ENFORCE_EAGER=1`, idle VRAM sits at 31.17 GiB (`~936 MiB` free) and OOMs by 0.3 MiB on step 8 of a 9-frame 1080p episode. Setting `SKYCUA_ENFORCE_EAGER=1` reclaims `1.29 GiB` (boot idle drops to **29,272 MiB**, `2,840 MiB` free; fast path is unaffected).
   - **Trap B (`VisualCache` default = 64 GPU images = ~1.8 GiB):** `FastVision` defaults `SKYCUA_VIT_CACHE=64` on GPU VRAM, causing an OOM after ~200 varied-resolution screenshots (e.g. ScreenSpot-v2). Setting `SKYCUA_VIT_CACHE=16` still covers full 10-frame episodes (9 history + 1 current) while capping GPU vision cache growth — verified **0 OOMs across all 1,272 ScreenSpot-v2 images** (`31,836 / 32,607 MiB`, `276 MiB` free) and across a full **10-step / 9-frame 1920x1080 `skycua_dual` + `native_think`** episode (`656 MiB` free).

## Verified Quality Benchmarks (`Inferact/Qwen3.8-27B-NVFP4` + FP32 policy, RTX 5090)

- **ScreenSpot-v2 (full 1,272 real-world screenshots, `skycua_fast`):** **94.10% (1,197/1,272)** vs. **94.50%** published for 56 GB BF16 (`arXiv:2612.48821` Table 6) — Desktop **95.81%** (Text 97.42% / Icon 93.57%), Mobile **94.41%** (Text 97.93% / Icon 89.57%), Web **92.45%** (Text 94.87% / Icon 89.66%); first-100 slice **93.0%** (vs. 84.0% AWQ-INT4 in `Accio-org/SkyCUA#19`); median entropy `0.0036`; server p50 `799 ms` across varied resolutions up to 4K.
- **16x16 Click Grid (`1024x1024`, `skycua_fast`):** **16/16 (100%)**, p50 `258 ms`, fast `type` writer **2/2**, action-space probes (`1920x1080`: `click`, `double_click`, `right_click`, `scroll`, `hotkey`, `drag`, `wait`, `finished`, `grounding_refusal`) **9/9 (100%)**, 20/20 fast/slow toggles, full 9-frame 1080p `skycua_dual` + `native_think` **PASS**.
- **Hugging Face staging repo:** `~/dev/hf/SkyCUA-27B-NVFP4/` (cleaned `backbone/model.safetensors.index.json` with 15 unused `mtp.*` entries removed so `bundle.resolve_model()` / `tools/verify_model.py` pass; includes `upload_to_hf.py --all-from-cluster` to stream the 7 verified shards straight from the cluster PVC without needing 26 GiB free on the workstation).

## Verify & Benchmark

```bash
kubectl --context admin@home port-forward svc/skycua 18085:8000 &
uv run tests/bench_skycua.py --endpoint http://127.0.0.1:18085 --toggle-rounds 10
```

HTTP endpoints (`svc/skycua:8000`):
- `GET /readyz` / `/healthz` / `/v1/cua/info`
- `POST /v1/cua/act` (`application/json` or `multipart/form-data`, V1 wire format: `version: 1`, `task`, `domain`, `mode: skycua_fast|skycua_dual|native_think|native_no_think`, `observation`, `routing`, `context`).

## Rollback (restore Valen-Decision + Caesura-TTS on RTX 5090)

In one GitOps commit:
1. Set `replicas: 0` in `apps/skycua.yaml`.
2. Set `replicas: 1` in `apps/valen-decision.yaml` and `apps/caesura-tts.yaml`.
3. Uncomment the `valen-decision` and `caesura-tts` backend blocks in `apps/llm-collective-contributor.yaml` and `apps/llm-collective-contributor-dev.yaml`.
