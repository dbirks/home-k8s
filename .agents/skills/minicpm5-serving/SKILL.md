---
name: minicpm5-serving
description: Serve OpenBMB MiniCPM5-15B-A2.5B (MoE, 524K context, thinking, XML tool calls) as a 4-bit quant on this cluster - vLLM NVFP4 on the laptop RTX 5090, llama.cpp ROCm Q4_K_M on a bigly R9700, and why vLLM ROCm was parked. Use when operating, tuning, benchmarking or moving apps/minicpm5-15b-*.yaml (issue 180), or when loading any model on a host-RAM-poor node without the page cache.
---

# MiniCPM5-15B-A2.5B serving (issue 180)

Model facts: `minicpm5_moe`, 28 layers, 160 routed experts top-16 + 1 shared, GQA 32 query / 2 KV heads x 128,
vocab 130560, 524K native context. KV ~28 KiB/token bf16, ~15 KB/token at fp8 / q8_0. Thinking is on by default
(`chat_template_kwargs: {enable_thinking: false}` turns it off). Use `min_p 0` (the card warns 0.05 can repeat).

Engine support (Dec 2026): vLLM needs PRs 69127 + 69128 (nightly from main 3d7020db has both); llama.cpp b12847+;
SGLang main only (no gfx1201 image); Radiance only has the dense 2B (MoE request goes in codeberg issue 604); Basalt,
Strata, Infernix: none.

4-bit options: no official NVFP4. Community `tuevuong/MiniCPM5-15B-A2.5B-NVFP4` (W4A4, llm-compressor) works.
`openbmb/MiniCPM5-15B-A2.5B-GPTQ` is really AWQ gemm 4-bit g128. GGUFs: openbmb Q4_K_M / Q8_0, bartowski IQ4_XS etc.

## Deployments

| File | Card | State |
|---|---|---|
| `apps/minicpm5-15b-nvfp4-vllm.yaml` (+ `-nvfp4-models.yaml`) | laptop RTX 5090 (talos-8me-tcy) | live trial, fastest |
| `apps/minicpm5-15b-llamacpp.yaml` (+ `-q4-models.yaml`) | bigly R9700 (Inkling's card) | live trial |
| `apps/minicpm5-15b-vllm.yaml` (+ `-awq-models.yaml`) | bigly R9700 | parked, eager-only |
| `apps/minicpm5-15b-models.yaml` | bigly | Q8_0 GGUF kept for quality A/B |

Both live ones serve the model name `minicpm5-15b` on their Service port 8000. Not wired into the Collective until chosen.

## Numbers (2026-12-03, 2K prompt / 256 out unless noted)

| | 5090 vLLM NVFP4 | R9700 llama.cpp Q4_K_M |
|---|---|---|
| C1 decode | 280 tok/s | 88 |
| C4 aggregate | 675 | 181 |
| C8 aggregate | 1098 (max-num-seqs 8) | n/a (4 slots) |
| 32K prompt TTFT | 2.3 s | 9.4 s |
| 100K prompt TTFT / decode | 17.5 s / 224 | 61 s / 33 |
| 200K prompt TTFT / decode | 65.6 s / 210 (nvfp4 KV) | not run |
| KV pool | 2.32M tokens nvfp4 (1.30M fp8) | 4 x 262K q8_0 |
| quality.py | 15/15 | 15/15 |
| C4 x 32K TTFT p50 / p95 | 5.5 / 8.4 s | 25 / 39 s |
| Multi-turn ~70K prefix, follow-up TTFT | 0.27 s | 0.15 s |

Smoke (answer, thinking off, two parallel tool calls) passes on both.

## 5090: vLLM NVFP4 (what worked first time)

- Image `vllm/vllm-openai:nightly-<sha>` pinned by digest. It is built on a newer CUDA 13.x than driver 580 (13.0);
  `NVIDIA_DISABLE_REQUIRE=1` skips the toolkit's version gate and minor-version compat runs it fine.
- Startup log "Backends selected" shows `FlashInferCutlassNvFp4LinearKernel` (dense) and
  `FlashInferExperts [w=nvfp4, a=nvfp4]` (MoE): native W4A4 on SM120, no Marlin fallback.
- `--kv-cache-dtype nvfp4` (stock vLLM, XQA decode, uint8 cache) + 0.92 util: 2,315,584-token pool, 1.78x fp8's
  1,302,528. quality.py (copy of `qwen38-27b-vllm/scripts/quality.py` with the model name swapped) 15/15 on fp8,
  nvfp4 and the R9700 Q4_K_M. NVFP4 KV costs ~8-10% short-prompt aggregate, gains decode at 100K+.
  `--max-model-len 524288` (native) works. Weight load 26 s; the image pull is the slow part (~20 min first time).
- `--tool-call-parser minicpm5 --reasoning-parser qwen3 --enable-auto-tool-choice`.

## R9700: llama.cpp ROCm (hard-won settings)

- `--load-mode dio`: O_DIRECT weight load, never touches the page cache. bigly has 16 GB host RAM; a Vulkan Q8_0
  mmap load beside Qwen's Radiance load coincided with two hard reboots. No reboots since dio.
- NOT `--kv-unified`. With one shared pool, stale context from idle slots stays resident and slows every request:
  100K TTFT went 69 -> 107 -> 128 -> 180 s on successive runs. Separate slots (`-c 1048576 --parallel 4` = 4 x 262K)
  are steady. The `/slots/N?action=erase` API needs `--slot-save-path`, so you cannot clear them at runtime.
- `--cache-ram 0`. The host-RAM prompt cache (default 8 GiB) saves a slot's KV when it is reused; one 105K-token
  entry is ~1.6 GB plus a transient copy, which OOMKilled the 6Gi pod even at `--cache-ram 2048`.
- `--batch-size 2048 --ubatch-size 2048`: short-prompt TTFT 0.72 -> 0.39 s.
- `GPU_MAX_HW_QUEUES=2` (gfx1201 queue latency workaround from vLLM 69742) made no difference to llama.cpp.
- An init container waits for Qwen's Radiance `/health` on the other card to stagger the host-RAM peak.

## R9700: why vLLM ROCm is parked

- `--load-format fastsafetensors` GDS path fails on bigly (`wait_gds_read failed`), and vLLM's fallback only catches
  RuntimeError: the ConfigMap `sitecustomize.py` shim in `apps/minicpm5-15b-vllm.yaml` forces `nogds=True`.
- Triton AWQ cannot accumulate in bf16 -> `--dtype float16`.
- Warmup prompt-logprob `torch.topk` dies with hipErrorIllegalState on gfx1201 unless `--enforce-eager
  --no-enable-extensible-kv-cache --max-logprobs 0`; graph mode brings it back. Eager = ~12 tok/s per stream.
- Leads to retry later: PR 63562 (AWQ -> RDNAHybridW4A16 kernel), PR 70223 (GPU_MAX_HW_QUEUES default on RDNA4),
  issue 69839 (torch sees 32 of 64 CUs), or a compressed-tensors W4A16 export (Gemma-4 MoE W4A16 does 85 tok/s on R9700).

## How to benchmark

```bash
kubectl --context admin@home port-forward svc/<service> 18300:8000 &   # note the PID, kill by PID
python3 .agents/skills/pennyroyal-flashnext/scripts/conc_sweep.py --base http://127.0.0.1:18300 --model minicpm5-15b \
  --levels 1,2,4 --prompt-tokens 2000 --max-tokens 256 --label x --out /tmp/x.json
```
Repeat with `--levels 1 --prompt-tokens 32000`, `100000`, and `--levels 4 --prompt-tokens 32000`. Run the 100K test
two or three times in a row: a slowdown across repeats means stale KV is accumulating.

## DSpark speculative decoding on the 5090 (2026-12-03)

Official draft `openbmb/MiniCPM5-15B-A2.5B-DSpark` (5-layer Qwen3DSparkModel, 0.86 GB, staged by the second Job in
`apps/minicpm5-15b-nvfp4-models.yaml`). Works on stock vLLM nightly: `--speculative-config
'{"method":"dspark","model":"/models/minicpm5-15b-dspark","num_speculative_tokens":4}'`.

- The draft was trained on <=8K sequences: acceptance falls with context (13K 3.1 tokens/step at k=7, 66K 1.3, 145K 1.0).
- k=7 (card default): best for short code (616 tok/s single stream) but slower than no-spec past ~60K.
  k=4 (kept): code 543, prose 316, 66K 293, 145K 185 tok/s; aggregate C12 1,799 vs 1,417 without spec.
- `enable_adaptive_verification` CRASHES at startup with NVFP4 KV ("No valid attention backend ... nvfp4"): it needs
  a varlen decode-graph backend that no SM120 backend offers for NVFP4 KV. Would need fp8 KV (smaller pool).
- The draft KV costs pool: 2.32M -> 1.78M tokens at k=7.
- vLLM #47930 (DSpark x prefix caching acceptance collapse) is OPEN; our multi-turn cache-hit tests stayed correct.
- Judge DSpark on REAL prompts (code/prose/long context): random-word benchmark prompts make acceptance look ~1.2.
  Helpers used: realgen.py (code/prose/thinking, reads vllm:spec_decode_* deltas) and longreal.py (repo manifests as context).
