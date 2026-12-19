---
name: muse-glimmer
description: Run Meta Muse Glimmer 1.5 (30B dense, NVFP4 ExecuTorch export, DFlash-2 drafter) on the laptop RTX 5090 with Meta's muse-inference server (apps/muse-glimmer.yaml) - the driver, glibc and HF-revision prerequisites, the four traps that make it look Ready while every chat fails (HAMi hook, KV OOM, 64-token stream mailbox, the wrong kv-storage flag), sizing, and measured speeds. Use when operating, upgrading, re-tuning or debugging Glimmer or any muse-inference / ExecuTorch AOTI CUDA model.
---

# Muse Glimmer 1.5 on muse-inference (laptop RTX 5090)

`apps/muse-glimmer.yaml` (+ PVC `apps/muse-glimmer-data.yaml`, 40Gi). The header of the manifest has the model facts.
muse-inference = Meta's thin FastAPI server around ExecuTorch AOTI CUDA exports (a `.pte` program + a `.ptd` weight blob).
Serves `glimmer_1_5` on `/v1/chat/completions`. Collective alias `muse-glimmer-1-5-30b` (Justin's naming: family-version-params, so his backend and ours pool under one model; both 262144 ctx). 4-bit KV (`--kv-storage=q4_gs32_zpf16`) works on the INT4 export. 262144 x 4 sessions OOMed on 4 x 100K prompts ("model restart required"); live since 2026-12-19 is **262144 x 2 sessions**: 2 concurrent 240K-token needle prompts both 5/5 in 129 s, 2 x 155K both 5/5 in 65 s. The log still shows `offgraph_kv: cannot allocate ...` lines while the pool grows to 1310080 slots, but they are non-fatal at 2 sessions (no restart-required, serving afterwards); treat a "model restart required" line, not those, as the failure signal.
Live config (2026-12-19): muse-inference **0.1.0rc6** + Meta's **`cuda-int4-text-vision`** export (images work on CUDA),
chosen by `MUSE_VARIANT` in both containers; `cuda-nvfp4-text` (text only) is the other case in the init script.

## Prerequisites (each one failed first)
- **CUDA 13.2 driver**: the laptop runs NVIDIA production 595.91.07 (`talos/egpu-laptop-schematic.yaml`). The GTX 1070
  node (dave-droid) can't take that branch, so Glimmer can't go there.
- **glibc >= 2.38**: the AOTI `.so` files it writes out need it. Use the trixie uv image; also
  `GLIBC_TUNABLES=glibc.rtld.execstack=2` (newer glibc refuses the exec-stack those `.so` files ask for).
- **rc5's catalog pins a deleted HF revision** (`muse-inference pull` 404s). The init container downloads
  `cuda-nvfp4-text/*` at revision 35b06e84 with `hf download` and checks sha256 itself.
- Install with **uv**, pinned (`muse-inference==0.1.0rc5`). The venv marker on the PVC is a separate string
  (`<version>-trixie`): don't feed the marker to the version pin (uv rejects `0.1.0rc5-trixie`).

## Traps: /v1/models stays 200 (pod Ready) while every chat 500s/400s
Always smoke-test a chat, and with 4 concurrent requests, never just the readiness probe.
1. **HAMi CUDA hook** breaks ExecuTorch's stream-ordered allocator: `cudaFreeAsync failed: unrecognized error code`, then
   `cudaMallocFromPoolAsync ... out of memory` with GBs free, fatal assert. Fix: `CUDA_DISABLE_CONTROL=true`.
2. **KV OOM**: `offgraph_kv: cannot allocate ... out of memory`, then `whole draft cache invalidated; model restart
   required`. 262144 context x 4 sessions still OOMed under a 4-user sweep; **131072 x 4** is clean. Idle 18-28 GB of 32.6.
3. **64-token stream mailbox**: `worker token mailbox overflow` (code `slow_consumer`) -> empty replies and 429s under
   load. 15-token DFlash bursts overrun a hardcoded `mailbox_capacity: int = 64` in
   `muse_inference/_vendor/llm_server/multiplexed_worker_client.py`; no flag reaches it. The init container seds it to 4096
   on every start (prints `2` = both defaults patched). Re-check after any muse-inference upgrade.
4. `--kv-storage q4_gs32_zpf16` is refused for this export: its global-layer KV is NVFP4, fixed at compile time.
   `--prefix-cache-entries 2` (default 8) because prefix snapshots also live in VRAM.

Count errors after a test: `kubectl logs deploy/muse-glimmer -c main | grep -oE 'mailbox overflow|cannot allocate|Too Many Requests|restart required' | sort | uniq -c`

## Engine and export comparison (2026-12-19, same tests, 4 users x 131072 context)
| Setup | coding C1 | coding C4 per req (aggregate) | 99K needle prefill | VRAM | images |
|---|---|---|---|---|---|
| muse-inference rc6, INT4 + vision (LIVE) | 451 | 188 (723) | 17 s | 30.5 GB | yes |
| muse-inference rc5, NVFP4 text | 484 | 174 (622) | 14 s | ~28 GB | no |
| llama.cpp b13489, Meta INT4-Q4_K GGUF + DFlash-2, f16 KV (apps/glimmer-llamacpp.yaml.hold, held; files deleted for disk space) | 267 | 99 (375) | 34 s | 26.4 GB | yes |

llama.cpp notes: the release tarball needs libgomp (init container installs it), b13489 rejects `--flag=value` (one arg
per token), and without `--kv-unified` the `--kv-unified-per-slot` cap is ignored (slots = ctx-size / parallel). Its only
edge is ~6 GB more free VRAM. Community (Reddit/HN, 12-19): nobody beats muse-inference + DFlash-2 on a 5090;
vLLM/SGLang support is still draft PRs (SGLang test image `lmsysorg/sglang:dev-muse-glimmer-15`, BF16 KV only on SM120).

## Measured, first config (NVFP4 text export, context 131072, concurrency 4, 15 drafts)
- Coding bench (nemochonk-nano-basalt skill's `codebench.py`, `MODEL=glimmer_1_5`): C1 mean **484 tok/s** per request
  (explain ~170, code tasks 500-650); C4 **174 per request, 622 aggregate**.
- Plain sweep C1 100-360 (drafter acceptance varies a lot by prompt), C4 ~200 aggregate; 4 x 32K prompts 84 aggregate,
  TTFT ~12.7 s.
- Needles 5/5 at 50K, 99K and 194K (when context was 262144; 194K prefill 37 s).
- Quality 12/12. Tools: plain and parallel calls OK; a call whose argument contains XML tags is NOT emitted (atem parser).
