---
name: nemotron-asr
description: Run NVIDIA Nemotron 3.5 ASR Streaming 0.6B (q8_0 GGUF) on NVIDIA's NeMo-Speech.cpp runtime with Vulkan on dave-droid's GTX 1070 (apps/nemotron-asr.yaml), next to qwen3-asr-crisp - why Vulkan and no image build, the batching crash on Pascal, how it measured against crisp, and how to A/B any OpenAI-style transcription endpoint. Use when touching the Nemotron ASR trial, running NeMo-Speech.cpp on an old NVIDIA card, or comparing ASR engines here.
---
# Nemotron 3.5 ASR on the GTX 1070 (trial, 2026-12-08)

**What it is:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (OpenMDW-1.1). It is a cache-aware FastConformer + RNNT model covering 40 locales, with punctuation and capitalization. The HF repo ships an official `*.q8_0.gguf` (742 MB) for NeMo-Speech.cpp.
- There is also an English-only sibling, `nemotron-speech-streaming-en-0.6b`.
- The newer `nemotron-labs-unified-asr-0.6b` ships only a `.nemo` file, not a GGUF.

**Runtime:** NeMo-Speech.cpp (github NVIDIA/NeMo-Speech.cpp, Apache-2.0), version 0.3.1.
- `nemo-speech serve` provides an OpenAI-compatible `/v1/audio/transcriptions`, a realtime WebSocket at `/v1/audio/transcriptions/realtime`, `/ready`, `/health` and `/v1/models`.
- **Why Vulkan:** the release's linux-x86_64 **cuda** tarball is CUDA 13, which has no Pascal support. The **vulkan** tarball is a prebuilt release asset, so no image build is needed.
- **Base image:** we reuse the llama.cpp `server-vulkan` image (Ubuntu glibc + libvulkan1, already cached on dave-droid). The release `bin/` and `lib/` are unpacked into the PVC by the init container, with sha256 checks.
- **Env:** `LD_LIBRARY_PATH=<release>/lib`, `NVIDIA_DRIVER_CAPABILITIES=all` (needed for the Vulkan ICD) and `VK_ICD_FILENAMES`.
- HAMi `gpumem` is accounting only for Vulkan. Real use is about 0.9 GiB.

## Gotchas
- **The batched encoder aborts on Vulkan/Pascal.** The default `serve` turns batching on, and at warmup it dies with `GGML_ASSERT(ne1 == ne11)` in ggml-cpu `mul_mat` (from `CacheAwareEncoder::EncoderBatcher`, exit 139).
  - It also aborts with `max_batch_size=4`. With `--no-warmup` it starts, but 4 parallel 30 s clips give two correct transcripts after ~55 s, two EMPTY texts and one request hung for 7.5 min. Batching is unusable here.
  - `--asr.batching.enabled=false` fixes it, but requests then run one at a time.
  - CPU batching works fine. The startup line `ERROR: init 250 result=11` is harmless noise.
- **Formats:** only wav and mp3 are accepted; webm and m4a return 422. Open WebUI's WAV shim is fine; raw browser webm is not.
- **The model id is strict:** sending a `model` other than the `/v1/models` id gives a 404. Omitting `model` works.
- **Local testing:** when you background `nemo-speech serve`, keep stdin open (`tail -f /dev/null | nemo-speech serve ...`). Warmup takes about 20–40 s before `/ready`.
- **Debug pattern:** while bisecting flags, wrap the command in `bash -c '<serve>; sleep infinity'` so a crash leaves the container up for `kubectl exec`. Then try variants on a second port inside the pod.

## Measured vs qwen3-asr-crisp
Same clips, from `~/.cache/pi-orch/home-k8s/scratch/crispasr/` (`audio/`, `nemo_ab.py <base> <label>`, `ab-*.txt`):

| | Nemotron 3.5 ASR (Vulkan, no batching) | crisp Qwen3-ASR-1.7B q8_0 (CUDA 12) |
|---|---|---|
| Word-sim, 122 s clip, raw | 0.978 | 0.935 |
| Word-sim, numbers/units removed | 0.975 | 0.984 |
| Latency 122 s / 30 s / 1.4 s | 13.5 / 3.37 / 0.19 s | 10.1 / 2.91 / 0.16 s |
| 4× / 8× parallel 30 s clips | 13.5 / 27.0 s | 12.8 / 25.0 s |
| VRAM | ~0.9 GiB | ~4.3 GiB |

About the accuracy numbers:
- The raw gap comes from numbers. Nemotron writes "twenty four gigabyte", which matches the reference text; crisp writes "24 GB".
- With numbers and units removed, crisp is slightly better. Nemotron hears "Radeon" as "radiant"/"radian".
- On the workstation CPU the accuracy is the same (0.979), so the Vulkan output is correct.

**Verdict:** no win on this card. Its headline advantage, many parallel streams, depends on batching, which is broken here. It would be worth another look on a newer NeMo-Speech.cpp release (check whether the Vulkan batching assert is fixed) or on a CUDA card.
