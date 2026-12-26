---
name: spero-tts
description: Run, test and troubleshoot Spero-1 TTS (fast mode, BF16, voices spero-f1 / spero-m1) on the laptop RTX 5090 beside Valen-Decision, served as the Collective speech model spero-1 (issue 197). Use when Spero is down, slow, silent, streaming breaks, or when changing its pins, GPU share or Collective wiring.
---

# Spero-1 TTS on the 5090 (issue 197)

- Manifests: `apps/spero-tts.yaml` (ConfigMap server wrapper + Deployment + ClusterIP Service), `apps/spero-tts-data.yaml` (30Gi PVC
  on talos-8me-tcy: venv, Spero adapters, HF cache). Collective backend `spero-tts`, alias `spero-1`, `types: [speech]`, prod 1 + dev 1.
- Replaced AmphionLive on this card (parked at replicas 0, its Collective blocks commented PARKED). Valen stays.
- Pins: spero-1 commit `239c2e8e`, HF `cloud0day3/spero-1` rev `12923541` (adapters, manifest sha256-verified at every load),
  Qwen3-TTS-12Hz-1.7B-Base rev `fd4b2543` (the one spero pins), torch 2.10.0 cu128. Runtime is offline (`HF_HUB_OFFLINE=1`).
- `quality="fast"` (single take). Best mode (6 takes + Whisper/wav2vec2 judges, 24+ GB) is out of scope and its judges are never downloaded.

## The wrapper (ConfigMap spero-tts-server, server.py)
Upstream `examples/openai_server.py` `create_app()` plus:
- **Single-flight**: one synthesis on the GPU at a time; others wait up to `SPERO_QUEUE_WAIT` (120 s) then 503. A stream holds the slot
  until it ends or the client disconnects. Measured: 3 concurrent requests finish one after another (wall 1.2 s for 3 short ones).
- **Warm-up** synthesis before uvicorn binds, so a passing probe means loaded + CUDA graphs captured.
- `GET /v1/models` for the contributor.
- **Upstream streaming bug shim**: at 239c2e8e (and the HF copy) `model.stream_take` calls `Shaper.feed()` / `.finish()` but
  `Shaper` only has `add(audio, final)`, so `stream: true` dies with AttributeError. The shim maps feed = add(piece, False) and
  finish = add(empty, True). Remove it once upstream fixes this (check `grep -n 'def feed' src/spero_tts/renderer/stream.py`).

## API
`POST /v1/audio/speech` `{"model":"spero-1","voice":"spero-f1","input":"...","response_format":"wav"}`:
- formats: wav | pcm | ulaw. No MP3 (422).
- `stream: true` returns raw PCM16 24 kHz mono (`audio/pcm;rate=24000;channels=1`).
- `normalize: true` expands numbers/dates/money.
- Bad voice gives 400; empty input or unknown format gives 422.
- Input text is never logged; the access log only has method, path and status.

## Measured (2026-12-26)
- **File synthesis:** ~8 s of speech in 0.8-1.7 s; 10 sequential short prompts ~1.8-1.9 s each (RTF ~0.1-0.25).
- **Streaming, idle:** TTFA 0.26 s direct, 0.33 s via the Collective; RTF ~0.3.
- **Streaming with Valen busy at the same time:** TTFA ~1.3 s; Valen itself stayed 0.27-0.68 s.
- **Words:** checked by Collective `qwen3-asr-1-7b`. Both voices read "$42.50, due at 3:15 PM on December 26th" correctly.
- **VRAM:** card total 25.4 GiB of 32.6 with Valen FP8, so Spero is ~10 GiB. Peak while both worked: 25.44 GiB.
  HAMi ledger: Valen 15360 + Spero 14336 MiB. It is ledger only because of `CUDA_DISABLE_CONTROL`.
- **Startup:** first start ~20 min on the home link (cu128 wheels + 4.5 GB weights); later starts ~1-2 min.
- Harmless log noise: "SoX could not be found" and "flash-attn is not installed" (SDPA is used).

## Test
```bash
kubectl --context admin@home port-forward svc/spero-tts 18000:8000 &
bash -lic 'uv run -q python .agents/skills/spero-tts/scripts/spero-test.py coll'   # Collective, both voices, ASR check
# modes: asr FILE..., stream (direct + Collective TTFA/RTF), conc (3 at once), seq (10 sequential), coll
```
It needs `LLMC_API_KEY` from `~/.bashrc` (hence `bash -lic`). Kill the port-forward by PID afterwards.

## Gotchas
- **Install timeouts:** uv's 30 s read timeout fails on the cu128 wheels over the home link (~9 MB/s). The init container sets
  `UV_HTTP_TIMEOUT=600`, `UV_CONCURRENT_DOWNLOADS=3` and `UV_CACHE_DIR` on the PVC, so retries keep finished wheels.
- **Triton needs gcc:** it JIT-compiles a helper, so the server installs gcc + libc6-dev at start if missing (same as AmphionLive).
- **Changing a pin:** bump `STAMP` in the init script to rebuild the venv, and the `.weights-<rev>` marker to re-download weights.
- **Rollback:**
  1. Set Spero `replicas: 0` and remove the `spero-tts` backend in both contributor configs.
  2. Set `apps/amphionlive-voice-control.yaml` to `replicas: 1` and uncomment its PARKED backend blocks.
