---
name: caesura-tts
description: Run, test and troubleshoot Caesura 0.6B v1.3 (Manifestro, expressive conversational TTS with fillers, emotion and liveliness levels) on the laptop RTX 5090 beside Valen-Decision, served as the Collective speech model caesura-0-6b (issue 199). Use when Caesura is down, slow, silent, streaming breaks, a control (emotion, level, seed) seems ignored, or when comparing it with Spero-1.
---
# Caesura 0.6B TTS (issue #199)

`apps/caesura-tts.yaml` (+ PVC `apps/caesura-tts-data.yaml`), laptop RTX 5090 (`talos-8me-tcy`) beside Valen.
Replaced Spero-1 on 2026-12-26 (`apps/spero-tts.yaml` at `replicas: 0`, its PVC kept, Collective blocks commented).

## Pins
- `caesura-tts==1.3.0` (PyPI; source release commit `d891955ba5c39f17a4358a21c6773a82d985cf5f`), Apache-2.0.
- Weights `manifestro/caesura-0.6B` at `4d249001dbe23b907a472fe0861f2625db6b5bac` (= the `v1.3` tag), float32 weights,
  BF16 autocast on CUDA. `kyutai/mimi` at `89091b3e...` (the package's own pin), `openai-community/gpt2` tokenizer at
  `607a30d7...` (caesura loads it without a revision, so the init container writes `refs/main` to that sha).
- NLTK data (`cmudict`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng`) in `/data/nltk_data`.
- Deps: `requirements.lock` in the ConfigMap, made with
  `uv pip compile req.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 --torch-backend cu128 --exclude-newer <date>`
  (req.in = `torch==2.10.0`, `caesura-tts==1.3.0`, `fastapi`, `uvicorn`). The init container runs
  `uv pip sync --torch-backend cu128` and rebuilds the venv when the lock's sha256 changes. transformers resolved to 5.x;
  upstream does not pin it and it works.
- Runtime offline (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`). Startup also loads all 23 voices, so a missing file fails
  the start, not a request.

## API (our server.py; upstream ships no HTTP server)
- `GET /health` (503 until warmed), `GET /v1/models` (`caesura-0.6b`), `GET /v1/voices` (23 voices, languages,
  emotions, levels).
- `POST /v1/audio/speech`: `input` (<= 4000 chars), `voice` (built-in id; omitted = the default voice of the text's
  language, English `owen`), `response_format` wav | pcm, `stream` (needs pcm: raw PCM16 LE mono 24 kHz, media type
  `audio/pcm;rate=24000;channels=1`, same as Spero), `lang` en|ru|kk, `emotion` happy|sad|angry|surprised|fearful,
  `level` 0..2 (default 1), `strength` 1..10, `text_strength` 1..5, `seed`. `speed` only 1.0. Bad input = 400/422.
- One generation at a time; others wait 120 s then 503. A stream keeps the slot until the upstream generator is
  closed and its worker joined, including on client disconnect (tested: next request 2.6 s after a cancel).
- Collective alias is **`caesura-0-6b`** (aliases reject dots), backend model `caesura-0.6b`. The Collective passes
  the extra fields through unchanged (seed repeat identical, level and emotion change the audio).

## Measured (2026-12-26, `scripts/tts-ab.py`, 5 texts, p50)
| | TTFA direct | RTF direct | TTFA Collective | RTF Collective |
|---|---|---|---|---|
| Caesura (voice emma, level 1) | 0.32-0.39 s | 0.55-0.63 | 0.51-0.57 s | 0.58-0.65 |
| Spero-1 fast (spero-f1), before parking | 0.09-0.27 s | 0.29-0.37 | 0.26-0.46 s | 0.34-0.47 |

- ASR word accuracy (Collective qwen3-asr-1-7b) ~0.8-1.0 on both; Caesura's "misses" are its own fillers ("Sure, sure.").
- ~180-word text: 49.7 s of audio in 29.2 s. Level 2 is the same speed.
- With Valen busy: Caesura unchanged; Valen /v1/systemone 250 ms idle -> 275-375 ms during Caesura generation.
- VRAM in its HAMi view (`kubectl exec deploy/caesura-tts -c server -- nvidia-smi`): 4.6-7.6 GiB, so the slice is
  10240 MiB (8192 was too tight). Card total with Valen ~20-23 GiB of 32.6.
- First start ~16 min (cu128 wheels over the home link), later starts ~1 min.

## Test
```bash
kubectl --context admin@home port-forward svc/caesura-tts 18001:8000
bash -lic 'uv run --no-project python .agents/skills/caesura-tts/scripts/caesura-check.py'       # 16 checks
bash -lic 'uv run --no-project python .agents/skills/caesura-tts/scripts/tts-ab.py http://127.0.0.1:18001 caesura-0.6b emma /tmp/ab 3'
# same script vs the Collective / any other TTS: BASE=https://llm-collective.e-gineering.com/v1 MODEL=caesura-0-6b
```

## Gotchas
- `ERROR: init 250 result=11` at startup is HAMi-core noise; the warm-up after it is the real check.
- The `Mismatch dtype ... rms_norm` warning is upstream (float32 weights under BF16 autocast); harmless.
- Don't run port-forwards as `cmd & ... | head`: SIGPIPE kills them. Use `setsid` and wait for `curl` to answer.
- Not on the GTX 1070: Pascal has no BF16 tensor path.

## Rollback to Spero
`replicas: 0` here + comment the `caesura-tts` blocks in both contributor configs; `spero-tts` replicas 1 + uncomment
its blocks. Both PVCs survive, so Spero comes back in ~2 min without downloads.
