---
name: amphionlive-voice
description: Run, verify and troubleshoot AmphionLive-VoiceControl-9B (BF16 voice front end, issue #196) on the laptop RTX 5090 with its same-pod Collective adapter. Use when starting/parking the amphionlive-voice-control deployment, smoke-testing its WebSocket (/v1/realtime via the adapter, session.start/audio streaming/tool_call), or wiring it into the LLM Collective contributor.
---

# AmphionLive-VoiceControl-9B voice front end (issue #196)

Always-listening voice front end for hello-computer: raw PCM audio in, text deltas and
tool calls out, **no speech output**. Not OpenAI Realtime, not vLLM/SGLang — it is the
AmphionLive repo's own `model_serving/voice_control/server.py` (tag **v1.0.2**, commit
`76706046757eef33ee32bc1a927832de6f31423c`), Python 3.12 + torch 2.10.0 cu128 wheels +
NeMo Speech at commit `097dfe9e2f55baf653b83035868bdc89849f1b47` (`--no-deps`, then
`requirements-nemo.txt`). Weights: `AmphionLive/AmphionLive-VoiceControl-9B` BF16 at
revision `c9e7efd04bef5c6a69b753a654c8b7f01a749700` (17.1 GiB, Apache-2.0) plus the
`nvidia/nemotron-3.5-asr-streaming-0.6b` encoder `.nemo` (2.2 GiB, **OpenMDW-1.1** —
keep its notices; do not redistribute). The stock server **rejects FP8** checkpoints.

## Files

- `apps/amphionlive-voice-control.yaml` — Deployment (**replicas: 0, parked**) + Service
  (ClusterIP 8000) + ConfigMap `amphionlive-adapter` (adapter.py).
- `apps/amphionlive-voice-control-data.yaml` — the 60 Gi local-path PVC (venv ~15 GB +
  HF cache ~19.3 GB + source trees).
- `.agents/skills/amphionlive-voice/scripts/ws-smoke.py` — the WebSocket smoke client.

## Why parked

The 5090 (talos-8me-tcy, 32 GiB) runs **Valen-Decision whole-card at
`--gpu-memory-utilization 0.60`** (~19.2 GiB, `apps/valen-decision.yaml`). AmphionLive BF16
needs ~22.5 GiB VRAM upstream (plan 24–28 GiB). 0.60 + AmphionLive does not fit — to start
this, scale `valen-decision` to 0 first (and remember the Collective contributor blocks are
a separate change; this deployment owns no contributor config).

## Starting it

1. `kubectl scale` is forbidden — edit `apps/amphionlive-voice-control.yaml` to
   `replicas: 1` (and park Valen), commit, let Flux reconcile.
2. First start: the init container builds the venv (uv, pinned stamps in the script), then
   downloads ~19.3 GiB via the server's own `--download-only` (honours the `hf-token`
   secret, though the model is not gated). Startup budget: **60 min** (startupProbe 360x10s).
   Re-starts with a warm PVC skip both.
3. Watch: `kubectl logs deploy/amphionlive-voice-control -c server` (prints
   `AmphionLive-VoiceControl-9B step ... on loopback port 8768`) and `-c adapter`.

## Architecture (why the adapter exists)

The native server binds **127.0.0.1:8768 only**, serves exactly `/v1/voice-control`,
requires exactly one `Authorization: Bearer` header (24–256 printable ASCII chars) and
**rejects any `Origin` header with 403**. The Collective gateway only speaks
`/v1/realtime?model=...`. The same-pod adapter (aiohttp, in the venv) bridges
`/v1/realtime` → `ws://127.0.0.1:8768/v1/voice-control`: injects the pod-local bearer
token (generated per pod start into emptyDir `/run/amphion/token` by the init container —
never leaves the pod, no SOPS secret), never sends Origin, and rewrites `model` in the
first `session.start` message to `AmphionLive-VoiceControl-9B` (the gateway rewrites the
query-string model, but AmphionLive validates `session.start.model` and rejects aliases).
`/health` (TCP check) and `/v1/models` serve the contributor's probes.

**Security:** the adapter needs no auth of its own — keep the Service ClusterIP, never
Ingress it, never expose port 8000 beyond the cluster.

## Protocol cheat sheet

- `session.start`: `{"type":"session.start","model":"AmphionLive-VoiceControl-9B","lang":"en","session_tools":[...]}`
  → server answers `session.ready` `{model, step, tools}`. Tools are unwrapped
  `{name, description, parameters}`; parameters must be strict (`additionalProperties:false`,
  string-enum properties, all required, ≤4 fields); names/`delegate`/`memory` reserved rules
  apply; 1–24 tools, compact JSON ≤ 8 KiB.
- Audio: **binary frames of exactly 640 bytes** = 20 ms of 16 kHz mono signed PCM16 LE.
  Typed text: `{"type":"input.text","role":"user","text":"..."}`.
- Out: `reply.text` deltas, `reply.done`, `yield`, `tool_call {name, arguments, call_id}`
  (plus optional `tool_call.started` progress). Answer each call with
  `{"type":"tool.result","call_id":...,"status":"done"|"failed"|"stopped","detail":...}`
  (detail ≤ 2048 chars). The server never executes actions — the client enforces permissions.
- **One session at a time**: a second socket gets closed with **1013 "Busy"** if it cannot
  take the owner lock within 250 ms. Invalid input closes 1008; runtime failure 1011.
  Reconnect before 10 min of audio or 16,384 decoder slots.

## Verify

```bash
kubectl --context admin@home port-forward svc/amphionlive-voice-control 18602:8000
uv run --with websockets .agents/skills/amphionlive-voice/scripts/ws-smoke.py \
  ws://127.0.0.1:18602/v1/realtime --tts-free          # text mode, no TTS needed
uv run --with websockets .agents/skills/amphionlive-voice/scripts/ws-smoke.py \
  ws://127.0.0.1:18602/v1/realtime --wav speech.wav    # 16 kHz mono PCM16 WAV
```

Expects `session.ready` then a `tool_call` (it answers `tool.result done`). Exit 0 = PASS,
2 = close frame (1013 means someone else holds the session). Through the Collective, once
registered: `wss://<gateway>/v1/realtime?model=<alias>` with the Collective bearer — but
the gateway's header allowlist strips Origin, which is exactly what the native server needs.

## Collective wiring (intended, NOT yet applied)

Contributor backend `amphionlive-voice-control` → `http://amphionlive-voice-control.default.svc.cluster.local:8000`,
public alias e.g. `amphionlive-voice-control-9b`, `types: [realtime]`, `inputs: [audio, text]`,
`concurrency: 1`. No `bearer_token_file` needed: the adapter injects the backend token itself.

## Gotchas / unconfirmed

- **SM120 runtime unconfirmed**: the server uses CUDA graphs, Triton fused norms and
  `torch.compile`; `--download-only` does not exercise them. Measure real VRAM on first
  start (`nvidia-smi` via a debug pod or HAMi metrics) — 22.5 GiB is an upstream figure,
  not an SM120 measurement.
- **ffmpeg is NOT installed** in the init image; libsndfile is bundled in the
  soundfile==0.14.0 wheel. If a runtime path ever needs ffmpeg (it should not — raw PCM
  in), add it to the init container and note it here.
- NeMo installs from the codeload tarball directory with `uv pip install --no-deps`
  (no git in the slim image); the PEP 517 build works upstream via pip on 3.12, but the
  exact uv-from-directory path is untested here.
- Token regenerates on every pod start — anything caching it must re-read.
- Cold-start host RAM: the loader builds the model on CPU first; server limit is 24Gi
  (laptop has 31 GiB). If it OOMs at load, that is the first place to look.
- Licences: keep Apache-2.0 NOTICE/LICENSE-MIMO (model) and OpenMDW-1.1 (encoder) notices
  with any redistribution; nothing is redistributed in this repo.

## Rollback

`replicas: 0` in `apps/amphionlive-voice-control.yaml` (commit; Flux reconciles). The PVC
survives; deleting it frees the disk but costs a ~19.3 GiB re-download on next start.
## Live config and lessons (2026-12-23)
- Runs **NF4** (`AMPHIONLIVE_THINKER_NF4=1`, read by `amphionlive1/model.py` `load_model`, which the VoiceControl runtime
  calls) with `bitsandbytes==0.51.0` added to the venv. Shares the 5090 with Valen FP8: HAMi ledger slices
  (Amphion `gpumem 16384`, Valen `15360`, `gpucores 50` each, hook off via `CUDA_DISABLE_CONTROL`). Card total 27.2 of 32.6 GB.
- The slim uv image has no compilers. The setup init needs **g++** (texterrors from requirements-nemo has no py3.12 wheel)
  and the server needs **gcc + libc6-dev** at runtime (Triton JIT-compiles its CUDA helper on first use). Both are
  apt-installed in the scripts.
- Harmless startup warnings: no ffmpeg (raw PCM path does not need it), `att_context_size=[56, 1]` not in the
  supported list, flash-linear-attention fast path missing (torch fallback; still real time).
- Tested: spoken "Please press the Submit button." (phonon-31m TTS, resampled to 16 kHz) gives
  `click_button {label: Submit}` 4/4, with the tool_call at 0.00-0.05 s after the last speech frame, direct and through the
  Collective (`amphionlive-voicecontrol-9b`, realtime, concurrency 1). `--tts-free` (input.text) returned no tool_call.
- Disk: the first start adds ~30 GB on the laptop PVC. The laptop hit DiskPressure on 2026-12-23 (kubelet GC'd the vLLM
  image and Valen could not start); check free space before adding anything there.
