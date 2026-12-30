---
name: minicpm-o-duplex
description: Run, test and troubleshoot MiniCPM-o 5.5 (35B-A3B full-duplex audio + video omni model, issue 201) on OpenBMB llama.cpp-omni beside NemoChonk on the RTX PRO 6000, published on the LLM Collective realtime door as minicpm-o-5-5. Use when the duplex voice model is down, silent or slow, when testing it with audio or camera frames, when upgrading llama.cpp-omni or the GGUFs, or when deciding where else it could run.
---

# MiniCPM-o 5.5 full-duplex on llama.cpp-omni

## What runs
- `apps/minicpm-o-models.yaml`: PVC `minicpm-o-models` (local-path NVMe, talos-210-73x) + Job that pulls the official
  `openbmb/MiniCPM-o-5_5-gguf` @ `409762fc` Q4_K_M bundle (24.7 GB, sha256 per file, 8-way ranged, resumable).
  Marker `.verified-409762fc`. Layout is fixed: llama.cpp-omni derives `vision/ audio/ tts/ token2wav-gguf/` from `-m`.
- `apps/minicpm-o.yaml`: one pod, three containers from `ghcr.io/dbirks/minicpm-omni` (built by
  `.github/workflows/build-minicpm-omni.yaml` from `build/minicpm-omni/Dockerfile`: llama.cpp-omni at a pinned commit,
  CUDA 12.8, sm_120 only, plus MiniCPM-o-Demo `o5.5` `cpp/gateway.py` + `cpp/worker.py`):
  - engine `llama-omni-server` on 127.0.0.1:19095. The start script POSTs `/v1/stream/omni_init` once (upstream
    requirement; without it there is no inference context) and only then touches `/run/omni/ready` (startup probe).
  - worker 127.0.0.1:22465 (normalizes `session.init`, relays to the engine WS `/backend`), registers itself with
  - gateway :8066 (Service `minicpm-o:8066`): `GET /v1/models`, `/health`, `WS /v1/realtime?mode=audio|omni`.
- Collective: backend `minicpm-o` in `apps/llm-collective-contributor.yaml` only (prod concurrency 1),
  `types: [realtime]`. Ids `minicpm-o-5-5` / `david-birks/minicpm-o-5-5`.

## Why these choices
- **GPU sharing without touching NemoChonk:** NemoChonk claims the whole card in HAMi (`gpumem 97800`) but Basalt
  holds ~58 GB. This pod requests NO `nvidia.com/gpu`; it sees the card through `runtimeClassName: nvidia` +
  `NVIDIA_VISIBLE_DEVICES=all` (+ `CUDA_DISABLE_CONTROL=true`). HAMi does not know about its ~25.5 GB, so keep
  an eye on the total (`kubectl exec <gpu-power-limit pod on talos-210-73x> -- nvidia-smi`): 83.6 / 97.9 GB with both.
  Owner approved this placement on 2026-12-29; the PRO 6000 is otherwise hands-off (350 W cap untouched).
- **One session:** the engine and worker are single-session by design (upstream). A second WS gets
  `server_busy` / close 1013 from the gateway, and the Collective 429s first because concurrency is 1.
- **Q4_K_M, not Q8_0:** Q8_0 + parts is ~40 GB, more than is free beside NemoChonk.
- Engine env from upstream `docs/SKILL.md`: `OMNI_TTS_RETRY_FIRST=1` (first voice 2.1 s to 0.9 s), `OMNI_O5_*`.
  The `LLAMA_MOE_*` / `--moe-slot-bank` flags are for SSD expert streaming on Macs and are not used (all in VRAM).
- Not vLLM-Omni / SGLang-Omni: both are BF16-only today (~66-72 GB), no ROCm, no images. They are the route to
  several concurrent sessions if the model earns a whole card.
- No AMD path: no runtime documents ROCm; llama.cpp-omni on Vulkan is untested for this model's layers.

## Protocol (NOT OpenAI realtime)
`session.init {payload: {mode: "full_duplex", input_mode: "audio"|"omni", system_prompt}}` -> `session.created`;
then one `input.append {input: {audio: base64 float32 PCM 16 kHz mono, exactly 1 s, input_id, video_frames: [jpeg
base64]}}` per second in real time (omni mode needs a frame in every unit). Replies: `response.output.delta`
(kind text/audio/listen) and `response.done` (text + `audio` = base64 float32 PCM **24 kHz** mono). Close with
`session.close`. The Collective passes the query (`mode=`) through and swaps `model=` for the local id.

## Test it
```bash
kubectl port-forward svc/minicpm-o 18066:8066 &
curl -s localhost:18066/v1/models
uv run --with websockets --with numpy python .agents/skills/minicpm-o-duplex/scripts/duplex_client.py \
  ws://localhost:18066/v1/realtime question16k.wav out --tail 10 [--frame picture.jpg]
ffmpeg -f f32le -ar 24000 -ac 1 -i out.raw -ar 16000 -ac 1 -sample_fmt s16 out.wav   # then qwen3-asr it
```
Test speech: phonon-tts `POST /v1/audio/speech` (svc/phonon-tts:8880), re-mux to 16 kHz s16 with ffmpeg.
Through the Collective: same client with `wss://llm-collective.e-gineering.com/v1/realtime?model=minicpm-o-5-5`
and `--header "Authorization: Bearer $LLMC_API_KEY"` (run under `bash -lic` so the key comes from the env; never print it).

## Measured (2026-12-29, image o55-0f7114f)
- Cold start ~25 s after the image is present (25 GB from NVMe + omni_init). VRAM ~25.5 GB.
- Gotcha: the engine binds 127.0.0.1, so its liveness probe must be `exec curl`; an `httpGet` with `host: 127.0.0.1`
  probes the NODE loopback and killed the engine every ~2 min (fixed the same day).
- Units arrive once per second on schedule (keeps up with real time). First audio ~0.5-0.6 s BEFORE the end of
  the 10 s trailing silence the client sends, i.e. it starts answering during the user's pause.
- Speech is clean: qwen3-asr transcribed a reply word-for-word.
- Vision (omni, one 640x480 JPEG per unit): named a red circle and blue square on white correctly.
- Barge-in: a second question spoken over a story stopped the story within the next unit (~1 s) and got
  "Two plus two is four." as the interruption ended.
- Not yet measured: function-calling mode (fc_mode false here; upstream says it costs ~1.25x real time on an M5),
  long sessions (context window slides; `-c 16384`).

## Rollback
`replicas: 0` in apps/minicpm-o.yaml + delete the `minicpm-o` backend block in the contributor. NemoChonk is untouched.

## React playground + native FC (#203)

- UI: `apps/minicpm-o-ui.yaml` on dave-droid (CPU only, needs the `dedicated=pascal` toleration), tailnet-only
  https://minicpm-o.beluga-wyvern.ts.net. Image `build/minicpm-o-ui/` (workflow `build-minicpm-o-ui.yaml`): upstream
  MiniCPM-o-Demo o5.5 `app/` at the bridge's pin, `vite build` with `VITE_PLAYGROUND_DEFAULT_API=/` and
  `VITE_PLAYGROUND_ALLOW_FC=1`, run as gallery scene service (127.0.0.1:10032) + `vite preview` :9529 whose proxy
  carries `/v1/` + `/e/` (ws) to `minicpm-o:8066` and `/api/demos` + `/demos` to the gallery. Not a static SPA.
- Gotcha: `vite preview` 403s unknown Host headers and IGNORES `__VITE_ADDITIONAL_SERVER_ALLOWED_HOSTS`; the image
  seds `preview.allowedHosts` to read `PLAYGROUND_ALLOWED_HOSTS` (comma list) at runtime.
- Gotcha: a new GHCR package's first push can be "denied" even with the source label; re-running the job worked.
- FC backend: omni_init `fc_mode:true`, and the worker container appends `omni_fc` to `worker.CAPABILITIES` via a
  `python3 -c` launcher (upstream hard-codes the list). Check: gateway `/v1/info` workers[].capabilities.
- The engine picks FC per session from `session.init` `fc_duplex` and rebuilds its context when the mode differs from
  the warm one: with FC warm, a plain duplex session (Collective, duplex_client.py) waits ~4.8 s for `session.created`.
- Search scenes (SERP/Tavily keys) and the subagent scene (E2B/Claude keys) have no credentials and fail closed.
- Retention: client/proxy traces, session storage and rendered-audio dirs are unset (upstream defaults off).
- Still one realtime slot: an open playground tab blocks Collective callers.

## Custom voices (deployment-wide)

- llama.cpp-omni's output timbre comes from `token2wav-gguf/prompt_cache.gguf`, loaded once at startup. Session
  `ref_audio*` only reaches the LLM prompt (and cpp/worker.py strips voice keys anyway). Per-session cloning needs
  upstream's PyTorch server (BF16, ~70 GB) or an engine patch that loads several caches and picks one per session.
- Build a voice: `apps/minicpm-o-voices.yaml` (GPU Job on the 5090 + install Job on talos-210-73x). Feed the clip
  with `kubectl exec -i <build-pod> -c build -- sh -c 'cat > /work/ref.wav.part && mv /work/ref.wav.part /work/ref.wav' < clip.wav`
  (mono 48 kHz PCM16, clean single-speaker speech, HARD MAX ~20 s: the DiT att cache is 1000 frames at 50/s, a 39.6 s clip dies with "expanded size of the tensor (1000) must match ... (1980)"; 19.5 s worked, 680 MB cache). Clips stay OUT of git (public repo, copyrighted audio).
  The install pod fetches the cache over the `minicpm-o-voice-build` Service and writes `/models/voices/<name>/`.
- A 15 s clip gives a ~520 MB cache (default is 211 MB); the engine accepts it. Select with `MINICPMO_VOICE` in
  apps/minicpm-o.yaml (`default` = upstream voice); start-engine.sh builds a symlinked model dir in /run/omni/models.
  Check the engine log for `prompt voice template loaded from /run/omni/models/token2wav-gguf/prompt_cache.gguf`.
- Two places take the voice: Token2Wav (`prompt_cache.gguf`, timbre) and the LLM's per-session reference-audio
  prefill (its speech tokens follow it). The install Job also writes `voices/<name>/ref.wav` and start-engine.sh
  exports `OMNI_O5_DEFAULT_REF_AUDIO` to it (log line `llm ref audio: ...`). Cartoon voices only half transfer
  (90s Little My clip 400 Hz median F0, output ~254 Hz); natural adult voices transfer better.
- Changing start-engine.sh (a ConfigMap) does NOT roll the pod: bump `home-k8s/config-rev` too.
- Pick clips by transcript + pitch: segment with ffmpeg silencedetect, transcribe each piece (Collective
  qwen3-asr-1-7b), and compare median F0 per chunk to catch other speakers (narrators, co-stars).
- Gotchas: convert_o5_t2w.py must sit at `<x>/tools/omni/convert/` (it does `parents[3]`); piping 500 MB through two
  `kubectl exec` websockets broke mid-stream.
