---
name: minicpm-o-duplex
description: Run, test and troubleshoot MiniCPM-o 5.5 (35B-A3B full-duplex audio + video + FC omni model, issues 201 and 203) on SGLang-Omni GPTQ (live, 4 concurrent sessions, 126K shared FP8 KV) or parked OpenBMB llama.cpp-omni beside NemoChonk on the RTX PRO 6000, published on the LLM Collective realtime door as minicpm-o-5-5. Use when the duplex voice model is down, silent or slow, when testing it with audio/camera frames/FC/voices, when upgrading SGLang-Omni or llama.cpp-omni, or when rolling back.
---

# MiniCPM-o 5.5 full-duplex (SGLang-Omni live, llama.cpp-omni rollback)

## What runs (live since 2026-12-30)
- `apps/minicpm-o-gptq-models-ssd.yaml`: NVMe PVC `minicpm-o-gptq-models-ssd` (32Gi, `local-path`, `talos-210-73x`) holding
  `openbmb/MiniCPM-o-5_5-GPTQ` @ `464196aaa4baf49d33b5dd538f2595522d0123b6` (W4A16 Marlin INT4, 25.45 GB / 65 files,
  marker `.verified-464196aa`, skipped non-causal `assets/token2wav/`). Copied from HDD and SHA-256 verified 2026-12-30;
  original HDD manifest parked at `apps/minicpm-o-gptq-models.yaml.hold` and PVC pruned.
- `apps/minicpm-o-sglang.yaml`: one pod (`2/2 Running`), image `ghcr.io/dbirks/sglang-omni-minicpm` (built by
  `.github/workflows/build-sglang-omni-minicpm.yaml` from `build/sglang-omni-minicpm/`: `zhaochenyang20/sglang-omni:sglang-1.0.0`
  + `sglang-omni` @ `41b98455` + `pr7171.patch` + `/app/bridge.py`):
  - `engine`: `sgl-omni serve --config /config/minicpm_o5_5_sglang.yaml --enable-realtime --port 8000` (native OpenAI Realtime
    + `sglang.*` WS, PCM16). Needs `CAP_SYS_PTRACE` (`pidfd_getfd` for direct CUDA IPC between stage workers) and
    `startupProbe.failureThreshold: 240` (HDD cold load ~8 min).
  - `bridge`: `/app/bridge.py` on `:8066` (Service `minicpm-o-sglang:8066`), translates ModelBest WS schema (`session.init`,
    `input.append` float32 16 kHz, `response.output.delta`/`response.done` float32 24 kHz, `response.tool_call.begin`/`done`,
    `input.tool_result`) to native `:8000` (PCM16), enforces 4 slots (5th gets `server_busy` / WS `1013`), exposes
    `GET /health` (503 when upstream down), `/v1/models`, `/v1/info` (`omni_fc`), `/v1/voices`.
  - Mounts `minicpm-o-models` read-only at `/legacy-models` so `BRIDGE_VOICES_DIR=/legacy-models/voices` serves named voices
    (`default`, `hayley`, `hayley-parent-trap`, `little-my-90s`, `hayley-long`) per session.
- **KV / VRAM budget beside NemoChonk Nano** (RTX PRO 6000 95.59 GiB; NemoChonk holds ~60–63 GiB live, untouched):
  No HAMi request (`NVIDIA_VISIBLE_DEVICES=all`, `CUDA_DISABLE_CONTROL=true`). `perception: 0.03`, `thinker: 0.236`
  (**126,043 shared FP8 `float8_e4m3fn` KV tokens** + `0.36 GiB` GDN state for `max_mamba_cache_size: 5`),
  `talker: 0.020` (6,549 BF16 KV tokens), `speech: 0.025` (`enable_chunk_cuda_graph: false` saves ~0.6 GiB).
- **Collective:** backend `minicpm-o` in `apps/llm-collective-contributor.yaml` → `http://minicpm-o-sglang.default.svc.cluster.local:8066`,
  `concurrency: 4`, alias `minicpm-o-5-5`, model `MiniCPM-o-5.5` (**no client payload changes required**).
- **React playground:** `apps/minicpm-o-ui.yaml` (`https://minicpm-o.beluga-wyvern.ts.net`) → `PLAYGROUND_API_TARGET=http://minicpm-o-sglang.default.svc.cluster.local:8066`.

## Hard-won SGLang-Omni gotchas (why `bridge.py` v4 does what it does)
1. **Official FC system prefix is mandatory in `duplex_protocol: fc`:** Without OpenBMB's `default_sys_prefix_en_no_video` /
   `default_sys_prefix_en_video` (from checkpoint `/models/cap_fc_duplex.py`) in `instructions`, the model wastes its
   45-token non-spoken budget (`0.30 s` listen lags), loops, or goes silent (`hayley` returned `audio_s=0`!). `bridge.py`
   injects the right prefix automatically and places custom `system_prompt` text in `post_audio_instructions`.
2. **SGLang-Omni does NOT render `session.tools` into the prompt:** Tool schemas must be rendered in `post_audio_instructions`
   using OpenBMB's `minicpm4_xml` format (`<tools>[...]</tools>` + `<function name="..."><param name="...">...`). `bridge.py`
   does this automatically when `tools` (or `system.tools`) is provided.
3. **`MiniCPM-o-Demo` playground FC schema:** UI sends `system.segments` / `system.tools` in `session.init` and `input.tool_result`
   with `tool_call_id`; it listens for `response.tool_call.begin` and `response.tool_call.done` (`call: {name, arguments}`).
   `bridge.py` emits both those and `response.output.delta {kind: "tool_call"}`.
4. **Named voices use `tts_reference_audio` ONLY (not `reference_audio`):** Keeps Thinker on its calibrated bundled
   `assets/HT_ref_audio.wav` (avoids turn-taking drift and closer Hayley F0: 214.3 Hz vs ref 228.6 Hz) and saves ~580 MiB VRAM
   in `perception` per custom voice. Override with raw `ref_audio` or `voice_in_thinker: true`.
5. **Reference WAV limit:** SGLang-Omni requires PCM16 WAV ≤ 1 MiB (`MAX_REFERENCE_AUDIO_BYTES`). `bridge.py` auto-downsamples
   48 kHz WAVs in memory to 16 kHz mono PCM16 (`hayley`: 1.58 MB → 528 KB; `little-my-90s`: 1.21 MB → 405 KB).
6. **Transcript event name:** SGLang-Omni emits `response.output_audio_transcript.delta` (not only `output_text.delta`).
7. **`speech` stage caches unique reference voices in VRAM** (`prompt_cache_capacity=max_open_sessions`). With `default` +
   `hayley` + `little-my-90s` loaded, `speech` peaked at ~4.8 GiB (still **1,691 MiB free** on the card after full N=4 + FC + vision).
8. **`MiniCPMO` hybrid KV sizing:** `native_stages.py` ignores `kv_cache_bytes` for the hybrid 5.5 thinker; adjust
   `thinker.gpu_memory_fraction` (`0.01` ≈ 0.96 GiB ≈ ~100K FP8 KV tokens).

## Measured (2026-12-30, image o55-41b98455-pr7171-v4)
- Startup: `~7m08s` (`427.9 s`: `pipeline=417.8 s`, `http_setup_and_warmup=10.1 s`) from NVMe (vs `467.3 s` warm-cache HDD —
  most startup time is stage init + FlashInfer/CUDA graph setup, not disk I/O).
- N=4 concurrent via `:8066` (`default`, `hayley`, `little-my-90s`, `default`): **4/4 ok**, `setup=0.11–0.35 s`,
  `lag_p50=0.30–0.43 s`, `lag_max=0.83–0.89 s`, clean answers; 5th session gets `server_busy` / WS `1013`.
- Native FC via `:8066` (`get_time`, `add_numbers`): both emitted `tool_call.begin`/`done`/`delta`, accepted `input.tool_result`,
  and spoke the returned result verbatim (`lag_p50=0.136–0.143 s`).
- Vision (`omni`, 640×480 JPEG): `lag_p50=0.187 s` (first cold frame `2.05 s`), clean answer.
- Barge-in (native `:8000`): stopped mid-sentence within 1 unit (`u=7`).
- Co-residence stress (N=4 duplex + NemoChonk Nano @ 247K context): wall `4.92 s`; NemoChonk `200` (`256` tok in `1.19 s`,
  `215.6 tok/s`); zero restarts.

## Rollback to llama.cpp-omni
`apps/minicpm-o.yaml` (`replicas: 0`) and `minicpm-o-models` PVC stay intact. To roll back:
1. `replicas: 1` in `apps/minicpm-o.yaml`, `replicas: 0` in `apps/minicpm-o-sglang.yaml`.
2. Point `apps/llm-collective-contributor.yaml` (`concurrency: 1`) and `apps/minicpm-o-ui.yaml` back to
   `http://minicpm-o.default.svc.cluster.local:8066`.

## Parked: llama.cpp-omni details (historical / rollback)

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
