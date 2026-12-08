---
name: pennyroyal-flashnext
description: Deploy and operate Pennyroyal (jpezzulli/sglang-rtxpro6000, an SGLang fork) serving Qwen3.8-Flash-Next with NVMe-backed PLE and HiCache/NIXL prefix persistence on this 46GB-RAM, single RTX PRO 6000 node. Use when staging the RadixArk checkpoint, building the NVMe-PLE overlay, booting or tuning the pennyroyal-flashnext Deployment, benchmarking agentic prefix reuse (issue 135), or pointing a client (pi, curl) straight at the engine over the LAN/tailnet emergency doors instead of the LLM Collective.
---

# Pennyroyal Flash-Next on home-k8s

Manifests: `apps/pennyroyal-*.yaml(.hold)`, `apps/agentic-prefix-bench.yaml.hold`,
`apps/flashnext-radixark-*`. Issue #135 is the system of record (body = runbook, comments = priority).

## Facts that are easy to get wrong
- **Pin by index digest and verify it yourself.** The issue body quoted `sha256:1d71b02...` for v2.5.2;
  that is actually v2.5.0. Check with an anonymous GHCR token:
  `curl -s "https://ghcr.io/token?scope=repository:jpezzulli/sglang-rtxpro6000:pull"`, then
  `curl -sI -H "Authorization: Bearer $TOK" -H "Accept: application/vnd.oci.image.index.v1+json" https://ghcr.io/v2/jpezzulli/sglang-rtxpro6000/manifests/<tag>`
  and read `docker-content-digest`. Compare releases with `git diff pennyroyal-vA pennyroyal-vB -- configs/pennyroyal scripts/pennyroyal`.
- **Profile is the first ARG** (`next`), not an env var; the entrypoint rejects any extra args. All tuning
  is env. Hard-coded by the recipe: port 8001, served name `pennyroyal`, context 524,288, no API key.
- **Image USER is the name `penny`**: set `runAsUser/runAsGroup: 1000` or `runAsNonRoot` refuses to start.
- **local-path is hostPath**, so `fsGroup` is ignored: chown `/cache` `/nixl` (and the models tree) to
  1000 in an initContainer or the prep Job.
- **The NVMe-PLE overlay is absolute symlinks into the source.** Source and overlay must share one PVC
  mounted at the SAME path (`/models`) in the prep Job and the server, or the preflight fails.
  `prepare_ple_nvme.py --source ... --output ...` needs no GPU, streams 8 MiB chunks, refuses an existing
  output (skip when `ssd-stream.json` exists).
- **Keep `.cache/huggingface/download/*.metadata`** when copying the checkpoint (`rsync -a`). Without it
  the NIXL namespace helper re-hashes every safetensors file on every start. Moving the mount path or
  touching mtimes creates a new NIXL namespace (cold cache).
- **NIXL cleanup is whole-filesystem** (85%/80% watermarks in `nixl-posix-frspec.toml`, overridable via
  `NIXL_CONFIG`) plus the soft `SGLANG_HICACHE_NIXL_MAX_CACHE_GB` budget. On shared local-path that means
  it trims itself when the node disk passes 85%, before kubelet's 90% eviction.
- **No prompt data on disk (our ZDR requirement)**: the recipe hard-codes `--hicache-storage-backend
  nixl` (restart-persistent prefix cache on /nixl) with no env switch. The Deployment runs a /tmp copy of
  `configs/pennyroyal` with the three `--hicache-storage*` flags sed-stripped and grep-verified (fails
  closed). In-process GPU radix + host-RAM HiCache reuse still work; restart persistence is given up.
  /nixl is then a 64Mi RAM emptyDir (only namespace-identity.json lands there).
- **Host RAM**: upstream default = 47.68GiB pinned PLE + 32GB pinned HiCache, impossible at 46GB. Use
  `PENNY_PLE_BACKEND=nvme` and a modest `PENNY_HICACHE_SIZE_GB` (12 since 2026-10-26; ~10.4 GiB node MemAvailable left).
- **Driver**: toolchain is CUDA 13.3 (upstream qualified on driver 610.57.04) but the torch wheels are
  cu130, and the smoke Job PASSED on this node's 580.167.08 (2026-09-28): torch/matmul, sgl_kernel,
  flashinfer, triton imports, and a triton JIT kernel. Real-load nvcc-13.3 JIT is still unproven.
  Re-run `apps/pennyroyal-cuda-smoke.yaml.hold` after any driver or image bump (rename the Job each run;
  triton `@jit` needs a real .py file, not a stdin heredoc).
- **Pre-pull the 9.1GB image on the node.** GHCR's CDN stalls/resets single streams from this network,
  so the kubelet pull of the 5.4GB + 3.2GB layers times out (a Job can burn its whole deadline in
  ImagePullBackOff). Loop `talosctl image pull --namespace cri <image@digest>`: containerd resumes the
  partial layers and it converges (took 4 attempts).
- Whole card: the recipe uses `--mem-fraction-static 0.981`; scale ninfer and muse to 0 first.

## Measured on this node (2026-09-28, v2.5.3, A0: NVMe PLE, HiCache 8GB, NIXL off)
- Cold boot to ready ~7 min (weights 175s). KV 824,384 fp8 tokens; HiCache host pool 6.66GB + 1.4GB.
- Host RAM: node MemAvailable dips to ~8.3GB during weight load (pod WS 17.6GB peak), settles ~13.7GB.
  Do not co-schedule anything memory-heavy during a Pennyroyal boot.
- Pod memlock is 8192 KiB (containerd default); fine with NIXL off, revisit if io_uring/NIXL returns.
- Agentic bench (70K prefix, 6 turns): cold TTFT 19.0s, warm TTFT 0.43s median, decode 165-217 tok/s.
- Staging: rsync HDD to NVMe ~114MB/s (19 min for 137GB); prepare_ple_nvme.py took 2.5 min (48GB).

## Prefix-cache capacity under multi-agent load (2026-10-26)
Symptom: several agents with 190K-410K-token contexts (~1.17M total) take turns; cache hit collapses and
every turn re-prefills from the shared 13,440-token system prompt (ReqTimeStats `cached_input_len=13440`).
When the working set fits, hits are ~93% and TTFT ~0.2 s. Eviction is LRU, so it always drops the
context needed next. Analyse a log with ReqTimeStats (token-weighted `cached_input_len / input_len`,
queue/prefill ms) and `/metrics` deltas of `sglang:cached_tokens_total{cache_source=device|host}`.

What is and is not the bottleneck:
- **Mamba slots DO cap concurrency** (corrected 2026-11-02; this note used to say they were not).
  `resolve_max_num_reqs()` in `python/sglang/srt/mem_cache/kv_cache_configurator.py` sets
  `effective = min(MAX_RUNNING_REQUESTS, MAX_MAMBA_CACHE_SIZE // ratio)`. With
  `--mamba-radix-cache-strategy extra_buffer` + the overlap scheduler the ratio is **5** (3 slots per
  request + 2 ping-pong buffers); `extra_buffer_lazy` makes it 4 but is only qualified on Pennyroyal's
  27B profile, not Flash-Next. So `6 / 24` silently ran **4** (`/get_server_info` ->
  `internal_states[0].effective_max_running_requests_per_dp`; the boot log says "max_running_requests is
  capped to N by the mamba state cache"). `mamba usage` in decode logs reads low because live requests
  hold ~4 slots; admission reserves 5. Always set `MAX_MAMBA_CACHE_SIZE >= 5 x MAX_RUNNING_REQUESTS`.
  Cost: ~57 MB VRAM per slot (36 linear layers x 48 v-heads x 128 x 128 bf16 + conv state), ~7.5K fp8 KV
  tokens per slot out of the GPU pool. Measured: 6/24 -> token_capacity 855,616 (kvcache 10.405 GB);
  8/40 -> 722,496 (-133K, ~8.3K tokens per extra slot incl. per-request spec buffers; mamba ssm 2.16 GB +
  conv 0.08 GB) and then **FAILED TO BOOT (2026-11-02, reverted)**: `--hicache-size` is split by GPU pool bytes,
  so the host mamba pool grew 1.42 -> 2.36 GB (host KV 9.99 -> 9.08 GB), and `host_memory_budget_bytes()`
  (`pool_host/base.py`: `psutil.virtual_memory().available - 10 GiB` reserve, checked after the host KV pool is
  pinned) only had 1.35 GB -> `ValueError: Not enough host memory available. Requesting 2.36 GB`. 24 slots
  passed with ~0.07 GB to spare. Any raise needs ~1 GB more node MemAvailable at boot (stop another
  talos-210-73x pod) or a smaller `PENNY_HICACHE_SIZE_GB` (~10 for 8/40, costs host-L2 tokens), or
  `extra_buffer_lazy` (ratio 4, same 24 slots -> 6; unqualified on Flash-Next). Upstream: jpezzulli/sglang-rtxpro6000#5 (closed, by design);
  Pennyroyal v3.1.4 (2026-10-29) still defaults to 4 / 24 with the same ratio. UPDATE 2026-12-08:
  `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` (ratio 4) is now LIVE on v3.2.0 (15 / 60) - sgl #43204 was fixed by #47680;
  see the v3.2.0 section below.
- **The GPU KV pool is.** 824,384 fp8 tokens is a recipe **cap** (`configure_max_total_tokens 824384`,
  overridable with `MAX_TOTAL_TOKENS`), not the memory limit. Boot leaves ~4.06 GB VRAM free after CUDA
  graphs, and upstream qualified `MAX_TOTAL_TOKENS=1000000`. fp8 costs ~12.4 KB/token (target 9.44 GB +
  MTP draft 0.78 GB for 824,384), so 1,000,000 needs ~2.2 GB more and leaves ~1.9 GB. That is the
  quality-neutral next lever. Never lower it.
- **The host HiCache tier is inclusive, not additive.** Write-through backs up every GPU node, and only
  GPU-evicted leaves are host-evictable (`_is_host_leaf` requires `node.evicted`). So distinct cached
  tokens are roughly max(device, host), not device + host. The boot log warns when the host is smaller
  than the device pool. Host KV is ~13.3 KB/token (incl. the MTP layer) and gets ~83% of the setting, so
  parity with 824K device tokens is `PENNY_HICACHE_SIZE_GB` ~13, and covering a ~1.2M-token working set
  needs ~20. That is not affordable on 46 GB of RAM. Growing the GPU pool is the cheaper lever.
  `--hicache-size` is split across host KV (+QSA) and host mamba in proportion to their GPU pool bytes
  (`_split_hicache_size`). At 12: KV 750,656 tokens / 9.99 GB, mamba 1.42 GB, QSA 0.62 GB.
- **Scheduling:** `--schedule-policy lpm` (sed-injected, fails closed) admits the waiting request with
  the longest cached prefix first, instead of fcfs. Collective concurrency 8 (was 12) keeps fewer
  contexts in flight.

Applied 2026-10-26 (one restart): HiCache 8 to 12, lpm, contributor concurrency 12 to 8. Measured:
- Boot ~6 min to "fired up". KV still 824,384 fp8. Server args showed `schedule_policy: lpm`,
  `hicache_size: 12` and `hicache_storage_backend: None`.
- Node MemAvailable was 13.1 GiB steady before. It rose to ~27 GiB while the old pod was gone, never
  dipped during weight load, and fell to a 9.9 GiB minimum, ~10.4 GiB steady, once the pinned host pool
  was allocated. Shmem went from 8.6 to 12.25 GiB. The 2026-09-28 "dip to 8.3 GB" was measured with
  other pods resident.
- fp8 quality probe: math 8/8, executed code 4/4, tools 3/3 (incl. round trip), and a 3-needle test at
  256K tokens 3/3. Cold prefill 44 s; second turn 1.9 s with 256,000 cached. Spec accept length ~2.9-3.3.

**NVFP4 KV: evaluated, NOT applied (do not enable on this fork without a fix).**
- The access registry allows nvfp4 KV only with prefill=`flashinfer` (fp8 dequant workspace) and
  decode=`trtllm_mha` (XQA native FP4 on SM120). The default backend here is flashinfer for both, which
  fails `_handle_kv4_compatibility` and the decode access check, so you would need
  `--decode-attention-backend trtllm_mha`. It also needs `MAX_TOTAL_TOKENS` raised (~1,465,536 at the
  same bytes), or the pool stays capped at 824,384.
- The blocker: `pool_host/mha.py` (MHATokenToKVPoolHost) assumes unpacked KV. It sizes tokens as
  `head_num*head_dim*itemsize`, while FP4 rows are `head_dim/2` wide. `jit_transfer_hicache_one_layer`
  moves only `k_buffer/v_buffer`, never `k_scale_buffer/v_scale_buffer`. With write-through HiCache,
  every backup reads two tokens' worth and every host restore overwrites neighbours with stale scales:
  silent KV corruption. Quick quality probes only hit GPU-resident prefixes, so they would not catch it.
  Revisit only if upstream makes the HiCache host pool FP4-aware, or HiCache is disabled.

## v3.2.0 upgrade and lever A/B (2026-12-08, 300 W, live traffic on the card)
Image `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.2.0@sha256:ed9014de1bed79554b58a1309557b68343340f0079a5f61354b31e7962457281`
(index digest; pre-pulled with a `talosctl image pull --namespace cri` loop, 2 attempts). Both sed anchors
(`--enable-metrics `, `--max-running-requests "$MAX_RUNNING_REQUESTS"`) are unchanged in 3.2; NIXL=off guard fine.
Same CUDA 13.3 toolchain as 3.1.7 on driver 580.167.08: no smoke re-run needed.
- **Host RAM: 3.2 needs ~2 GB more at boot.** HiCache 10 failed the 10 GiB-reserve check twice
  (mamba host pool 2.18 GB vs 1.88 free; then QSA 0.46 GB vs -0.05 free). **HiCache is 8 now** (host KV
  449,792 tokens / 5.99 GB). So raising HiCache (old lever 6) is off the table without freeing node RAM.
- **Lever 6 (bigger HiCache) result, 2026-12-08: ROLLED BACK.** Tried in effect: 3.2 at HiCache 10 (the floor of the
  13-16 GB ask) failed the boot host-reserve check twice, so anything larger cannot boot either; reverted to 8.
  Re-try only after freeing node RAM (move memory-heavy pods off talos-210-73x) - then step 10 -> 13 and re-check.
- **Final-config soak, 2026-12-08 03:34-03:41 (6.5 min, real Collective traffic, 30 s samples):** 0 restarts,
  Ready throughout, 0 error/traceback/OOM log lines; up to 3 running / 3 queued, gen 185-547 tok/s, KV usage <= 0.32.
- **Soak honesty note:** the per-step windows on 2026-12-08 were ~7 min commit-to-commit (02:40 3.2.0, 03:00 auto-KV,
  03:07 skip-decode-lock, 03:15 adaptive, 03:22 fixed-w4, 03:27 keep adaptive), of which ~3 min was boot, so each
  intermediate config served real traffic ~3-4 min, not 5+. The kept levers are cumulative, and the final pod (all of
  them, started 08:29:54Z) ran 12+ min with 0 restarts; its only error-matching log lines are the known boot warnings
  (context_length 524288 > derived 262144, mrope rope_parameters keys) present on 3.1.7 too. If a lever is ever suspected,
  re-soak it in isolation for 10+ min.
- **MTP policy re-done as 10-min soaks (2026-12-08 03:42-04:08, conc_sweep C8+C12 waves back to back, 2000 in / 512 out,
  plus live traffic):** adaptive 29 waves, C8 mean 463 (380-572), C12 mean 540 (186-653); fixed-w4 23 waves, C8 mean 391
  (136-490), C12 mean 459 (163-697). Both 0 restarts, 0 error lines. **adaptive kept** (+18% mean, fewer collapses).
  The skip-decode-lock + auto-KV levers ran under this same load the whole time (15 running cap, no OOM/alloc errors),
  so the adaptive soak doubles as their 10-min soak on the final config.
- Load: weights 84 s (fastsafetensors; 3.1.7 ~175 s), ready ~3 min after container start.
- `MAX_TOTAL_TOKENS` unset: auto pool **1,051,136** fp8 tokens (1,049,536 with 15 running), ~3.5 GB VRAM left
  after graphs; no OOM under C12/C15 sweeps. (Upstream's 1,140,672 is at 24 slots, we hold 60.)
- `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`: ratio 5 -> 4, **15 running at 60 slots** (`effective_max_running_requests_per_dp` 15),
  no "Can not alloc mamba cache" (sgl #43204 fixed by #47680). Collective prod concurrency 12 -> 15.
- `--enable-int8-mamba-checkpoint`: **not usable** - 3.2 raises ValueError with `--enable-hierarchical-cache`
  (host-offload path is not int8-aware). Only an option if HiCache is dropped.
- `PENNY_MTP_POLICY`: tiered (default) = W8 at C1 and W4 at batch >= 2, so it equals fixed-w4 under load.
  adaptive C8 585/585, C12 678/677 (steadiest, C1 decode ~220 tok/s); fixed-w4 C8 609/373, C12 703/656.
  **Kept adaptive.**
- Tool calls: issue #213 (a string argument containing a literal `</parameter>` is cut there by the
  qwen3_coder parser) reproduces on BOTH 3.1.7 and 3.2.0 - pre-existing, not a 3.2 regression.

conc_sweep.py (2000-token prompts, 512 out, aggregate tok/s; live traffic skews single waves):

| config | C1 | C6 | C8 | C12 | C15 |
|---|---|---|---|---|---|
| v3.1.7, 12 running, cap 1.0M | 119 | 242 | - | 277 | - |
| v3.2.0, HiCache 8, cap 1.0M | ~146 | 469 | 372 | 447 | - |
| + auto KV pool | 153 | 512 | - | 686 | - |
| + skip-decode-lock, 15 running | 106-150 | 508 | 409 | 638-676 | 611 |
| + MTP adaptive (final) | 127 | - | 585 | 678 | - |

## Order of operations
1. RadixArk download to HDD staging (`flashnext-radixark-download-*`), then retire that Job to `.hold`.
2. Free NVMe space (user approves the list), unhold `pennyroyal-pvcs`.
3. Unhold `pennyroyal-stage-model` (rsync HDD to NVMe, tokenizer sha check, overlay prep), retire after.
4. CUDA smoke Job. 5. Scale ninfer + muse to 0, unhold `pennyroyal-flashnext`, watch `memlock=` line,
   `/health`, and `The server is fired up and ready to roll!`. 6. `agentic-prefix-bench` per arm.

## Exposure (post-teardown, 2026-10-10)
The llm.birks.dev KServe/Envoy/KEDA gateway stack is **gone** (history: issues #95/#135, teardown
research #144). Consumers connect to the Service directly: the LLM Collective contributor runs
`url: http://pennyroyal-flashnext.default.svc.cluster.local:8001` (protocols openai+anthropic,
concurrency 8 since 2026-10-26; SGLang runs 4 (24 mamba slots // 5) and queues the rest, the dev contributor runs 2). Do not write Backend/AIServiceBackend/KEDA manifests — those
CRDs no longer exist on the cluster.

## Emergency direct doors (no collective, no internet) — apps/pennyroyal-emergency-access.yaml
Two unauthenticated doors straight onto the engine, for when the Collective (or its gateway, or the
node's internet) is down and we still want the primary model. Both serve the **engine's own** model id
`pennyroyal` (from `--served-model-name`), NOT the Collective alias `qwen3-8-flash-next`.

- **LAN / disaster door:** MetalLB LoadBalancer `http://10.0.0.204:8001/v1` (`Service pennyroyal-direct`,
  `externalTrafficPolicy: Local`, pinned to `main-pool` via `metallb.io/loadBalancerIPs`). Fixed IP on
  purpose: the node's DHCP address drifts, this one does not. Works with the internet fully down.
  Pool 10.0.0.200-205: .200/.201 ingress-nginx, .202 pihole, .203 frigate WebRTC, **.204 = this**, .205 free.
- **Tailnet door:** Ingress class `tailscale`, host `pennyroyal` →
  `https://pennyroyal.beluga-wyvern.ts.net/v1` (provisions its own ts node + LE cert; needs internet, so
  it is for off-site / collective-only breakage, not for outages).

```bash
curl -s http://10.0.0.204:8001/v1/models
curl -s -X POST http://10.0.0.204:8001/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"pennyroyal","messages":[{"role":"user","content":"say OK"}],"max_tokens":60}'
```

Verified 2026-12-08: chat, `tool_calls`, `chat_template_kwargs.enable_thinking` false→no reasoning, and
`reasoning_effort` accepted at minimal/low/medium/high/xhigh/max (effort otherwise pinned server-side by
`PENNY_REASONING_EFFORT`). No API key; extra headers are ignored.

**pi config** (`~/.pi/agent/models.json`, providers `home-lan` / `home-tailnet`): `api:
openai-completions`, dummy `apiKey: "local"` with `authHeader: false`, and compat
`supportsDeveloperRole: false`, `supportsReasoningEffort: false`, `thinkingFormat: "chat-template"`,
`chatTemplateKwargs: { enable_thinking: {"$var":"thinking.enabled"}, reasoning_effort:
{"$var":"thinking.effort"} }` — SGLang wants thinking flags inside `chat_template_kwargs`, and Pi's
URL auto-detection does not know this host. Then `pi -p --model home-lan/pennyroyal` (or
`home-tailnet/pennyroyal`); model name in `/model` shows as "Qwen3.8-Flash-Next (home …)", 524K context,
vision on, cost 0.
