---
name: qwen4-serving
description: Serve Qwen4-35B-A3B (RadixArk NVFP4, PLE n-gram table offloaded to host RAM) on SGLang on the laptop RTX 5090 (apps/qwen4-35b-sglang.yaml, issue 181) - staging, the cookbook flags, how VRAM splits between weights, the MTP or DFlash2 drafter, KV and recurrent (mamba) state, which KV dtypes work with which drafter, the OOM traps, prefix-cache behaviour, and how to benchmark. Use when tuning, re-deploying, moving or rolling back the Qwen4 engine, or sizing any hybrid GDN model on a 32 GB card.
---

# Qwen4-35B-A3B on SGLang (laptop RTX 5090)

Files: `apps/qwen4-35b-models.yaml` (PVC `qwen4-35b-models`, download Jobs, image pre-pull) and
`apps/qwen4-35b-sglang.yaml` (Deployment + ClusterIP Service `qwen4-35b-sglang:8000`, served name `qwen4-35b-a3b`).
The manifest header logs every run with numbers; issue 181 has the full write-ups.

## Artifacts (pinned)
- `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3` (46.92 GB, 11 shards). ModelOpt experts-only: routed experts NVFP4
  W4A4, the 20B-param PLE n-gram table FP8, everything else (GDN, QSA + indexer, shared experts, MTP head) BF16.
- `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21` (0.79 GB, BF16, block 8).
- Image `lmsysorg/sglang:qwen4@sha256:a574b8c4…` = sglang `0.5.24.dev1+gcd1dc28`, CUDA 13.0 (matches driver 580).
  Flag source of truth: SGLang main `python/sglang/cli/_commands/RadixArk--Qwen4-35B-A3B-NVFP4.json` and
  `docs/src/snippets/configs/Qwen/qwen4.jsx` (the cookbook page renders commands client-side; read these instead).
- Download is the long pole at home (~13 MB/s house-wide; the EdgeRouter caps the k8s nodes at 80 Mbit/s since
  2026-12-04). The Job checks every file's byte size against the HF tree API at the pinned revision.

## Memory model (what decides everything)
- GPU: main weights **23.37 GB** with `--ple-offload-embedding`. MTP head **+3.51 GB** (BF16). DFlash2 draft **+1.28 GB**.
- Host: the FP8 PLE is pinned in host RAM (~20 GB, shows as SHARED on the node). Pod ~25.5 GiB of a 27 GiB limit;
  the laptop is left with ~1.8 GiB available. Nothing else fits on that node while this runs.
  `--ple-offload-backend file` (HMM mmap from NVMe) DOES boot on the 5090 and frees ~19 GiB of host RAM, but on this
  Thunderbolt eGPU it cut decode to 46-137 tok/s (run 7b/7c, 2026-12-05) even with the file fully in page cache and
  `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=0`: GPU HMM faults over TB are the cost. Keep the PLE pinned here.
- `--language-model-only` (skip the vision tower) is refused for `Qwen4ExpForConditionalGeneration` in the qwen4 image.
- KV floor: measured 5,357 B/token = NVFP4 K+V 2,880 + FP8 QSA indexer 1,280 (fixed for any KV dtype) + padding.
  No engine stores less (Basalt/llama.cpp/Radiance 10-12 KiB). A bigger pool only comes from smaller GPU weights
  (every public quant is experts-only, 23.4 GB; FP8 attention/GDN saves ~1.2 GB).
- KV per token (10 full-attention layers): FP4 ~5 KB (the SGLang default for Qwen4 on Blackwell), FP8 ~9.8 KB
  (~12.7 KB with the DFlash draft KV), BF16 ~19 KB.
- Recurrent (GDN) state: ~32 MB per slot. With the radix cache a running request holds **5 slots**
  (`extra_buffer`, default) or **4** (`--mamba-radix-cache-strategy extra_buffer_lazy`), plus speculative
  intermediates: MTP ~0.8 GB for 6 running, **DFlash2 ~0.3 GB per running request**. If the boot log says
  `max_running_requests is capped to N by the mamba state cache`, pin `--max-mamba-cache-size` (running x 4 + spare).
  See SGLang `docs/docs/advanced_features/hybrid_model_memory.mdx`.
- Non-static headroom: keep `available_gpu_mem` after graph capture at **>= ~1.9 GB**. SGLang under-reports
  (Triton kernels load after "fired up"; 0.78 GB reported was 0.20 GiB real), and prefill scratch grows ~2 MB per 2K
  chunk with prompt length (OOM at ~135K tokens with 1.36 GB reported). `--context-length 262144` bounds it.

## Measured configs (2026-12-04)
| run | drafter | KV | mem-frac | pool / running | 1-stream code/think/prose | notes |
|---|---|---|---|---|---|---|
| 1 | MTP 3/1/4 | FP4 | 0.93 | 16,384 / 4 | 305 / 261 / 233 | cookbook cell verbatim, radix off |
| 3 | MTP | FP4 | 0.95 | 46,400 / 6 | 308 / 263 / 227 | C6 616 tok/s agg |
| 4 | DFlash2 | BF16 | 0.90 | 32,768 / 2 | 476 / 376 / 213 | cookbook cell verbatim |
| 5d | DFlash2 | FP8 | 0.90 | 99,648 / 3 | 435 / 371 / 214 | 69K prompt decode 367 tok/s |
| 6b | none | FP4 | 0.90 | **504,064 / 8** | 179 / 179 / 181 | C8 830 tok/s agg, 15/15 incl 135K needles (SGLang rollback) |

### LIVE since 2026-12-06: vLLM nightly, Triton NVFP4 KV (run G)
`vllm/vllm-openai:nightly@sha256:4b408d61...` (vllm 0.35.0rc1.dev342+gc0e35334, CUDA 13.0, flashinfer 0.7.6.post1) is the
first image with PR 72087 (Triton NVFP4 QSA decode for SM12x) and PR 71869 (SM120 GEMM plans). The startup log shows
`QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4]`: no CAKE kernels needed. Same flags as D3, 6 seqs, 524288 max-model-len.

| run | mem-util | pool (6 seqs) | C1 | C4 | C6 | 6 x 32K cold |
|---|---|---|---|---|---|---|
| Day0 D (old live) | 0.92 | 787,472 | 155 | 446 | n/a | (C8 239) |
| F nightly | 0.92 | 717,775 | 168 | 493 | 631 | n/a |
| F2 nightly | 0.94 | 823,881 | 167 | 478 | 627 | 221 |
| F3 nightly | 0.95 | 863,410 | 154 | n/a | 600 | 211 |
| G = F3 + PR 72130 overlay (live 12-06..12-10) | 0.95 | 870,484 | 160 | n/a | 636 | 219 |
| G re-baseline 12-10 (860K ctx) | 0.95 | 882,513 | 158 | 485 | 638 | 220 |
| **I = nightly a7969e711 + overlay re-merged (live)** | **0.95** | **895,458** | 158 | 486 | 652 | 222 |

Needles 5/5 at 520,055 tokens (26 s), math/code 12/12, no OOM. 2026-12-07: max-model-len and the Collective context raised to 860,000 (pool then reads 882,513);
needles 5/5 at 848,597 prompt tokens (118 s, filler text + 5 keys), no OOM. One such request holds ~all of the shared pool. The nightly reserves more at the same mem-util
(Triton warmup + cudagraphs); 0.94 gets the pool past Day0 and 0.95 still passes the 520K needle and 6 x 32K cold
prefill with no OOM. Not pushed past 0.95, to keep margin.

**Run G, overlaying an open PR without a rebuild:** PR 72130 (packed QSA+GDN block sizing) is pure Python, so
`apps/qwen4-35b-vllm-pr72130.yaml` holds its two NVIDIA files (common/qsa.py, nvidia/model.py at the PR head) and the
Deployment mounts them by `subPath` over site-packages. First check that the live blobs equal the PR base (`gh api
.../contents/<file>?ref=<live sha>` vs the PR base) and that every new import exists at the live commit. Result: the
block shrank to 576 tokens (log: `Setting attention block size to 576`), the pool grew only 0.8% (the PR's +13.5% was
B200 with f32 Mamba), and prefix-cache granularity is ~3.7x finer. Drop the overlay when an image ships the merged PR.

Prefix reuse on run G (`scripts/prefix_reuse.py`, port-forward on 18466, reads `vllm:prefix_cache_*` from /metrics): an
80,603-token agent context, then a follow-up with a new question: 80,064 tokens hit, TTFT 3.49 s cold vs 0.12 s warm. The
unreused tail (539) is under one 576-token block; with ~2,112-token blocks up to ~2.1K tokens were recomputed every turn. Rollback: the Day0 digest comment in the manifest.
Find the next candidate the same way: a read-only inspect Job on the new digest (CUDA version, `qsa.py` capability gate).

**Run H (2026-12-08) lost, so run G stays.** Run H was nightly f07ca0633 (PR 72560: SM120 split-K plans for the fused HC down+SiLU
kernel) with the same overlay. It had the same pool and passed the same checks, but it was slower on an idle engine: C4 479 vs 501,
C6 ~618 vs 654, and 6 x 32K 200 vs 217. PR 72560 only changes M = 5..48 tokens per step. Without MTP, our decode step is M <= 6,
so it barely applies.
**Run I (2026-12-10) won, now live.** Nightly a7969e711 (`nightly@sha256:a1773c22…`, CUDA 13.2.1, torch cu132) is the first
image with PR 72950 (FlashInfer GDN prefill reads/writes the recurrent state in place, so KV sizing no longer reserves a
per-seq prefill copy; log `Using FlashInfer GDN prefill kernel (requested=auto ...)`). Pool +1.5%, C6 +2%, rest level;
quality 12/12, needles 5/5 at 521,504 tokens (29 s), 0 preemptions. First boot JIT-compiles the SM120 CuTe-DSL GDN kernels
(~90 s, persisted under /vllm-cache), boot ~5 min.
**Re-merging the overlay when upstream moved a file:** upstream `nvidia/model.py` had changed (#71846 dropped the pre-5.18
layer-type alias, #72846 added an MTP embed import), so instead of mounting the old PR-head file we 3-way merged the PR onto
the new image's file: fetch the file at the PR base, PR head and image commit (`gh api repos/vllm-project/vllm/contents/<f>?ref=<sha>
-H "Accept: application/vnd.github.raw"`), `git merge-file -p new base pr > merged`, check it parses, then add it as a NEW
ConfigMap key (`nvidia_model_a7969e7.py`) so the rollback's key stays. Also confirm the hook's caller still exists
(`grep get_packed_hybrid_block_size vllm/platforms/interface.py` in the inspect Job).
**Run J (2026-12-12) lost, run I stays.** Nightly b94097132 (`nightly@sha256:53f87ce7…`, run I + #73348 SM120 Triton HC
up+gate-mix above 32 tokens, #69899) with the unchanged overlay (blobs identical). Pool 906,151 (+1.2%), 12/12, needles 5/5 at
521,504, 6 x 32K +7% (prefill), but slower at C4 (437 vs 464-485) and C6 (~570 vs 617) on an idle engine, confirmed by
re-measuring run I on a fresh pod after the rollback. #73348 helps prefill only;
our decode steps are M <= 6. Re-test when a nightly also changes decode. The laptop's absolute numbers drift day to day
(run I measured C6 448-605 on 12-12 vs 652 on 12-10): only compare same-day runs.
Rollback from I to G: image digest `4b408d61…` and subPath `nvidia_model.py` (both noted in the manifest).
A/B method that works: re-baseline the live engine first (conc_sweep `--levels 1,4,6 --repeats 3`, then 6 x 32K `--repeats 2`).
Check `vllm:request_success_total` afterwards: it should equal your own request count, which proves no Collective traffic
leaked in. Before keeping the overlay on a new image, check the overlaid files' git blob SHAs, and whether upstream changed them.

## Previous live: vLLM Day0 image with NVFP4 KV (run D3, 2026-12-05)
`apps/qwen4-35b-vllm.yaml`, image `vllm/vllm-openai:qwen4@sha256:63a160da…` (vllm f247de72, flashinfer 0.7.6 with the
experimental CAKE kernels incl. `flashinfer/experimental/cake_qsa_nvfp4/aot/*_sm_120a.so`). vLLM main / nightly refuse
NVFP4 KV on SM120 ("QSA NVFP4 is not supported on DeviceCapability(12,0)") because released FlashInfer lacks CAKE
(vLLM PR 71659 note, flashinfer PR 10402); the Day0 image has it. Flags: `--kv-cache-dtype nvfp4` (CAKE is picked
automatically; this image's AttentionConfig has NO `flashinfer_paged_backend` field - passing it fails arg parsing),
indexer KV fp8, `--engram-config {"disk_offload": true}` (PLE read from the safetensors: pod host RAM **3.7 GiB**
vs ~25.5 GiB for SGLang), `--language-model-only`, mem-util 0.92, 256K context, no drafter, `NVIDIA_DISABLE_REQUIRE=1`
(CUDA 13.2.1 image on driver 580 works). Boot ~2.5 min once the 9.7 GB image is cached.
| max-num-seqs | pool | C1 | C8 | C16 | C24 | C32 agg (per stream) |
|---|---|---|---|---|---|---|
| 8 (D) | 754,536 | 155 | 734 | - | - | - |
| 16 (D2) | 749,552 | 156 | 720 | 1,109 | - | - |
| 32 (D3, live) | 660,842 | 156 | - | 1,100 | 1,398 | 1,615 (64) |
Quality 15/15 at 8 seqs incl. needles at 20K/60K/100K words; 13/13 at 32 seqs. 2K-token prompts, 512 out.
Cold 32K-token prompts (agent-sized, no prefix reuse), D3: C1 156 / C4 199 agg (87 per stream) / C8 239 (53) /
C16 267 (31) / C20 242 (24, 2 preemptions: 20 x 32K = 640K is at the 661K pool). SGLang 6b on the same test: C4 113 (63),
C8 112 (27). Real agents re-send their prefix, so prefix caching makes later turns far cheaper than this cold test.
Rule of thumb: concurrent sessions x average context should stay under ~600K tokens.
Watch (2026-12-05 late): vLLM PR 72130 (packed QSA+GDN block sizing, 2,112 to 1,088-token blocks, +13.5% KV and much
better prefix hits, tested inside the Day0 image); PR 72087 (Triton NVFP4 QSA decode for SM12x, frees main from the
CAKE dependency); PR 71869 (merged, SM120 GEMM plans, ships in no image yet); a rebuilt `qwen4` / nightly image.
MTP-3 on top of NVFP4 KV (run E, 16 seqs) does not fit: weights + MTP 24.09 GiB leave 1.75 GiB KV (~238K tokens) and
vLLM refuses a 256K max-model-len. On this card the drafter is not worth the pool.

### Other engines and checkpoints tried (2026-12-05)
- **vLLM nightly** (`apps/qwen4-35b-vllm.yaml`, parked): `vllm/vllm-openai` nightly f8d3513 (CUDA 13.2.1) runs on driver
  580 (its own NVIDIA_REQUIRE_CUDA accepts 580; set `NVIDIA_DISABLE_REQUIRE=1`). `--language-model-only` works there,
  and `--engram-config {"disk_offload": true}` reads the PLE with CPU preadv (no pinned host RAM). Results:
  fp8 KV pool 409,729, C1 159 / C8 738 agg; `--kv-cache-dtype nvfp4` is refused ("QSA NVFP4 is not supported on
  DeviceCapability(12,0)"); fp8 + MTP-3 leaves a 2.26 GiB pool (171,619 tokens, max-model-len 131072) at
  287/230/247 tok/s code/prose/think, C8 663. Boots in ~3 min, but the image is ~20 GB: a 4 h pull at home.
- **kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn** (wider FP8 quant, staged at `/models/qwen4-35b-a3b-kenway-fp8attn`):
  the SGLang qwen4 image refuses it at load (`qwen3_5.py:588 _get_split_sizes_for_param`: cannot split a
  compressed-tensors FP8 GDN in_proj). So on this card run 6b (504K, 8 running) is the ceiling until a new qwen4 image.
  Deleted from the PVC 2026-12-12 to clear laptop DiskPressure (re-download from HF if ever needed).
- **BF16 PLE n-gram table (vLLM RUN K, 2026-12-12) LOST.** Built at `/models/qwen4-35b-a3b-nvfp4-bf16ple`: the RadixArk
  checkpoint with the 128 `ngram_embedding.shard_<i>` tensors range-fetched as BF16 from `Qwen/Qwen4-35B-A3B` @ c93e56b8
  (40.96 GB), the rest hard-linked, the ngram module moved to the quant config's ignore list so vLLM picks
  `Qwen4ExpPLEUnquantizedEmbeddingMethod` (disk offload needs shard dtype == `--dtype bfloat16`). Build Job in git history
  (`apps/qwen4-35b-ple-bf16-job.yaml`). Quality tie with FP8 (12/12, needles 5/5 at 522K), C4/32K even, but C6 ~460 vs
  ~600: the 41 GB table no longer fits the laptop page cache. Only worth retrying on a node with more than ~48 GB RAM.
  Watch disk: the extra 46 GB pushed /var to 85.6% and the kubelet DiskPressure-evicted pods (cleanup pod needs
  `priorityClassName: system-node-critical` to be admitted).
- **Dodogabrie/Qwen4-35B-A3B-NVFP4-FP8-dense** @ `39139615` (ModelOpt MIXED_PRECISION: attention, GDN projections,
  shared experts and lm_head FP8 block; staged at `/models/qwen4-35b-a3b-dodo-fp8dense`): loads in the qwen4 image only
  with SGLang PR 55612 (FP8 lm_head block-scale copy at tp=1). We applied it without a custom image: an init container
  from the same image asserts a one-time anchor in `srt/layers/vocab_parallel_embedding.py`, writes a patched copy to an
  emptyDir, and the main container mounts that single file over the original with `subPath` (see git history of the
  manifest, run 9). Result: GPU weights 21.54 GB, pool **827,264** FP4 tokens (+64%). But it needs ~2+ GiB MORE host
  RAM than 6b during weight load and FlashInfer autotune, and the laptop has no spare: run 9 (27Gi limit) took the NODE
  down (host OOM, NotReady, needed a reboot); run 9b (cap 640K, 26Gi limit) was cgroup-OOMKilled in autotune. The PLE is
  identical in both checkpoints (138 FP8 tensors, 19.07 GiB), so the extra is not the PLE; 6b also loads as `quant=modelopt_mixed`, so suspect the FP8 dense-layer handling.
  Lesson: on talos-8me-tcy, set the pod memory limit a few GiB below node RAM so a bad config kills the pod, not the node;
  watch `talosctl memory` (MemAvailable) through warmup. Revisit on a bigger-RAM host or a leaner loader.
- **SGLang v1.0.0 / main `dev-cu13`** (run 10, 2026-12-05): not usable for Qwen4 yet. Main's own RadixArk preset names
  `--reasoning-parser qwen4` / `--tool-call-parser qwen4`, but main refuses both (they live on the unpublished `qwen4`
  branch), and even without them the load dies in AutoConfig: `model type qwen4_moe ... Transformers does not recognize`.
  v1.0.0 is older still. Only `lmsysorg/sglang:qwen4` bundles Qwen4. Before trying a newer SGLang image, check for
  those three things (`parser_names.py`, `transformers` qwen4_moe) with a cheap pre-pull Job instead of a full boot.

Failures worth not repeating: FP4 target KV with DFlash2 is refused (`needs the same
--speculative-draft-kv-cache-dtype`), and FP4 draft KV fails CUDA-graph capture (draft README). DFlash2 at mem 0.95
or 0.93 OOMs in warmup; no-spec at 0.93 OOMs on a ~135K prefill. The cookbook note that DFlash2 is "not yet in the
published qwen4 image" is stale: it works in the digest above.


**Collective setup (2026-12-05, user):** max-num-seqs 6, Collective concurrency 6, levels none/low/high/xhigh (the
vLLM literal; `off` 400s, `none` turns thinking off). Engine `--max-model-len 524288` (pool 787,472 tokens at 6 seqs =
1.5 full-length requests); the Collective advertises 262144 to match the other qwen4-35b-a3b contributor. Needles 5/5
at 217,937 prompt tokens in 9.6 s.

## Prefix cache
`extra_buffer_lazy` checkpoints lazily: an identical resend misses once, but appended turns (what agents send) hit.
Measured: a 69K-token repo context, follow-up turns reused 69,120+ tokens and took 0.37-0.96 s vs 5.0 s cold.
GPU radix only (no HiCache / disk) - ZDR.

## Boot and operate
- Boot ~10-12 min: weights ~2.5 min, MTP 0.5 min, then ~8 min FlashInfer/TileLang autotune. First request after boot
  pays another 15-30 s of JIT (ignore that C1 TTFT).
- Every flag change is a GitOps commit to `apps/qwen4-35b-sglang.yaml` (Recreate rollout). Watch the boot with
  `kubectl --context admin@home -n default logs -f deploy/qwen4-35b-sglang -c main | grep -E "max_total_num_tokens|KV Cache is allocated|Mamba Cache|capped|fired up|out of memory"`.
- Tool calls: `--tool-call-parser qwen4` (parallel calls OK). Reasoning: `--reasoning-parser qwen4`;
  `chat_template_kwargs.enable_thinking:false` turns thinking off.

## Benchmark
Port-forward `svc/qwen4-35b-sglang` and reuse the MiniCPM5 scripts with the model name swapped (realgen / longreal /
quality / smoke, see the minicpm5-serving skill) plus
`.agents/skills/pennyroyal-flashnext/scripts/conc_sweep.py --model qwen4-35b-a3b`. Speculative acceptance on SGLang =
`sglang:generation_tokens_total / sglang:spec_verify_calls_total` deltas from `/metrics`. Judge drafters on real
prompts; random-word sweep prompts make every drafter look bad.

## Rollback
Set `apps/qwen4-35b-sglang.yaml` replicas 0, set `apps/minicpm5-15b-nvfp4-vllm.yaml` replicas 1, uncomment the
`minicpm5-15b-nvfp4` blocks in both contributor files. Keep both PVCs.

## Gizlang trial (2026-12-09) — deleted, closed source

Giz Inc.'s `gizlang` runtime serving `gizai/Qwen4-35B-A3B-Gizlang-NV4` on the 5090 was trialled for a
run-G A/B (apps/qwen4-gizlang.yaml, now deleted). Measured, same harnesses as run G:

- realsweep real prompts (tok/s): C1 **378 vs 164** (2.3x), C4 **510 vs 508**, C6 **676 vs 664**.
- conc_sweep random words: C1 308 vs 160, C4 581 vs 501, C6 827 vs 654.
- 6 × 32K cold: 238 vs 219. Quality 12/12; needles 5/5 at 327K tokens.
- Context **453,824 tokens per slot × 8** (run G: ~860K for a single request).
- **0 outbound attempts** from the binary in a sealed jail (pod-egress-jail skill).

Deleted because the engine is closed source: gizstack.com/license (12-09) says "GizInfer … under their
own terms", `gizai/gizlang` 404s, the vendor deleted the reviewed build within a day, releases are
hourly. Nothing here depends on their goodwill — pinned tar + sha256, weights from HF without a token,
the cluster never talks to gizstack. Reusable outcome: the **pod-egress-jail** skill. If single-stream
speed is what mattered, test **Basalt** (MIT) instead (done 2026-12-11, see below).

## Basalt trial (2026-12-11) - parked, vLLM run I stays
`apps/qwen4-35b-basalt.yaml` (replicas 0) + `apps/qwen4-35b-basalt-pack.yaml` (PVC + pinned, sha-checked download of
`jesdga/Qwen4-35B-A3B-Basalt` `Qwen4-35B-A3B-NVFP4.basalt`, 34.4 GB). Image `ghcr.io/dbirks/basalt:v0.7.2` from the release
archive (`gh workflow run build-basalt.yaml -f version=v0.7.2 -f sha256=<archive sha256>`; built with CUDA 13.0.2, fine on R580).
Flags: `--max-running 6 --kv nvfp4 --max-context 1048576 --ple-io direct`, DFlash 2 drafting by default. Boot: ~30 min image
pull the first time, then ~1 min load (19.1 GiB on the card). `chat_template_kwargs.enable_thinking:false` and
`reasoning_effort:"none"` both turn thinking off, so the same harnesses work. Swap = replicas in both files, one commit.

Measured against run I (port-forward to svc/qwen4-35b-basalt, idle engine):
- conc_sweep random words: C1 decode 319-408 per request (vLLM 166), C4 ~538 agg (486), C6 ~653 (652).
- realsweep real prompts: C1 ~337, C4 ~669, C6 ~780 tok/s (run G on 12-09: 164 / 508 / 664).
- 6 x 32K cold: **96-118** agg, TTFT 14 s (vLLM 222, 6 s). Quality 12/12. Needles 5/5 at 521,504 tokens in 22 s.
- Prefix reuse: follow-up turns on a 138K context start in 0.07-0.09 s.
Why it lost: prompt reads are fast only while VRAM is free (`a read keeps its buffers ... and lends no cache slot`, 25K
tok/s). Once the KV holds other conversations, a read **lends expert-cache slots** and the experts come back over the
Thunderbolt link (PCIe probe 2.6 GB/s, `pcie_frac 0.07`): a 138K real-code prompt read at 5.7-6.1K tok/s. Six agents with
long contexts would live in that regime. It also pins a 16 GiB RAM copy of the experts (`FileExpertSource ... page-locked`),
leaving ~6 GiB free on the 31 GiB laptop, so `--ple-io ram` (+10.7 GiB) does not fit. Revisit for a single-user fast-chat
role, on a card with a real PCIe slot, or if Basalt adds a no-lend prompt mode.

### Basalt: the "everything stays in VRAM" flag set (from the v0.7.2 docs + source, NOT yet run)
`--max-running 6 --max-context 131072 --kv nvfp4 --vram-elastic --expert-cache 10240 --prefill 8192 --ple-io direct`
(optional `--resident-budget-gib 1` to shrink the 16 GiB pinned RAM copy; 0 is rejected).
- `--vram-elastic` turns elastic KV off: each slot holds its whole context up front, so the KV never borrows expert slots.
  Docs table says Flash-Next only, but the code applies it to Qwen4 too; untested here.
- Elastic KV kicks in above 4,096 tokens per slot once there is more than one slot (not 32,768); the "idle KV to RAM after 15 s"
  is 15 busy-seconds and only fires under VRAM pressure, so with no pressure nothing leaves the card.
- Prompt reads get their own buffers only if free VRAM covers reserve + 1 GiB + the chunk; else they lend expert slots
  (no switch to forbid it). `--prefill 8192` roughly halves the chunk buffers (~3.5 GiB at 16K).
- Budget: ~31.3 usable - 19.1 weights - 1.5 drafter/graphs - 0.7 reserve - 1.0 read headroom - ~2 chunk = ~7 GiB KV;
  ~8.5 KB/token incl. the drafter -> ~820-950K tokens. 6 x 131,072 is tight; fall back to 6 x 98,304.
- Proof in logs: experts `100%`, `kv` line not `elastic`, every read says `lends no cache slot`, `done` lines `hit=100%`
  with no pcie share, `/metrics` pcie_rx_mb flat. Never: `a read lends cache slots`, `idle conversation ... to RAM`.
- Always over the link regardless: PLE n-gram rows (`--ple-io direct`), DFlash2 rows outside its vocab list, small state checkpoints.

## Radiance on a bigly R9700 (2026-12-15, live while the laptop is down)

- `apps/qwen4-35b-radiance.yaml` (Radiance 2.10.0 since 2026-12-16, about even with 2.9.0; IQ4R-S, i8 KV, DFlash2 with 3 drafts), weights in
  `apps/qwen4-35b-radiance-models.yaml`. Never rename the models file to `.hold`: Flux would prune the PVC and the weights.
- "startup stopped: out of memory" with a healthy-looking VRAM table means the weights did not fit after KV took one
  full-length sequence. Look for `DID NOT FIT` ABOVE the startup report. `max-model-len: 1048576` fails by 2.11 GiB;
  786432 works and gives an 897K-token pool.
- Keep `ngram-placement: disk` (16 GB host), no `draft-window: adaptive`, no `prefill-span`, drafts below 16.
- About 40% of the 5090's total speed at 6 users; quality, tools, vision and needles to 584K all pass. Numbers are in the manifest.
- Only one `qwen4-35b-a3b` backend may be on the Collective. If the laptop returns, choose one and comment out the other.
- bigly: keep at least 85 GB free on /var. The kubelet evicts every pod below 15% free (74.6 GB).
