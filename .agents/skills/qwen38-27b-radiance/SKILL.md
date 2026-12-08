---
name: qwen38-27b-radiance
description: Run StillDeadcode Radiance 2.5.0 on the bigly AMD worker's two Radeon AI PRO R9700s, one model per card - Qwen3.8-27B IQ6R-V4 (apps/qwen38-27b-radiance.yaml, Collective qwen3-8-27b) and Inkling 2 Mini IQ4R-V4 (apps/inkling2-mini-radiance.yaml, Collective inkling-2-mini), issue 175 - weight staging, config keys the pinned image actually accepts, pod security on Talos, P2P and PCIe facts, how to benchmark TP2 against one card, and host-RAM limits. Use when operating, tuning, benchmarking, upgrading or rolling back the AMD Radiance engine, or adding it to the LLM Collective.
---

# Radiance on bigly (2x R9700): Qwen3.8-27B on one card, Inkling 2 Mini on the other

**Where (one model per card, since 2026-12-01):**
- Qwen: `apps/qwen38-27b-radiance.yaml` (ConfigMap, Deployment and Service `qwen38-27b-radiance`), weights
  `apps/qwen38-27b-radiance-models.yaml` (PVC, download Job, image prepull Job). Model id `qwen3.8-27b-iq6r`.
- Inkling: `apps/inkling2-mini-radiance.yaml` (ConfigMap, Deployment and Service `inkling2-mini-radiance`), weights
  `apps/inkling2-mini-radiance-models.yaml`. Model id `inkling-2-mini`. Its labels are NOT
  `app.kubernetes.io/name: inkling-2-mini`, because that selector belongs to the parked laptop engines' Service.
- Both use local-path on bigly's NVMe. Inkling's init container waits for its weights marker, then for Qwen's /health,
  so the two loads never overlap.
- No API key (cluster-internal; admin routes stay loopback-only without one).

## Pins
- **Qwen runs `docker.io/stilldeadcode/radiance:2.5.0@sha256:8d34f9ae...` since 2026-12-08** (same pin as MedGemma on
  the other card; 2.4.1 was amd64 `sha256:31011253...`). Skip 2.6.0 for now: no changelog, open R9700 regressions #900/#964.
  2.4.1 -> 2.5.0 measured on the same card, same config (cold, 400 output tokens, reasoning none):
  1 request 51-60 -> **63-65 tok/s**; 4 requests ~122 -> **211-215 tok/s aggregate**; load 16.9 s; needles 5/5 at
  233,495 tokens; tool calls OK. Rollback = the 2.4.1 digest (and `kv-cache-dtype: i8`, see KV below).
- (verified 2026-12-01, 2.4.1 era:)
- Image `docker.io/stilldeadcode/radiance:2.4.1`: index `sha256:35eeee19...`, amd64 manifest `sha256:31011253...`.
  Check with the registry API (no skopeo here):
  ```bash
  TOK=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:stilldeadcode/radiance:pull" | jq -r .token)
  curl -sI -H "Authorization: Bearer $TOK" -H "Accept: application/vnd.oci.image.index.v1+json" \
    https://registry-1.docker.io/v2/stilldeadcode/radiance/manifests/2.4.1 | grep -i docker-content-digest
  ```
- Model `StillDeadcode/qwen3.8-27b-iqr-v4@e5f1b3ef70741d705a64a28b852acf3fcefcead7`, ONE file
  `qwen3.8-27b-iq6r-v4.rad`: 24,234,201,088 bytes (22.6 GiB), sha256 `35f022d7...` (= HF `x-linked-etag`).
  Self-contained: tokenizer, chat template, bf16 vision tower and DFlash2 drafter are inside.
  Size and sha for any file: `curl -s https://huggingface.co/api/models/<repo>/tree/<rev>` (`lfs.oid`).
- HF serves bigly at ~8 MB/s (NIC is 1 GbE; the limit is upstream), so a 24 GB download takes ~50 min.

## Config facts (from the image's own `radiance --help`, not the docs or the issue draft)
- Validate: `radiance --config FILE --check` (syntax/schema only; it does not open the model or the cards).
  Upstream docs say it needs `RADIANCE_API_KEY` set when the file names `api-key-env`.
- `placement` takes `all_vram | layer_offload | expert_tiered | auto`. **`vram` is refused.**
- Multi-card is **tensor parallel only** (`tp`); there is no pipeline/layer split across cards. The
  comparison to TP2 is one card (`tp: 1`, `cards: [0]`).
- `p2p: auto | on | off` - `on` stops at startup without peer access; `off` exchanges through pinned host memory.
- `tp-wire: exact | wht6` (wht6 = lossy rotated 6-bit all-reduce at 2 ranks).
- `prefix-cache-mib: 0` turns OFF the host tier for evicted prefixes only; GPU prefix reuse is
  `no-prefix-cache` (default false = on).
- `cards:` is top level (or per model), not under `memory:`.
- `--help` marks `i6r`/`i4r` KV as "Qwen3.8-Flash-Next only" but `--check` accepts them for this model;
  only a real load tells.

## Pod on Talos
- `amd.com/gpu: "2"` = both physical cards (HAMi AMD plugin `splitCount: 1`, see amd-gpu/hami-amd.yaml).
  The pod sees `ROCR_VISIBLE_DEVICES=<both UUIDs>`, `HIP_VISIBLE_DEVICES=0,1`, renderD128/129 and /dev/kfd,
  all mode 0666, so a non-root UID needs no render/video group.
- Needs `nodeSelector home-k8s/vendor: amd` + toleration `dedicated=amd:NoSchedule`, `schedulerName: hami-scheduler`.
- The image is `FROM scratch` + static busybox: debug with `kubectl exec ... -- busybox sh`. Tools on PATH:
  `rad-info`, `rad-kbench`, `r4d_selftest`, `rad-yaml`, ...
- Talos kubelet already applies RuntimeDefault seccomp to every pod. Upstream compose runs unconfined
  because Docker's default refuses io_uring and mbind/set_mempolicy (io_uring only matters for
  Flash-Next's n-gram table).
- Pod memlock is 8 MiB. That only matters for `ngram-placement: ram`.

## Hardware facts that shape tuning
- **No P2P between the cards.** Prove it with Radiance's startup line "no peer-to-peer access between cards" or with
  `p2p: on` refusing to start. KFD `p2p_links` only lists xGMI links, so an empty list there proves nothing.
- Why: no ReBAR (256 MB BAR0, and the official MSI BIOS up to A.G0 has no option for it), and the Z170 host bridge
  `8086:191f` is not on the kernel's p2pdma whitelist. Real P2P needs a different board: an AMD Zen board with x8/x8
  CPU slots, Above-4G and ReBAR. The R9700 has no bridge connector.
- GPU1 `03:00.0`: CPU gen3 x16. GPU2 `08:00.0`: chipset gen3 x4, sharing the DMI with the boot NVMe.
- Host: 4 cores, 16 GB RAM (15.1 GiB allocatable). Never run the download Job and a model load together.

## Why one engine per card, not TP2
Measured on bigly; cold prompts, 256 output tokens.

| placement | prefill | TTFT @24.6K | decode, 1 request | aggregate, 4 requests |
|---|---|---|---|---|
| TP2 exact | ~1,070 | 23.3 s | 81-87 | 85 |
| TP2 wht6 | ~1,800 | 13.1 s | ~80 | 116 |
| TP1 (either card) | ~2,900 | ~9 s | 51-60 | ~122 |

A lone card does not care about the x4 slot. `tp-attn-split: rows` is refused for this model.

### KV per card
**Live: `kv-cache-dtype: i6r` (2026-12-08, needs Radiance >= 2.5.0, #771).** Same 9.37 GiB KV budget now backs 34% of
the 4 x 262,144 worst case (1.3 full sessions, ~356K tokens) instead of 25% (1.0 session, ~262K) at i8: +35%.
Checked: 12/12 short math/fact/code set (reasoning low), needles 5/5 at 233,495 tokens (cold 180 s), decode
unchanged (1 request 65 tok/s, 4 requests 211 aggregate). i4r was not tried (would grow the pool more; needs its own
quality check). Under 2.4.1, i8 was the only KV dtype: i6r, i4r and fp8 were refused at load even though `--check` passed them.
Numbers below are the 2.4.1 / i8 measurements.
Measured tokens per card:
- base: 223K
- vision tower in RAM: +36K
- `max-num-seqs` 2: +20K (live is 4 for concurrency: 263,488 tokens)
- headroom 96-128 and `queue-reserve` 2: **~284K** (card settles ~400 MiB free)

### Host RAM (bigly has 16 GB)
Qwen: load peak ~7.5-8.6 GB (~4 GiB of it loader buffers), then ~4.3 GB anon steady. Inkling: ~3.4 GB peak, ~3.0 GB steady.
- Qwen `memory: 9Gi` (7Gi was OOMKilled during load); Inkling 8Gi.
- Inkling's init container waits up to 5 min for Qwen's /health, so the load peaks never overlap.
- Set `host-headroom-mib: 512`. Radiance budgets host pins against the pod cgroup minus this reserve, and the default
  4096 inside the limit refused the vision tower ("cannot be held in host memory", startup OOM).
- Node-wide pinned cap: amdgpu `ttm.pages_limit` = 7.77 GiB across BOTH engines. Qwen pins ~3.2 GiB, Inkling ~2.4 GiB.

## Inkling 2 Mini (card two)
- Container `StillDeadcode/inkling-2-mini-iq4r-v4@e1eca628`, ONE file `inkling-2-mini-iq4r-v4.rad`, 15,496,360,448 bytes,
  sha256 `1522e6d7...`. Contents: 4-bit IQR-V4 experts, int8 attention, the bf16 vision tower and incoai's DFlash2
  drafter. Model card: KL 0.0066, top-1 agreement 97.6%. It is StillDeadcode's only Inkling container.
- Config follows the card's serve block: `tp: 1`, i8 KV, `num-speculative-tokens: 7`, `draft-window: adaptive`, and
  `max-model-len: 200000` (the converted --max-ctx).
- KV is cheap: only 8 of 48 layer visits are full attention, 16.25 KiB a token at i8.
  - `max-num-seqs 4`: 800K tokens, with 3.65 GiB unusable.
  - `max-num-seqs 5`: 1.0M tokens = 5 full 200K sessions, 441 MiB unusable.
  - **`max-num-seqs 6` (live): 1.02M tokens, 86% of the 6 x 200K worst case.**
- The vision tower stays in VRAM; there is VRAM to spare and no host RAM to spare.
- Loads in ~9 s (14.4 GiB at ~2.6 GB/s). Host RAM ~3.0 GB steady, 3.4 GB peak; the limit is 8Gi.
  Checkpoint slots pin 1.9 GiB (Radiance caps them at an eighth of host RAM).
- Measured (reasoning none, 400 tokens): 1 stream 120-200 tok/s; 5 streams ~350 tok/s aggregate.
- Template reasoning levels are low/medium/high/xhigh/max; `none` is passed through as a level of its own.
- Verified: tool calls, vision, and Anthropic /v1/messages through the gateway.

## Collective (unique aliases per machine; one url per backend)
| backend | alias | context | prod / dev concurrency | why |
|---|---|---|---|---|
| `qwen38-27b-radiance` | `qwen3-8-27b` | 262,144 | 4 / 1 | max-num-seqs 4; 263K KV shared |
| `inkling2-mini-radiance` | `inkling-2-mini` | 200,000 | 6 / 1 | max-num-seqs 6; 1.02M KV = 5.1 full sessions |

These aliases belong to the parked RTX PRO 6000 vLLM engine and the parked laptop Basalt engine; their blocks are
commented out. To revive one of those, take its alias back from Radiance first, or the contributor keeps its old
config and logs "duplicate model alias". Prod concurrency = max-num-seqs; dev is unused, so it is not counted. Past prod concurrency the gateway returns 429.

KV oversubscription is safe: Radiance admits a request only when its KV fits and holds the rest back. Measured
2026-12-01, Qwen with 4 slots and 263K KV, 4 parallel 105K-token prompts (420K): all 200 OK, finishing at
93 / 152 / 216 / 217 s. Nothing errors; it just waits.

### Debug
The pod has no shell; use `kubectl exec <pod> -c radiance -- busybox sh`. Useful files:
`/sys/fs/cgroup/memory.{current,peak,stat}`. To try configs without commits, run a bench pod that loops
`radiance --config /work/cur.yaml` and `killall radiance` after swapping the file.
- A ConfigMap change does not restart the engine: after Flux applies it, delete the pod. If `apps` says
  "dependency infra not ready", annotate infra, amd-gpu and apps to reconcile.
