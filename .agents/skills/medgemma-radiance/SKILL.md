---
name: medgemma-radiance
description: Convert, calibrate, serve and evaluate MedGemma 2 26B-A4B as native StillDeadcode Radiance 2.5.0 Q4/Q5/Q6 containers on one bigly R9700 (issue 184), against the llama.cpp GGUF baselines - the pad/plan/calib/convert Job chain, the Flux Job re-run race, config-only engine flags, vision tower placement, KV dtype, the eval kit and the measured results. Use when re-running any medgemma2-* Job, serving a MedGemma .rad, comparing quants, or converting another Gemma 4 MoE to Radiance.
---

# MedGemma 2 on Radiance (bigly R9700)

Files (all `apps/`): `medgemma2-models.yaml` (workspace PVC on bigly + BF16/GGUF downloads), `medgemma2-quant.yaml`
(tools ConfigMap, pad + plan Jobs), `medgemma2-calib.yaml` (TP2 Gram capture), `medgemma2-convert.yaml.hold` (held 2026-12-07 so Flux stops re-creating the Jobs; rename back to re-run; RTN bootstrap and
calibrated GPTQ converts), `medgemma2-radiance.yaml` (TP1 servers), `medgemma2-llamacpp.yaml` (GGUF baseline server).
Every manifest header carries the details and numbers. Weights only: no prompt or patient data is written to `/work`.

## The cards
bigly has 2x R9700 (32 GB) normally running `qwen38-27b-radiance` and `qwen-image-radiance` (both on the Collective).
The eval parks both (comment out their Collective blocks too) and **restores them afterwards**. No P2P on this board,
so serving is TP1 per card; TP2 is only used for calibration (bf16 container is ~52 GiB).

## Pipeline (each step a Job, each guarded by a `.done` marker so restarts resume)
1. **pad** (CPU): experts 704 -> 768, dense FF 2112 -> 2176 with zeros (radiance `tools/pad_tp.py`), element-exact verify.
2. **plan** (`rad-convert --plan-only`, CPU, needs `-o`): checks every recipe declares. Q4/Q5/Q6-i8t = 16.2/19.1/22.0 GiB.
3. **bf16 container + RTN Q4** bootstrap (gptq with no calib dir = round-to-nearest; stderr says RTN per weight).
4. **calib** (TP2 on both cards, bf16 container): gemma4 only taps routed gate/up Grams on layers where gate/up is NOT
   quantised, which is why calibration serves the bf16 container. Radiance 2.5.0 takes **no CLI flags besides
   `--config`**: render a per-slice YAML with `tp-wire`/`p2p`/`calib-*` model keys. 2 x 15-layer slices.
5. **convert-gptq** (`--gpus 0,1`, `--reuse` the RTN output): q4 ~60 min, q5 ~60, q6 ~60. Check for 0 RTN lines.
   Actual sizes: 17.39 / 20.50 / 23.61 GB.

## Gotchas
- **Flux Job immutable-template race**: editing a Job's template means delete + recreate. Delete the old Job only
  AFTER the source-controller has fetched the new revision (check `gitrepository/flux-system` status revision), or
  Flux re-applies the old template.
- The server config is a template rendered by the init container: `__RAD__` (env RAD), `__VISION__` (env VISION,
  default `ram`), `__KV__` (env KV, default `bf16`). Both Deployments share one ConfigMap, so **any change to the
  template or the init script restarts both** (it cut off a running eval once). Prefer per-Deployment env changes.
- `kv-cache-dtype`: only `bf16` and `i8` are accepted for this arch (i6r/i4r/fp8 are refused). Startup ledger for
  4 x 131072: bf16 **11.20 GiB**, i8 **5.62 GiB** (524,352 tokens). The ledger line is
  `kubectl logs deploy/medgemma2-radiance -c radiance | grep "kv cache"`.
- `vision-tower-placement: vram` is the one to use. `ram` ran VQA-RAD in 5206 s vs 139 s on VRAM (equal accuracy),
  and with Q4 + vision in VRAM the KV still backs 4 x 128K at bf16.
- `prefix-cache-mib: 0` (ZDR: no prompt-derived data on disk); GPU prefix reuse stays on.
- A dead `Init:ContainerStatusUnknown` pod left behind after a rollout blocks "all pods Running" wait loops: delete it.
- Debug the scratch image with `kubectl exec <pod> -c radiance -- busybox sh`; `radiance --config F --check` validates
  a config without loading the model.

## Eval kit (outside the repo, on the orchestrator host)
`~/.cache/pi-orch/home-k8s/scratch/mg-evalkit` (`scripts/run_eval.py`, `sets/`, `runs/`). Four sets: MedQA 300,
MedMCQA 300, PubMedQA 250, VQA-RAD 200; C4, max-tokens 512, thinking off. Per-run `*.summary.json` has accuracy and
throughput. Port-forward or run from a pod that reaches `medgemma2-radiance[-b].default.svc:8000`, model `medgemma2-rad`.

## Results (2026-12-05, accuracy %, C4)
| variant | MedQA | MedMCQA | PubMedQA | VQA-RAD | text tok/s agg |
|---|---|---|---|---|---|
| GGUF Q4_K_M | 86.3 | 72.3 | 78.4 | 77.5 | 33 |
| GGUF UD-Q5_K_XL | 85.7 | 72.0 | 78.4 | 77.0 | |
| GGUF Q6_K | 85.3 | 71.3 | 77.6 | 78.5 | |
| rad Q4 RTN | 84.3 | 71.0 | 78.8 | 81.5 | 69 |
| rad Q4-i8t (GPTQ) | 85.3 | 70.3 | 80.0 | 82.5 | 68 |
| rad Q5-i8t | 84.7 | 70.7 | 78.8 | 82.0 | 64 |
| rad Q4-i8t, vision vram, **i8 KV** | 84.3 | 72.7 | 79.6 | 82.5 (140 s) | 70 |
| rad Q6-i8t | 84.3 | 71.3 | 78.4 | 83.5 (vision in ram) | 59 |

Takeaways: text accuracy is within noise across all variants; Radiance is ~4-5 points better on VQA-RAD and ~2x
faster on text than llama.cpp; i8 KV costs nothing measurable (all four sets within noise of bf16, same speed) and
halves KV; **Q4-i8t + vision in VRAM + i8 KV** is the practical default. Not yet measured: i8 KV on long-context needles.

## Browser test (2026-12-05, Open WebUI v0.12.4)
Done without touching the tailnet Open WebUI: a throwaway local container on the workstation
(`docker run --network host -e PORT=18080 -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False -e OFFLINE_MODE=True
-e OPENAI_API_BASE_URL=http://127.0.0.1:18000/v1 ...`) against `kubectl port-forward svc/medgemma2-radiance 18000:8000`,
driven with `pnpx @playwright/cli` (attach an image via `page.locator('input[type=file]').setInputFiles(...)`).
Results on Q4-i8t / vision vram / i8 KV: streaming works, reasoning lands in Open WebUI's collapsible "Thought for N
seconds", chat titles generate, image upload + question answered correctly (VQA-RAD 0259), and a follow-up turn keeps
the image in context. Model quirk seen: it described the heart as on "the left side of the image" (radiological
convention puts the patient's left on the image's right) - a model limitation, not a serving issue.

## Live on the Collective (2026-12-05)
Q6-i8t on qwen-image's card (qwen-image parked), alias `medgemma2-26b-a4b`, concurrency 4, context 262144, levels
none/low/medium/high, inputs text+image. Config: max-model-len 262144, max-num-seqs 4, i8 KV, vision vram.
- **Context:** Radiance sizes KV to what is free: at 4 x 262144 it took 8.58 GiB = 833,728 tokens (backs 81% of the
  worst case, 3.2 full-length sessions). Needle loop (`ctxloop.py`, 5 codes in filler logs): 5/5 at 86K, 130K, 174K,
  216K and 259K prompt tokens; prefill of 259K took 135 s. At 4 x 131072 it was 5.62 GiB / 524,352 tokens.
- **Reloader:** the Deployment carries `reloader.stakater.com/auto`, so a ConfigMap edit rolls the pod (before that a
  CM-only change did nothing until the pod restarted).
- **HF:** `apps/medgemma2-hf-upload.yaml.hold` pushed card + recipes and the three .rad files to `dbirks/medgemma-2-26b-a4b-it-radiance` (private first). Token secret
  `hf-dbirks-upload` was made from the workstation's `hf auth login` token file with `--from-file`, never printed. The card and recipes no longer live in this repo (removed 2026-12-07, user): edit them on the Hub
  (or a separate repo); this repo's git history still has the last copy under `hf/`.

## Parking and restore
The eval parks `qwen38-27b-radiance` and `qwen-image-radiance` (replicas 0 plus their blocks commented in both
`apps/llm-collective-contributor*.yaml`). Restore = replicas 1 and uncomment; set `medgemma2-radiance` and
`medgemma2-llamacpp` to 0. Both were restored 2026-12-05 after this round.
