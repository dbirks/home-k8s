---
name: valen-decision
description: Serve and smoke-test Valen-Decision-1.5-9B with the official Valen vLLM plugin on the laptop RTX 5090. Use for issue 196 decision-model deployment, /v1/systemone image requests, and normalized bbox checks.
---

# Valen decision serving

- Manifests: `apps/valen-decision-models.yaml` (25Gi laptop PVC and verified download Job) and `apps/valen-decision.yaml` (Deployment plus ClusterIP Service). The Deployment is parked at `replicas: 0`; set it to 1 only after `apps/muse-glimmer.yaml` goes to 0.
- Model revision: `fbcca2709c82d0ff668b2247557b8cfac91e75c7`; local path `/models/valen-decision-1.5-9b`. The Job checks every file size and all six LFS SHA-256 values before writing its marker.
- Engine: vLLM 0.33.0 plus Valen plugin commit `35f673ac0ea571953fdc3bbc75348cf24392f958`. The launcher uses pooling, BF16, eager execution, Triton GDN prefill, no prefix cache, 8192 tokens, two sequences, and GPU utilization 0.60. HAMi reserves 20000 MiB.
- Endpoint: `POST /v1/systemone`, model `valen`. Use top-level `images: [{url: "data:image/png;base64,..."}]`; the local plugin does not accept the hosted API's `assets` form. Answers are keyed by question ID: `noul`, `choice`, and `bbox`. Bbox is normalized `[x1,y1,x2,y2]` against the original image.

## Test

Generate the deterministic 1280x800 image without contacting a server:

```bash
.agents/skills/valen-decision/scripts/systemone-smoke.sh --image-only /tmp/valen-systemone.png
```

Forward the Service to a free port (for example 19000), then run the POST smoke test:

```bash
kubectl --context admin@home port-forward svc/valen-decision 19000:8000 & pid=$!
.agents/skills/valen-decision/scripts/systemone-smoke.sh http://127.0.0.1:19000 /tmp/valen-systemone.png
kill "$pid"
```

The script draws a blue Submit button at pixels `[440,320,840,480]`, posts `noul`, `choice`, and `bbox` questions together, and prints the answers plus predicted and expected pixel boxes. Actual SM120 inference, latency, and the safe memory utilization floor remain unconfirmed until this test runs.

## AMD R9700 trial (HIP GGUF, apps/valen-decision-gguf.yaml) — measured 2026-12-23
- Valen's patched llama.cpp builds for gfx1201 (apps/valen-decision-gguf-build.yaml, about 15 min on bigly; request 1 CPU,
  bigly has only 4). It works: same answers as the 5090 BF16 copy (noul 0.98 vs 0.99, choice identical, bbox within ~20 px).
- Speed: ~2.0 s per 1280x800 screenshot read with `-fa on` (2.6 s with `-fa off`) vs ~0.11 s on the 5090 vLLM copy.
- Needs `-ub 2048` and `--image-min-tokens 1024`: decision reads take the whole prompt in ONE ubatch, so the default 512
  silently caps images at 256 tokens (bad grounding).
- The llama.cpp runtime ONLY accepts images inside `state.messages` content parts (`image_url`); top-level `images` gets
  400 "Valen media must be in ordered message content parts". The vLLM plugin accepts both. Send the messages form.
- Parked at replicas 0; switching cards = park muse-glimmer-radiance first (one card, no surge).

## Live config: online FP8 beside AmphionLive (2026-12-23)
- `--quantization fp8_per_tensor` passes through launch_server's parse_known_args (plain `fp8` raises on vLLM 0.33).
  It quantizes 262 backbone and vision linears; the F32 decision/grounding heads stay F32. Weights 8.87 GiB (BF16 15.7).
- `--gpu-memory-utilization 0.44` is against the FULL 32 GB card because the HAMi hook is off (`CUDA_DISABLE_CONTROL`);
  the `nvidia.com/gpumem 15360` limit is only the HAMi ledger slice that lets AmphionLive schedule beside it.
- Accuracy, labelled synthetic set (scratch evalset.py: 10 buttons + 4 no-button screens, 1280x800): choice 14/14,
  bbox IoU mean 0.88, min 0.79, all 10 at least 0.5. Latency ~0.09-0.13 s direct, ~0.27 s through the Collective.
- Rollback to BF16: drop the two quantization lines, util 0.60, `gpumem-percentage 100`, and park AmphionLive.
