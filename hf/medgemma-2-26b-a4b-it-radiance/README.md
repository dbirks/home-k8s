---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model:
- google/medgemma-2-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
language:
- en
tags:
- radiance
- quantized
- gptq
- medical
- gemma4
- rocm
---

# MedGemma 2 26B-A4B-it, Radiance Q4 / Q5 / Q6

Calibrated GPTQ quantizations of
[google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it) for the
[Radiance](https://hub.docker.com/r/stilldeadcode/radiance) 2.5.0 inference engine (AMD ROCm).

- Each file runs on **one 32 GB GPU**, with vision, at up to the full **262,144-token** context.
- We tested every file against the llama.cpp GGUFs on the same card, with the same prompts.
- Text accuracy is the same as the GGUFs. Image accuracy (VQA-RAD) is 4 to 6 points higher. Text decode is about 2x faster.

> **Not a medical device.** These are research quantizations of a research model. Read
> [Notes and limits](#notes-and-limits) before you use them.

## Files

| File | Routed experts | Size on disk | Card we tested |
|---|---|---|---|
| `medgemma2-q4-i8t.rad` | 4-bit | 17.39 GB | Radeon AI PRO R9700, 32 GB |
| `medgemma2-q5-i8t.rad` | 5-bit | 20.50 GB | Radeon AI PRO R9700, 32 GB |
| `medgemma2-q6-i8t.rad` | 6-bit | 23.61 GB | Radeon AI PRO R9700, 32 GB |

All three files use the same layout:

- **Routed experts:** GPTQ trellis codes, Hadamard-rotated (fwht128). The bit width is the only difference between the files.
- **Attention and dense layers ("trunk"):** rotated int8, GPTQ.
- **Kept in bf16:** the vision tower, embeddings, router and norms (668 small tensors).
- **Vision:** included in each file. You do not need a separate projector file.

## Which file should I use?

Start with **Q4**. Change only if you have a specific reason.

| If you... | Use |
|---|---|
| Want the best default: smallest, fastest, same text accuracy | **Q4** |
| Mostly ask questions about medical images, and have the VRAM | **Q6** |
| Want something between the two | Q5 (it had no clear win in our tests) |

Why:

1. **Text:** all three files score within noise of each other, and within noise of the GGUFs.
2. **Images:** Q6 scored highest on VQA-RAD (83.5). Q4 (82.5) and Q5 (82.0) are close behind.
3. **Speed:** Q4 decodes about 15% faster than Q6.
4. **Memory:** Q4 leaves about 5 GiB more VRAM for KV cache than Q6.

## Scores

Accuracy in percent. Higher is better. **Bold** is the best result in each column.

| Variant | MedQA | MedMCQA | PubMedQA | VQA-RAD |
|---|---|---|---|---|
| GGUF Q4_K_M ([ggml-org](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)) | **86.3** | 72.3 | 78.4 | 77.5 |
| GGUF UD-Q5_K_XL ([unsloth](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF)) | 85.7 | 72.0 | 78.4 | 77.0 |
| GGUF Q6_K ([ggml-org](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)) | 85.3 | 71.3 | 77.6 | 78.5 |
| **Radiance Q4** | 85.3 | 70.3 | **80.0** | 82.5 |
| **Radiance Q5** | 84.7 | 70.7 | 78.8 | 82.0 |
| **Radiance Q6** | 84.3 | 71.3 | 78.4 | **83.5** |
| Radiance Q4 with i8 KV cache | 84.3 | **72.7** | 79.6 | 82.5 |

### What the scores show

- **Noise level:** each set has 200 to 300 questions, so a difference smaller than about 2.5 points is noise.
- **Text (MedQA, MedMCQA, PubMedQA):** no variant is clearly better. The GGUFs and the Radiance files are tied.
- **Images (VQA-RAD):** every Radiance file beats every GGUF, by 3.5 to 6.5 points.
- **i8 KV cache:** it scored the same as bf16 KV on all four sets, so it halves KV memory at no measurable cost.
- **Calibration:** an uncalibrated round-to-nearest Q4 scored 84.3 / 71.0 / 78.8 / 81.5. Calibrated GPTQ adds about one point on images and PubMedQA.

### Speed

Text decode, four requests at once, aggregate tokens per second, same R9700 card:

| Variant | Tokens/s (4 requests) |
|---|---|
| GGUF Q4_K_M (llama.cpp) | 33 |
| Radiance Q4 | 68 (70 with i8 KV) |
| Radiance Q5 | 64 |
| Radiance Q6 | 59 |

Image questions (VQA-RAD, vision tower in VRAM): median latency 2.6 s per question at four requests at once.

### How we tested

- **Card:** one AMD Radeon AI PRO R9700 (32 GB, gfx1201), ROCm.
- **Engines:** Radiance 2.5.0 for the `.rad` files, llama.cpp ROCm build b12888 for the GGUFs.
- **Settings:** identical prompts, 4 requests at once, maximum 512 output tokens, thinking off.
- **Sets** (public test or validation splits, sampled once with seed 12345):
  - [MedQA-USMLE 4-option](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), test, 300 questions
  - [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), validation, 300 questions
  - [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), pqa_labeled, 250 questions
  - [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad), closed-answer test items, 200 questions

## VRAM

Total VRAM is the weights, plus the vision tower, plus the KV cache.

| | Q4 | Q5 | Q6 |
|---|---|---|---|
| Weights | ~16.2 GiB | ~19.1 GiB | 21.5 GiB |
| Vision tower (in VRAM) | 1.0 GiB | 1.0 GiB | 1.0 GiB |
| KV cache, 4 x 128K, i8 | 5.6 GiB | 5.6 GiB | 5.6 GiB |
| **Total, 4 x 128K, i8 KV** | **~22.8 GiB** | **~25.7 GiB** | **28.1 GiB** |
| KV cache, 4 x 128K, bf16 instead | 11.2 GiB (fits) | 11.2 GiB (tight, not tested) | 11.2 GiB (does not fit) |

- Q6 numbers are measured at engine startup. Q4 and Q5 weights are from the conversion plan, which overstated Q6 by about 0.5 GiB.
- **KV cost:** about 10-11 KiB per token at i8, and twice that at bf16.
- **Radiance sizes the KV cache to the free VRAM.** With Q6, 262,144 context and 4 slots, it took 8.58 GiB (833,728 tokens). That holds 3.2 full-length sessions at once, or 4 shorter ones.
- **Smaller cards:** Q4 with i8 KV should leave room for about 2 x 128K on a 24 GB card. We did not test this.

### Context length

We tested Q6 at 262,144 context with a needle test: five codes hidden in filler text.

| Prompt tokens | Codes found | Time |
|---|---|---|
| 86,603 | 5 / 5 | 21 s |
| 130,372 | 5 / 5 | 41 s |
| 174,153 | 5 / 5 | 67 s |
| 215,733 | 5 / 5 | 97 s |
| 259,123 | 5 / 5 | 135 s |

## Quick start

### 1. Download one file

```bash
hf download dbirks/medgemma-2-26b-a4b-it-radiance medgemma2-q4-i8t.rad --local-dir ./models
```

### 2. Write a config

Save this as `./models/radiance.yaml`:

```yaml
server:
  host: 0.0.0.0
  port: 8000
models:
  medgemma2-rad:                     # the "model" name clients send
    model: /models/medgemma2-q4-i8t.rad
    tp: 1                            # one card per model
    placement: all_vram
    max-model-len: 262144            # use 131072 to guarantee 4 full-length sessions
    max-num-seqs: 4
    kv-cache-dtype: i8               # bf16 or i8 only for this model; i8 scores the same
    vision-tower-placement: vram     # "ram" works, but image questions were ~37x slower
    num-speculative-tokens: 0        # no drafter is included
```

Radiance 2.5.0 takes all its settings from this file. It accepts no other command-line flags.

### 3. Run the engine

```bash
docker run --rm -p 8000:8000 \
  --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD/models:/models:ro" \
  stilldeadcode/radiance:2.5.0 --config /models/radiance.yaml
```

The first load takes about one minute.

### 4. Send a request

The server speaks the OpenAI chat completions API.

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "medgemma2-rad",
  "reasoning_effort": "none",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Is there a pleural effusion? Answer yes or no."},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<BASE64>"}}
  ]}]
}'
```

**Thinking:** set `reasoning_effort` to `none` to turn thinking off. Set `low`, `medium` or `high` to turn it on. If you leave it out, the model thinks.

## How these files were made

All steps ran in the `stilldeadcode/radiance:2.5.0` image on two R9700 cards. Each step is shown with the command we ran.

### Step 1: Pad the checkpoint

Radiance's rotated encodings need whole 128-column blocks. MedGemma's expert width (704) and dense width (2112) are not multiples of 128, so pad them with zeros, using Radiance's own `tools/pad_tp.py`:

```bash
python3 tools/pad_tp.py medgemma-2-26b-a4b-it medgemma-2-26b-a4b-it-pad --moe-ffn 768 --ff 2176
```

The padding is zero-filled, so the model's output does not change. We verified the padded tensors element by element against the original.

### Step 2: Build a bf16 container

Calibration runs on an unquantized container:

```bash
rad-convert medgemma-2-26b-a4b-it-pad -o medgemma2-bf16.rad --max-ctx 8192 -v
```

### Step 3: Record calibration statistics

Serve the bf16 container in calibration mode. The engine reads a text corpus and writes one Hessian (Gram matrix) per quantized weight. The bf16 container is about 52 GiB, so this step uses two cards (`tp: 2`), in two slices of 15 layers each.

Add these keys to the model entry of a config like the one in Quick start (with `model: medgemma2-bf16.rad`, `tp: 2`, `max-model-len: 4096`):

```yaml
    p2p: "off"                     # our board has no GPU peer-to-peer
    tp-wire: exact                 # a lossy all-reduce would change the statistics
    calib-corpus: /corpus/calib.jsonl
    calib-dir: /work/calib/0-15
    calib-layers: "0:15"           # second run: calib-dir /work/calib/15-30, calib-layers "15:30"
```

```bash
radiance --config calib-0-15.yaml
radiance --config calib-15-30.yaml
mkdir -p /work/calib/all && ln -s /work/calib/*-*/gram.*.bin /work/calib/all/
```

**Calibration corpus:** 640 documents, 340,977 tokens (the engine's own count). 70% general text (wikitext-103), 30% PubMed abstracts (PubMedQA `pqa_artificial`). It shares no items with any eval set. The JSONL form is one `{"prompt": "..."}` object per line.

### Step 4: Convert

The recipes are in [`recipes/`](recipes/). Each recipe explains every option it uses.

```bash
CALIB=/work/calib/all rad-convert medgemma-2-26b-a4b-it-pad \
  --recipe recipes/medgemma2-q4-i8t.recipe \
  -o medgemma2-q4-i8t.rad \
  --gpus 0,1 --gpu-workers 2 --max-ctx 131072 -v
```

- Use the Q5 or Q6 recipe for the other files.
- Each conversion took about 60 minutes on two R9700s.
- **Check the output.** The log must show no "RTN" lines. An RTN line means a weight found no calibration data and fell back to round-to-nearest.
- **Faster re-runs:** `--reuse <an earlier .rad>` skips weights whose encoding did not change.

The expert lines in the Q4 recipe:

```text
blk.*.ffn_gate_up_exps.*.weight  gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.12 damp=0.01 calib=$CALIB tcq_order=1
blk.*.ffn_down_exps.*.weight     gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=256 block=1x* scale=f32 transform=fwht128 tcq_gain=1.12 damp=0.01 calib=$CALIB tcq_order=1
```

Q5 and Q6 change only `codes=u4` to `codes=u5` or `codes=u6`.

## Notes and limits

- **Not a medical device.** Do not use these files for diagnosis or treatment decisions. Follow the [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms) and Google's MedGemma model card, including its intended-use and limitations sections.
- **Laterality:** in one test with a PA chest film, the model said the heart was on "the left side of the image". Do not rely on it for left/right.
- **Engine:** these files are for Radiance 2.5.0 only. llama.cpp, vLLM and Transformers cannot load `.rad` files. For those engines, use the GGUFs linked above, or the original checkpoint.
- **Hardware:** we tested only on the AMD Radeon AI PRO R9700 (gfx1201).
- **Multi-GPU:** on our board, which has no GPU peer-to-peer, two cards (TP2) gave lower throughput than one card. Run one model per card.
- **Sizes vs GGUFs:** each `.rad` file includes the vision tower. The GGUF sizes (Q4_K_M 17.5 GB, UD-Q5_K_XL 21.2 GB, Q6_K 23.0 GB) do not include their 0.8 GB `mmproj` file.
- **No drafter:** speculative decoding is not available for these files.
