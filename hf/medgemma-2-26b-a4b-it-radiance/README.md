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
- rad
- amd
- rocm
- gemma4
- medgemma
- medical
- moe
- gptq
- quantized
extra_gated_heading: Access MedGemma 2 (Radiance Q4/Q5/Q6) on Hugging Face
extra_gated_prompt: >-
  This is a Model Derivative of Google's MedGemma 2 and is distributed under the
  Health AI Developer Foundations Terms of Use
  (https://developers.google.com/health-ai-developer-foundations/terms), including the
  use restrictions in Section 3.2 and the HAI-DEF Prohibited Use Policy
  (https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy).
  To access these files you must agree to those terms. This model is not intended for
  clinical use.
extra_gated_button_content: Agree and access repository
extra_gated_fields:
  I agree to the Health AI Developer Foundations Terms of Use and Prohibited Use Policy: checkbox
---

# MedGemma 2 26B-A4B-it, Radiance Q4 / Q5 / Q6

4, 5 and 6-bit [Radiance](https://codeberg.org/StillDeadcode/radiance) containers (`.rad`) of
[google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it), Google's
medical post-train of Gemma 4 26B-A4B, for AMD GPUs.

- Each file runs on **one 32 GB card**, with vision, at up to the full **262,144-token** context.
- The routed experts are GPTQ-calibrated, not just rounded.
- I tested every file against the llama.cpp GGUFs on the same card with the same prompts. Text accuracy came out the same, image accuracy (VQA-RAD) 4 to 6 points higher, and text decode about twice as fast.

> **Not for clinical use.** MedGemma is a developer foundation model. Its outputs are not
> validated for diagnosis or treatment decisions. Google's
> [MedGemma model card](https://huggingface.co/google/medgemma-2-26B-A4B-it) covers intended
> use and limitations, and they apply to this derivative too.

## Files

| File | Routed experts | Size on disk |
|---|---|---|
| `medgemma2-q4-i8t.rad` | 4-bit | 17.39 GB |
| `medgemma2-q5-i8t.rad` | 5-bit | 20.50 GB |
| `medgemma2-q6-i8t.rad` | 6-bit | 23.61 GB |

The three files differ only in the bit width of the routed experts. Everything else is the same:

- **Routed experts:** GPTQ, trellis-coded, Hadamard-rotated (fwht128).
- **Attention and dense layers:** int8, rotated, GPTQ.
- **Left in bf16:** the vision tower, embeddings, router and norms.
- **Vision:** built in. You don't need a separate projector file.

## Which one should I use?

Start with **Q4**.

| If you... | Use |
|---|---|
| Want the smallest and fastest, with the same text accuracy | **Q4** |
| Mostly ask about images and have the VRAM to spare | **Q6** |
| Want something in between | Q5 (it didn't win anything in my tests) |

The reasons:

1. **Text:** all three scored within noise of each other and of the GGUFs.
2. **Images:** Q6 scored highest on VQA-RAD (83.5). Q4 (82.5) and Q5 (82.0) are close.
3. **Speed:** Q4 decodes about 15% faster than Q6.
4. **Memory:** Q4 leaves about 5 GiB more VRAM for KV cache than Q6.

## Scores

Accuracy in percent, higher is better. **Bold** marks the best result in each column.

| Variant | MedQA | MedMCQA | PubMedQA | VQA-RAD |
|---|---|---|---|---|
| GGUF Q4_K_M ([ggml-org](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)) | **86.3** | 72.3 | 78.4 | 77.5 |
| GGUF UD-Q5_K_XL ([unsloth](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF)) | 85.7 | 72.0 | 78.4 | 77.0 |
| GGUF Q6_K ([ggml-org](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)) | 85.3 | 71.3 | 77.6 | 78.5 |
| **Radiance Q4** | 85.3 | 70.3 | **80.0** | 82.5 |
| **Radiance Q5** | 84.7 | 70.7 | 78.8 | 82.0 |
| **Radiance Q6** | 84.3 | 71.3 | 78.4 | **83.5** |
| Radiance Q4, i8 KV cache | 84.3 | **72.7** | 79.6 | 82.5 |

What I take from this:

- **Noise:** each set has 200 to 300 questions, so anything under about 2.5 points is noise.
- **Text:** a tie. No file is clearly better than any other, GGUF or Radiance.
- **Images:** every Radiance file beat every GGUF on VQA-RAD, by 3.5 to 6.5 points.
- **i8 KV cache:** same scores as bf16 KV on all four sets, at half the KV memory.
- **Calibration:** a plain round-to-nearest Q4 scored 84.3 / 71.0 / 78.8 / 81.5, so GPTQ added about a point on images and PubMedQA.

**These scores are with thinking off** and a 512-token answer limit, to keep the runs fast and the
comparison fair. They're lower than what MedGemma 2 gets when it thinks. For example,
[FrancyPantz's int8 build](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8)
reports about 96% on a MedQA sample with thinking on. Compare the rows of this table with each
other, not with numbers from other cards.

### Speed

Text decode with 4 requests in flight, total tokens per second, on the same card:

| Variant | Tokens/s |
|---|---|
| GGUF Q4_K_M (llama.cpp) | 33 |
| Radiance Q4 | 68 (70 with i8 KV) |
| Radiance Q5 | 64 |
| Radiance Q6 | 59 |

Image questions (vision tower in VRAM) took 2.6 s each at the median, 4 in flight.

### How I tested

- **Card:** one AMD Radeon AI PRO R9700 (32 GB, gfx1201).
- **Engines:** Radiance 2.5.0 for the `.rad` files, llama.cpp ROCm b12888 for the GGUFs.
- **Settings:** same prompts for every variant, 4 requests in flight, 512-token answer limit, thinking off.
- **Sets:** public test or validation splits, sampled once with seed 12345:
  - [MedQA-USMLE 4-option](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), test, 300 questions
  - [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), validation, 300 questions
  - [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), pqa_labeled, 250 questions
  - [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad), closed-answer test items, 200 questions
- **Caveat:** these sets are public, so some may overlap with the base model's training data. Read the scores as "quantization kept the model's ability", not as new benchmark results.

## VRAM

Total VRAM is the weights, plus the vision tower, plus the KV cache. The weights are different
for each file. The vision tower and the KV cache are the same.

| | Q4 | Q5 | Q6 |
|---|---|---|---|
| Weights | ~16.2 GiB | ~19.1 GiB | 21.5 GiB |
| Vision tower | 1.0 GiB | 1.0 GiB | 1.0 GiB |
| KV cache, 4 x 128K tokens, i8 | 5.6 GiB | 5.6 GiB | 5.6 GiB |
| **Total** | **~22.8 GiB** | **~25.7 GiB** | **28.1 GiB** |
| Same, with bf16 KV (11.2 GiB) | fits | tight, not tested | doesn't fit |

- I measured the Q6 numbers at startup. The Q4 and Q5 weights are from the conversion plan, which overstated Q6 by about 0.5 GiB.
- The KV cache costs about 10-11 KiB per token at i8, and twice that at bf16.
- **Radiance sizes the KV cache to fit the free VRAM.** With Q6, a 262,144 context and 4 slots, it took 8.58 GiB, or 833,728 tokens. That's 3.2 full-length sessions at once, or 4 shorter ones.
- **24 GB cards:** Q4 with i8 KV should fit about 2 x 128K. I haven't tried it.

### Context length

I ran Q6 at a 262,144 context and hid five codes in filler text at different depths.

| Prompt tokens | Codes found | Time |
|---|---|---|
| 86,603 | 5 / 5 | 21 s |
| 130,372 | 5 / 5 | 41 s |
| 174,153 | 5 / 5 | 67 s |
| 215,733 | 5 / 5 | 97 s |
| 259,123 | 5 / 5 | 135 s |

This shows the whole window is reachable. It doesn't show that reasoning over 250K tokens of
notes is as good as over 8K. Google validated MedGemma 2 to 128K.

## Quick start

### 1. Download one file

Accept the terms on this page first, then:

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
    tp: 1
    placement: all_vram
    max-model-len: 262144            # 131072 guarantees 4 full-length sessions
    max-num-seqs: 4
    kv-cache-dtype: i8               # this model takes bf16 or i8; i8 scored the same
    vision-tower-placement: vram     # "ram" works, but image questions were ~37x slower
    num-speculative-tokens: 0        # no drafter in these files
```

Radiance 2.5.0 reads all its settings from this file and takes no other flags.

### 3. Run it

```bash
docker run --rm -p 8000:8000 \
  --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD/models:/models:ro" \
  stilldeadcode/radiance:2.5.0 --config /models/radiance.yaml
```

The first load takes about a minute.

### 4. Ask it something

The server speaks the OpenAI chat completions API:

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

**Thinking.** MedGemma 2 thinks before it answers unless you tell it not to.

- `"reasoning_effort": "none"` turns thinking off.
- `low`, `medium` or `high` turns it on. Leaving the field out also turns it on.
- With thinking on, hard questions can use 6-10K tokens of reasoning. Set `max_tokens` to 8192 or more, or the visible answer may come back empty.
- Google's suggested sampling is temperature 1.0, top-p 0.95, top-k 64.

## How I made these

Everything ran in the `stilldeadcode/radiance:2.5.0` image on two R9700s.

### 1. Pad the checkpoint

Radiance's rotated formats work on blocks of 128 columns. MedGemma's expert width (704) and
dense width (2112) aren't multiples of 128, so I padded them with zeros using Radiance's own
`tools/pad_tp.py`:

```bash
python3 radiance-src/tools/pad_tp.py medgemma-2-26b-a4b-it medgemma-2-26b-a4b-it-pad --moe-ffn 768 --ff 2176
```

The new rows and columns are all zeros, so the model's output doesn't change. I checked every
padded tensor against the original, element by element.

### 2. Build a bf16 container

GPTQ needs statistics from the unquantized model, so first convert it as-is:

```bash
rad-convert medgemma-2-26b-a4b-it-pad -o medgemma2-bf16.rad --max-ctx 8192 -v
```

### 3. Record calibration data

Serve the bf16 container in calibration mode. Radiance reads a text corpus and writes one Gram
matrix per weight. The bf16 container is about 52 GiB, so this needs two cards (`tp: 2`). I ran
it in two passes of 15 layers each to keep the buffers small.

Start from the Quick start config with `model: medgemma2-bf16.rad`, `tp: 2` and
`max-model-len: 4096`, then add:

```yaml
    p2p: "off"
    tp-wire: exact                 # a lossy all-reduce would skew the statistics
    calib-corpus: /corpus/calib.jsonl
    calib-dir: /work/calib/0-15
    calib-layers: "0:15"           # second pass: /work/calib/15-30 and "15:30"
```

```bash
radiance --config calib-0-15.yaml
radiance --config calib-15-30.yaml
mkdir -p /work/calib/all && ln -s /work/calib/*-*/gram.*.bin /work/calib/all/
```

**Corpus:** 640 documents, 340,977 tokens. 70% general text (wikitext-103), 30% PubMed
abstracts (PubMedQA `pqa_artificial`). None of it overlaps the eval sets. The file is JSONL, one
`{"prompt": "..."}` per line.

### 4. Convert

The recipes are in [`recipes/`](recipes/), with a comment on every option.

```bash
CALIB=/work/calib/all rad-convert medgemma-2-26b-a4b-it-pad \
  --recipe recipes/medgemma2-q4-i8t.recipe \
  -o medgemma2-q4-i8t.rad \
  --gpus 0,1 --gpu-workers 2 --max-ctx 131072 -v
```

- Swap in the Q5 or Q6 recipe for the other files. Each conversion took about an hour.
- **Check the log for "RTN" lines.** There should be none. An RTN line means a weight found no calibration data and was only rounded.
- `--reuse <an earlier .rad>` skips weights whose format didn't change, which makes re-runs faster.

The expert lines in the Q4 recipe:

```text
blk.*.ffn_gate_up_exps.*.weight  gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128 tcq_gain=1.12 damp=0.01 calib=$CALIB tcq_order=1
blk.*.ffn_down_exps.*.weight     gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=256 block=1x* scale=f32 transform=fwht128 tcq_gain=1.12 damp=0.01 calib=$CALIB tcq_order=1
```

Q5 and Q6 change `codes=u4` to `codes=u5` or `codes=u6`, and nothing else.

## Notes

- **Left and right:** shown a PA chest film, the model once put the heart on "the left side of the image". Don't trust it on laterality.
- **Radiance only:** llama.cpp, vLLM and Transformers can't load `.rad` files. Use the GGUFs above or the original checkpoint with those.
- **Hardware:** I've only run these on the R9700 (gfx1201).
- **Comparing sizes:** each `.rad` includes the vision tower. The GGUF sizes (Q4_K_M 17.5 GB, UD-Q5_K_XL 21.2 GB, Q6_K 23.0 GB) don't include their 0.8 GB `mmproj` file.
- **No drafter.** These files don't include a speculative-decoding drafter. If you have two cards and want speed, FrancyPantz's [int8 build with the z-lab DFlash drafter](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) reports about 1.5x faster single-request decode.

## License and attribution

- **MedGemma 2:** [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and the [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy). HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms. See `NOTICE`.
- **Recipes** in this repo: Apache License 2.0.
