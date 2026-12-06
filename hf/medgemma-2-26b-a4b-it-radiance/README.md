---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model:
- google/medgemma-2-26B-A4B-it
pipeline_tag: image-text-to-text
tags:
- radiance
- quantized
- gptq
- medical
- gemma4
- rocm
---

# MedGemma 2 26B-A4B-it: Radiance Q4 / Q5 / Q6 (calibrated GPTQ)

Native [Radiance](https://hub.docker.com/r/stilldeadcode/radiance) 2.5.0 containers of
[google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it), made and evaluated on one
AMD Radeon AI PRO R9700 (32 GB). Vision works. Each file fits a single 32 GB card with room for 4 x 128K sessions of KV.

| file | routed experts | trunk | size | fits |
|---|---|---|---|---|
| `medgemma2-q4-i8t.rad` | 4-bit trellis (GPTQ) | rotated int8 | 17.39 GB | 24 GB+ cards |
| `medgemma2-q5-i8t.rad` | 5-bit trellis (GPTQ) | rotated int8 | 20.50 GB | 32 GB cards |
| `medgemma2-q6-i8t.rad` | 6-bit trellis (GPTQ) | rotated int8 | 23.61 GB | 32 GB cards |

## Which one?

- **Q4-i8t:** the default. It is the smallest and fastest, and on text it scores the same as Q5 and Q6.
- **Q6-i8t:** best on the image set (VQA-RAD 83.5). Pick it if you have the VRAM and image questions matter most.
- **Q5-i8t:** sits between the two and has no clear advantage in our tests.

## Evals (accuracy %, identical prompts, concurrency 4, max 512 tokens, thinking off)

Measured against the upstream llama.cpp GGUFs on the same card. llama.cpp ROCm b12888 served the GGUFs.

| variant | MedQA (300) | MedMCQA (300) | PubMedQA (250) | VQA-RAD (200) | text tok/s, C4 aggregate |
|---|---|---|---|---|---|
| GGUF Q4_K_M ([ggml-org](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)) | 86.3 | 72.3 | 78.4 | 77.5 | 33 |
| GGUF UD-Q5_K_XL ([unsloth](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF)) | 85.7 | 72.0 | 78.4 | 77.0 | |
| GGUF Q6_K | 85.3 | 71.3 | 77.6 | 78.5 | |
| **Radiance Q4-i8t** | 85.3 | 70.3 | 80.0 | 82.5 | 68 |
| **Radiance Q5-i8t** | 84.7 | 70.7 | 78.8 | 82.0 | 64 |
| **Radiance Q6-i8t** | 84.3 | 71.3 | 78.4 | 83.5 | 59 |
| Radiance Q4-i8t, i8 KV | 84.3 | 72.7 | 79.6 | 82.5 | 70 |

**How to read this**
- **Noise:** with 250-300 questions per set, differences of about ±2.5 points are within noise. All text results are within noise of each other.
- **Images:** the Radiance files are 4-6 points ahead of the GGUFs on VQA-RAD.
- **Speed:** they decode text about 2x faster than llama.cpp on the same card.
- **Quantisation-only baselines:** an uncalibrated round-to-nearest Q4 scored 84.3 / 71.0 / 78.8 / 81.5.

Eval sets, all public test or validation splits, frozen with seed 12345:
- [MedQA-USMLE 4-option](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) test
- [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) validation
- [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) pqa_labeled
- [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) closed test items

## Serving (Radiance 2.5.0)

```yaml
models:
  medgemma2-rad:
    model: /models/medgemma2-q4-i8t.rad
    tp: 1
    placement: all_vram
    max-model-len: 131072
    max-num-seqs: 4
    kv-cache-dtype: i8              # bf16 or i8 only for this arch; i8 = same scores, half the KV
    vision-tower-placement: vram    # ram works but VQA took 5,206 s vs 139 s
    num-speculative-tokens: 0
```

Measured on an R9700:
- **KV:** 4 x 131,072-token sessions take 5.62 GiB at i8 and 11.20 GiB at bf16.
- **VQA-RAD with the vision tower in VRAM:** p50 latency 2.6 s, 18.5 tok/s per request at C4.

Two cards without peer-to-peer gave lower aggregate throughput than one card (TP1) in our tests, so serve one model per card.

## How they were made

1. **Pad** the checkpoint: experts 704 -> 768 and dense FF 2112 -> 2176, zero-filled, with an element-exact verify. Radiance's rotated encodings need whole 128-column blocks.
2. **Calibrate** on a bf16 Radiance container across two R9700s (TP2), as 2 x 15-layer slices.
   - Corpus: about 210K tokens, 70% Wikipedia (wikitext-103) and 30% PubMed abstracts (PubMedQA pqa_artificial).
   - It is disjoint from every eval set.
3. **Convert** with `rad-convert`:
   - routed experts: GPTQ trellis codes u4 / u5 / u6 with fwht128;
   - trunk: rotated int8;
   - 668 small tensors kept in bf16.

The recipes are in `recipes/`.

## Notes and limits

- **Not a medical device.** These are research quantisations of a research model. Follow the Health AI Developer Foundations terms and Google's MedGemma model card, including its intended-use and limitation sections.
- **Behaviour seen in testing:** asked about a PA chest film, the model once described the heart as on "the left side of the image". Do not rely on it for laterality.
- **No drafter** (speculative decoding) is bundled.
