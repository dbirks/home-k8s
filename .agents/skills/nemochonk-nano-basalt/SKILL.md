---
name: nemochonk-nano-basalt
description: Operate NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview) on Basalt 0.9.0 on the RTX PRO 6000 as the Collective model mistral-5-nano-95b-a7b (issue 194) - downloading the 59 GB pack reliably, the swap with DeepSeek V4.1 Flash, flags and why (1M context, FP8 KV, MTP --spec), measured speeds, and a coding-speed and pi agent test kit. Use when operating, re-tuning, re-downloading or swapping this model, or benchmarking any Collective coding model the same way.
---

# NemoChonk Nano on Basalt (RTX PRO 6000)

- Engine: `apps/nemochonk-nano-basalt.yaml` (Basalt 0.9.0 knows it as `mistral5`). Pack PVC + download Job:
  `apps/nemochonk-nano-basalt-pack.yaml` (official `jesdga/Mistral-5-Nano-Basalt`, MXFP4 experts, 59.2 GB, sha256 checked).
- Collective alias `mistral-5-nano-95b-a7b` (renamed 2026-12-19 from nemochonk-nano: user's choice, Mistral's product name + params per the family-version-params convention; Mistral 5 Nano Preview IS NemoChonk-Nano-95B-A7B-Preview, same weights. The engine still serves it internally as `nemochonk-nano`, which the contributor's `model:` maps). Backend blocks in
  `apps/llm-collective-contributor.yaml` (prod 14) and `-dev.yaml` (dev 2), context 1048576, reasoning low..max, text+image.
- Whole card. It and `apps/deepseek41-1214-basalt.yaml` are never both at `replicas: 1`; swap them in ONE commit
  (replicas + the two contributor backend blocks; comment the parked one as PARKED with a date).
- Hermes default model and the pi `models.json` entry point at `mistral-5-nano-95b-a7b` (hermes-agent skill).

## Flags that matter
`--max-running 16 --kv fp8 --max-context 1048576 --vision dynamic`, `CUDA_DISABLE_CONTROL=true` (HAMi hook off, like every
Basalt pod). Loads in ~10 s from the PVC: all 512 experts/layer on the card (46 GiB), ~44 GB VRAM left for KV.
`--spec N` = MTP verify window (anchor + N-1 drafts, max 4, 0 = drafter off). **Leave it at the default 4.**

## Measured (2026-12-19, coding bench tok/s per request, C1 / C4)
| --spec | C1 | C4 (aggregate) | C16 aggregate |
|---|---|---|---|
| 4 (default) | 320 | 174 (642) | ~560-590 |
| 3 | 306 | 169 (633) | 588 |
| 2 | 266 | 158 (599) | 588 |
| 0 | 184 | 119 (450) | 548 |

Plain sweep at spec 4: C1 ~255, C8 78/500 agg, C16 46/560. Needles 5/5 at 104K, 416K and 813K tokens (813K prefill ~210 s).
2026-12-26, Basalt v0.11.0 at 350 W, same codebench: C1 293, C4 161 (630 agg), on a fresh pod. The 0.10.0 pod after 6 days of uptime, under live traffic, measured only C1 77, C4 74 (279 agg) just before the swap, so a long-running pod can slow down a lot; restart it before blaming the engine.
Quality 12/12, tool calls (plain, xml-in-args, parallel) OK. pi agent test 2/2 (19 s, 35 s). DeepSeek V4.1 Flash on the
same card: coding C1 130, C4 46 per request, agent test 2/2 (36 s, 28 s).

## Downloading big packs (the part that cost a day)
- `hf download` with hf_xet got OOM-killed at ~43/59 GB at both 3Gi and 8Gi limits, and its "resume" restarted from 0.
- hf's plain-HTTP fallback (`HF_HUB_DISABLE_XET=1`) refuses files this size; single-stream curl ran ~6 MB/s.
- What worked: the Job's inline Python 8-way ranged downloader (pwrite into a sparse `.part`, progress JSON sidecar so a
  restarted pod resumes per chunk), 1Gi memory. The home link tops out ~9 MB/s total, so 59 GB is ~2 h.
- Flux re-creates a deleted Job from whatever revision it last applied: wait until the GitRepository shows your commit
  before deleting a Job you changed.

## Test kit (scripts/)
- `codebench.py BASE [C ...]`: streams five coding tasks (new module, edit file, bugfix, explain, JSON plan), prints decode
  tok/s per task per concurrency. Env `MODEL`, `REASONING` (low), `TAG`, `OUT`.
- `needle.py BASE TOKENS MODEL`: 5 key/value needles in filler; env `NEEDLE_EFFORT` (default `none`).
- `agentrun.sh collective/david-birks/MODEL [thinking] [N]`: `pi -p` fixes a toy repo (`agentfix/`, 6 tests), then checks
  pytest and that the tests were not edited. Run it with the Collective live; pi needs the model in `~/.pi/agent/models.json`.
- Port-forward the Service (`kubectl port-forward svc/nemochonk-nano-basalt 18496:8000`) to bench the engine directly.
  General sweep: `.agents/skills/pennyroyal-flashnext/scripts/conc_sweep.py`.
- Wait for a rollout by ancestry, not equality: `git merge-base --is-ancestor $MYCOMMIT $FLUX_REVISION` (later commits land on top).
