---
name: glimmer-radiance-tuning
description: A/B harness and experiment method for Muse Glimmer 1.5 30B on Radiance on the bigly R9700 card 0 (issue 200) - executable coding tasks under concurrency with engine stats, long-context code retrieval up to the 262K boundary, coding-agent fixtures driven by pi, regression smoke, and how to roll a config experiment through GitOps. Use when benchmarking, tuning, upgrading or comparing quants for muse-glimmer-radiance.
---
# Glimmer on Radiance: A/B harness (issue #200)

Live engine: `apps/muse-glimmer-radiance.yaml` (ConfigMap `radiance.yaml` + Deployment), Collective prod block
`muse-glimmer` in `apps/llm-collective-contributor.yaml` (dev is out of scope).

## Access
```bash
# keep a port-forward alive for the whole session (it drops on pod restarts)
while true; do kubectl --context admin@home port-forward svc/muse-glimmer-radiance 18602:8000 >/dev/null 2>&1; sleep 2; done &
curl -s localhost:18602/stats | jq '{version,running,waiting,kv_tokens_used,kv_tokens_total,draft_accept,preemptions}'
curl -s localhost:18602/metrics   # vllm:* and radiance:* Prometheus series
```
Production traffic on this engine is light (tens of requests a day), so controlled test traffic is fine; check
`/stats` running/waiting before a run and note it.

## Scripts (`scripts/`, stdlib Python, run with `uv run --no-project python`)
- `glimmer_eval.py code BASE --conc 1,2,4,6,8 --tasks-per-slot 3 --pad 0,2000,8000,32000 --seed rN --out DIR`
  10 executable coding tasks (hidden asserts, `python -I`, 15 s), production sampling, `reasoning_effort: low`,
  per-request client timeout (`REQ_TIMEOUT`, 300 s). The pad values are NOT tokens: with this stdlib corpus they come
  out at roughly 0 / 3K / 13K / 53K prompt tokens (the code tokenizes denser than 4 chars/token). Use seeds r1..r3
  for the three reps; padding offsets are seeded per task+rep, so reps don't hit each other's prefix cache.
- `summarize.py LABEL DIR1 DIR2 DIR3 [--vs LABEL_B ...]`: median [min-max] table per concurrency.
- `glimmer_eval.py long BASE --sizes 8000,32000,64000,128000 --out DIR`: 3 unique functions hidden at 3 depths,
  cold TTFT / prefill tok/s / hits, then a warm follow-up (prefix reuse). `--sizes 225000` lands near the 262K
  boundary (token density varies along the corpus; 250000 overflows to a 400).
- `glimmer_eval.py smoke BASE --out DIR`: non-stream, effort low..max, tool call, image (red/blue PNG), bad model 4xx.
- `agent_suite.py OUTDIR --conc C --rounds R`: pi agents (`glimmer-direct` provider = localhost:18602) fix three
  fixtures: agentfix (nemochonk skill), `fixtures/ledger` (8 failing tests, multi-file), `fixtures/routecfg`
  (6 failing, larger parser). Solved = pytest green AND tests untouched. Hard timeout per job (900 s).
  The `glimmer-direct` provider lives in `~/.pi/agent/models.json` (back it up before editing).

## Experiment loop
1. One variable per experiment. Edit `apps/muse-glimmer-radiance.yaml`, bump the pod-template annotation
   `home-k8s/config-rev` (Radiance reads radiance.yaml only at start; the bump rolls the pod via Flux).
2. Commit, push, reconcile, wait for `lastAppliedRevision`, check the startup log (VRAM budget, kv pool, warnings)
   and `/stats` version. Re-arm the port-forward.
3. Run: smoke, code r1..r3, long (incl. boundary), agent suite. Summarize vs the control.
4. Post an `### Experiment E##` comment on #200 (template in the issue). Keep or revert via git.

## Baseline facts (E00, Radiance 2.10.0, 2026-12-28)
- KV pool 786,496 tokens (5.19 GiB i8), sized to exactly 3 x 262,144; 2.32 GiB VRAM reported "unusable".
- Prefill ~1,900-2,600 tok/s (slower as context grows); decode 130-195 tok/s single stream with DFlash2 at ~5
  accepted tokens per verify. Above 3 in flight, requests queue (max-num-seqs 3).
- Resizable BAR is off on bigly (Radiance warns kernel args stay in host memory, chained launches off): a BIOS fix
  the owner has noted for later.

## Gotchas learned
- **Pre-pull a new Radiance image before switching** (the Deployment is Recreate): on 2026-12-28 the 2.13.0 pull took
  ~15 min on bigly's link while a weights download ran, and Glimmer was down on our side the whole time. Pull it
  first with a throwaway Job on bigly that runs the new image with a trivial command, then switch.
- 2.13.0 startup report also flags **PCIe link 8.0 GT/s x4 of 32 GT/s x16** at the card's upstream port (0000:06:00.0),
  besides small BAR. Both are physical/BIOS items for the owner, not config.
- Weight downloads compete with benchmarks (bigly: 3.95 CPUs, one NIC). Never measure while a download Job runs.
- Pi runners for research/fixtures used Mistral 5 (PRO 6000), not Qwen4, so they don't load bigly's other card/CPUs.

## Results so far (E00-E13, 2026-12-28; full table in the #200 leaderboard comment)
- Live best: 2.14.0, max-num-seqs 6, max-num-batched-tokens 4096, num-speculative-tokens 15, **draft-verify: block**.
- Don't retry: checkpoint-interval 4096 (breaks warm prefix reuse past ~100K), spec depth 7, draft-min-accept 2.0,
  draft-max-lanes 4, CPU limit 4 (peak use 1.8 cores), max-num-seqs 8 (preemption, lower aggregate),
  prefill-interleave auto:0.5 (doubles per-stream speed but TTFT and agent throughput get worse; a chat-feel knob).
- Maternion QAT/QAD packs (U6 token embedding) do not load on museglimmer@0.1.0 (2.13.0 and 2.14.0), any
  embedding placement, spec on or off. The staged file on PVC muse-glimmer-radiance-qat-models is the one now
  named IQ5R-Conversion upstream. Retry when a release notes quantized-embedding support for museglimmer.
- `scripts/glimmer_eval.py pressure` sizes prompts with the engine's `/tokenize` (char estimates overflow 262K).
- Docker-pulling Radiance images on the workstation fills its small root disk: inspect images in-cluster instead.
