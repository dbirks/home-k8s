#!/usr/bin/env python3
"""Concurrency sweep for an OpenAI-compatible chat endpoint (stdlib only, Python 3.11+).

Fires C simultaneous streaming requests (unique prompts, so no prefix-cache hits), each with
a fixed max_tokens and ignore_eos so every request decodes the same length, and reports per C:
  aggregate output tok/s  = total output tokens / wall time of the whole wave
  per-request decode tok/s (TTFT excluded): p50 and p10 (the slow tail)
  TTFT p50 / p95 (includes queueing when C exceeds the engine's real slot count)

usage:
  kubectl --context admin@home port-forward svc/pennyroyal-flashnext 18200:8001 &
  python3 conc_sweep.py --base http://127.0.0.1:18200 --levels 1,2,4,6,8,12 \
      --prompt-tokens 2000 --max-tokens 512 --label base-6x24 --out sweep-base.json
  python3 conc_sweep.py --compare sweep-base.json sweep-new.json

Live traffic on the engine skews results; check /metrics num_running_reqs before a run.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request
import uuid

WORDS = ("kernel scheduler buffer tensor latency module request cache packet thread "
         "vector index gradient router shard replica socket cluster ledger pipeline").split()


def make_prompt(n_tokens: int, rng: random.Random) -> str:
    # ~1 token per short word; a unique nonce up front defeats prefix caching
    body = " ".join(rng.choice(WORDS) for _ in range(n_tokens))
    return (f"[{uuid.uuid4().hex}] Here are some notes:\n{body}\n\n"
            "Write a long, detailed technical essay about distributed caching. Do not stop early.")


def one_request(base, model, prompt, max_tokens, out, idx):
    payload = {
        "model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
        "ignore_eos": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; chunks = 0; usage_tokens = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage_tokens = ev["usage"].get("completion_tokens")
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks += 1
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:200]
    t1 = time.perf_counter()
    toks = usage_tokens or chunks
    dec = (toks - 1) / (t1 - t0 - ttft) if ttft and toks > 1 and (t1 - t0 - ttft) > 0 else None
    out[idx] = {"ttft": ttft, "tokens": toks, "decode_tps": dec, "total_s": t1 - t0, "err": err}


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def wave(base, model, c, prompt_tokens, max_tokens, rng):
    out = [None] * c
    prompts = [make_prompt(prompt_tokens, rng) for _ in range(c)]
    ths = [threading.Thread(target=one_request, args=(base, model, prompts[i], max_tokens, out, i))
           for i in range(c)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    ok = [o for o in out if not o["err"]]
    return {
        "c": c, "wall_s": round(wall, 2), "ok": len(ok), "errors": [o["err"] for o in out if o["err"]],
        "agg_tps": round(sum(o["tokens"] for o in ok) / wall, 1),
        "dec_p50": round(pct([o["decode_tps"] for o in ok], 50) or 0, 1),
        "dec_p10": round(pct([o["decode_tps"] for o in ok], 10) or 0, 1),
        "ttft_p50": round(pct([o["ttft"] for o in ok], 50) or 0, 2),
        "ttft_p95": round(pct([o["ttft"] for o in ok], 95) or 0, 2),
    }


def show(rows, label):
    print(f"\n== {label}")
    print(f"{'C':>3} {'agg t/s':>8} {'dec p50':>8} {'dec p10':>8} {'TTFT p50':>9} {'TTFT p95':>9} {'wall s':>7} ok")
    for r in rows:
        print(f"{r['c']:>3} {r['agg_tps']:>8} {r['dec_p50']:>8} {r['dec_p10']:>8} "
              f"{r['ttft_p50']:>9} {r['ttft_p95']:>9} {r['wall_s']:>7} {r['ok']}/{r['c']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18200")
    ap.add_argument("--model", default="pennyroyal")
    ap.add_argument("--levels", default="1,2,4,6,8,12")
    ap.add_argument("--prompt-tokens", type=int, default=2000)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=1, help="waves per level; best-of is not taken, all kept")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        for f in a.compare:
            d = json.load(open(f))
            show(d["rows"], d["label"])
        return
    rng = random.Random(42)
    rows = []
    for c in [int(x) for x in a.levels.split(",")]:
        for _ in range(a.repeats):
            r = wave(a.base, a.model, c, a.prompt_tokens, a.max_tokens, rng)
            rows.append(r)
            show([r], f"{a.label} C{c}")
    show(rows, a.label)
    if a.out:
        json.dump({"label": a.label, "args": vars(a), "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
