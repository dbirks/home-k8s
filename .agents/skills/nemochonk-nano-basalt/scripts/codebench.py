"""Coding-workflow decode speed: how the drafter does on different kinds of coding output.

usage: codebench.py BASE [concurrency ...]   (env MODEL, default mistral-5-nano-95b-a7b; REASONING, default low)
Each task is streamed; decode tok/s = completion tokens / (last token - first token). Prints one row per
task kind per concurrency level, plus the mean, and appends JSON lines to $OUT (default /tmp/codebench.jsonl; env TAG labels them).
"""
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time
import urllib.request

BASE = sys.argv[1]
LEVELS = [int(x) for x in sys.argv[2:]] or [1, 4]
MODEL = os.environ.get("MODEL", "mistral-5-nano-95b-a7b")
EFFORT = os.environ.get("REASONING", "low")
TAG = os.environ.get("TAG", "")

HERE = pathlib.Path(__file__).parent
# A real ~250-line source file to edit: the Collective sweep script (copy-heavy edits favour drafting).
SRC = pathlib.Path(
    "/home/david/dev/home-k8s/.agents/skills/pennyroyal-flashnext/scripts/conc_sweep.py"
).read_text()[:12000]

BUGGY = '''def top_k_frequent(words, k):
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    items = sorted(counts.items(), key=lambda kv: kv[1])
    return [w for w, _ in items[:k]]

def chunk(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs) - n, n)]

def parse_kv(line):
    out = {}
    for part in line.split(";"):
        k, v = part.split("=")
        out[k.strip()] = v.strip()
    return out
'''

TASKS = {
    "new-module": "Write a complete, production-quality Python module `ratelimit.py` implementing a thread-safe "
    "token-bucket rate limiter class and an asyncio variant, with type hints, docstrings, and a pytest test file "
    "after it. Output only code blocks.",
    "edit-file": "Here is a Python script. Add a `--json-only` flag that suppresses the table output and prints "
    "only the JSON results, and add type hints to every function. Return the COMPLETE modified file in one code "
    "block, unchanged lines included.\n\n```python\n" + SRC + "\n```",
    "bugfix": "These functions have bugs (top_k_frequent should return the k most frequent, ties broken "
    "alphabetically; chunk must not drop the tail; parse_kv must ignore empty parts and allow '=' in values). "
    "Return the fixed file in one code block, then a short list of what you changed.\n\n```python\n" + BUGGY + "```",
    "explain": "Explain, in about 400 words for a senior engineer, how a Kubernetes Deployment with strategy "
    "Recreate differs from RollingUpdate when the pod holds a whole GPU, and what can go wrong in each.",
    "json-plan": "Produce a JSON object (no prose) describing a migration plan to move 12 microservices from "
    "docker-compose to Kubernetes: for each service give name, kind (Deployment/StatefulSet/CronJob), replicas, "
    "ports, env var names, volumes, probes, and dependencies. Invent plausible services.",
}


if os.environ.get("ONLY"):
    TASKS = {k: v for k, v in TASKS.items() if k in os.environ["ONLY"].split(",")}


def run(task, prompt):
    body = {
        "model": MODEL,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 6000,
        "temperature": 0,
        "reasoning_effort": EFFORT,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.time()
    first = last = None
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.time()
                    first = first or now
                    last = now
    toks = (usage or {}).get("completion_tokens", 0)
    dec = toks / (last - first) if first and last and last > first else 0.0
    return {"task": task, "ttft": (first or t0) - t0, "tokens": toks, "decode_tps": dec,
            "prompt_tokens": (usage or {}).get("prompt_tokens", 0)}


def main():
    out = open(os.environ.get("OUT", "/tmp/codebench.jsonl"), "a")   # keep results out of the repo
    for c in LEVELS:
        jobs = [(t, p) for t, p in TASKS.items()] * c  # every task at this concurrency, c copies of each
        jobs.sort(key=lambda x: list(TASKS).index(x[0]))
        res = []
        t0 = time.time()
        with cf.ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda tp: run(*tp), jobs))
        wall = time.time() - t0
        print(f"-- C{c} {TAG} (wall {wall:.0f}s, aggregate {sum(r['tokens'] for r in res) / wall:.1f} tok/s)")
        for t in TASKS:
            rs = [r for r in res if r["task"] == t]
            tps = sum(r["decode_tps"] for r in rs) / len(rs)
            print(f"   {t:11s} {tps:7.1f} tok/s/req  {sum(r['tokens'] for r in rs) // len(rs):5d} tok"
                  f"  ttft {sum(r['ttft'] for r in rs) / len(rs):5.1f}s")
            out.write(json.dumps({"tag": TAG, "c": c, "task": t, "tps": tps}) + "\n")
        print(f"   {'MEAN':11s} {sum(r['decode_tps'] for r in res) / len(res):7.1f} tok/s/req")
    out.close()


main()
