#!/usr/bin/env python3
"""Glimmer A/B harness (issue #200). Stdlib only. Talks to an OpenAI-compatible engine directly (port-forward).

  glimmer_eval.py code  BASE --conc 1,2,4 --tasks-per-slot 3 --pad 0,2000,8000 --out DIR [--effort low]
  glimmer_eval.py long  BASE --sizes 8000,32000,64000,128000 --out DIR
  glimmer_eval.py smoke BASE --out DIR

code:  executable coding tasks (spec -> function, bugfix, parser, JSON). The model's last ```python block is run against
       hidden asserts in a fresh `python3 -I` with a 15 s timeout. Each request can carry "repository context" padding
       (real stdlib source, offset seeded per task+rep so nothing hits the prefix cache across requests). C client
       workers keep C requests in flight. Per cell: pass rate, successful tasks/min, aggregate output tok/s, per-stream
       tok/s, p50/p95 TTFT and end-to-end, and the engine's /stats deltas (draft acceptance, preemptions, kv peak).
long:  code-retrieval in long context: a unique function hidden at 3 depths inside real source; cold TTFT/prefill tok/s,
       then a warm second question on the same context (prefix reuse).
smoke: stream + non-stream, reasoning levels, tool call, image, error handling.
Production sampling (engine defaults temp 1 / top_p .95 / top_k 64) is used: no sampling fields are sent.
Every request has a hard client timeout; a hung request counts as a failure, it never blocks the run.
"""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

MODEL = os.environ.get("MODEL", "muse-glimmer-1-5-30b")
REQ_TIMEOUT = float(os.environ.get("REQ_TIMEOUT", "300"))

# ---------------------------------------------------------------------------------------------------------------
# coding tasks: prompt + hidden tests (asserts). Mix of easy generation, reasoning-heavy and bugfix.
TASKS = [
    {"id": "merge_intervals", "prompt": "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] "
     "pairs (ints, start <= end, any order) and returns the merged list sorted by start. Touching intervals like [1,2] and "
     "[2,3] merge. Do not mutate the input.",
     "tests": "a=[[5,6],[1,3],[2,4]]\nassert merge_intervals(a)==[[1,4],[5,6]]\nassert a==[[5,6],[1,3],[2,4]]\n"
              "assert merge_intervals([])==[]\nassert merge_intervals([[1,2],[2,3]])==[[1,3]]\n"
              "assert merge_intervals([[1,10],[2,3],[4,5]])==[[1,10]]\nassert merge_intervals([[3,3]])==[[3,3]]\n"},
    {"id": "toposort", "prompt": "Write `toposort(deps)` where deps is a dict mapping a node to a list of nodes it depends on "
     "(nodes may appear only as dependencies). Return a list where every dependency comes before its dependents; among "
     "nodes that are ready at the same time, pick the alphabetically smallest first. Raise ValueError if there is a cycle.",
     "tests": "assert toposort({'b':['a'],'c':['a','b']})==['a','b','c']\nassert toposort({'z':[],'y':[]})==['y','z']\n"
              "assert toposort({'app':['lib','util'],'lib':['util']})==['util','lib','app']\n"
              "try:\n    toposort({'a':['b'],'b':['a']})\n    assert False\nexcept ValueError:\n    pass\n"
              "assert toposort({})==[]\nassert toposort({'d':['c'],'b':[],'c':['a','b']})==['a','b','c','d']\n"},
    {"id": "roman", "prompt": "Write `roman_to_int(s)` that converts a Roman numeral (I V X L C D M, values 1..3999) to an "
     "int and raises ValueError for anything that is not a valid canonical numeral (e.g. 'IIII', 'VX', 'IC', '', 'MMMM', "
     "lowercase).",
     "tests": "assert roman_to_int('MCMXCIV')==1994\nassert roman_to_int('III')==3\nassert roman_to_int('XLII')==42\n"
              "assert roman_to_int('MMMCMXCIX')==3999\n"
              "for bad in ['IIII','VX','IC','','MMMM','xiv','IL','VV','XXXX','CDC']:\n"
              "    try:\n        roman_to_int(bad)\n        assert False, bad\n    except ValueError:\n        pass\n"},
    {"id": "bucket", "prompt": "Write a class `TokenBucket(rate, capacity, clock)` where `clock` is a zero-argument callable "
     "returning the current time in seconds (float). The bucket starts full. `allow(n=1)` refills at `rate` tokens per "
     "second (never above capacity), then returns True and removes n tokens if at least n are available, else returns "
     "False and removes nothing.",
     "tests": "t=[0.0]\nb=TokenBucket(2,4,lambda:t[0])\nassert all(b.allow() for _ in range(4))\nassert not b.allow()\n"
              "t[0]=0.5\nassert b.allow()\nassert not b.allow()\nt[0]=10\nassert b.allow(4)\nassert not b.allow()\n"
              "t[0]=11\nassert not b.allow(3)\nassert b.allow(2)\n"},
    {"id": "bsearch_fix", "prompt": "This function should return the index of the first element >= x in a sorted list "
     "(len(a) if none), but it has bugs. Return the fixed function, same name and signature.\n\n```python\n"
     "def lower_bound(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n"
     "        if a[mid] <= x:\n            lo = mid\n        else:\n            hi = mid - 1\n    return lo\n```",
     "tests": "import bisect, random\nrandom.seed(1)\nfor _ in range(300):\n    a=sorted(random.randint(0,20) for _ in range(random.randint(0,12)))\n"
              "    x=random.randint(-2,22)\n    assert lower_bound(a,x)==bisect.bisect_left(a,x),(a,x)\n"},
    {"id": "expr", "prompt": "Write `evaluate(expr)` that evaluates an arithmetic expression string with non-negative integers, "
     "+ - * /, unary minus, parentheses and spaces. `/` is integer division truncating toward zero. Do not use eval, exec "
     "or ast. Raise ValueError on malformed input.",
     "tests": "assert evaluate('1 + 2 * 3')==7\nassert evaluate('(1+2)*3')==9\nassert evaluate('7/2')==3\n"
              "assert evaluate('-7/2')==-3\nassert evaluate('2*(3+4)-5')==9\nassert evaluate('--3')==3\nassert evaluate(' 10 ')==10\n"
              "assert evaluate('2-3-4')==-5\nassert evaluate('100/10/5')==2\n"
              "for bad in ['1+','(2','2)','','3 4','*2']:\n    try:\n        evaluate(bad)\n        assert False, bad\n"
              "    except ValueError:\n        pass\n"},
    {"id": "lru_ttl", "prompt": "Write a class `TTLCache(capacity, ttl, clock)`: `get(key)` returns the value or None if missing "
     "or expired (an entry expires when clock() - time_set >= ttl); `put(key, value)` inserts/updates and marks the key "
     "most recently used; get of a live key also marks it most recently used. When inserting a NEW key into a full cache, "
     "first drop all expired entries, then if still full evict the least recently used. `__len__` returns the number of "
     "live (unexpired) entries.",
     "tests": "t=[0]\nc=TTLCache(2,10,lambda:t[0])\nc.put('a',1);c.put('b',2)\nassert c.get('a')==1\nc.put('c',3)\n"
              "assert c.get('b') is None and c.get('a')==1 and c.get('c')==3\nt[0]=10\nassert c.get('a') is None\n"
              "assert len(c)==0\nc.put('d',4);t[0]=15;c.put('e',5)\nassert len(c)==2\nt[0]=20\nassert c.get('d') is None and c.get('e')==5\n"
              "c.put('e',6)\nassert c.get('e')==6\n"},
    {"id": "dict_diff", "prompt": "Write `dict_diff(a, b)` for nested dicts: return a list of (path, kind, old, new) tuples "
     "sorted by path, where path is a dot-joined key string, kind is 'added', 'removed' or 'changed'. Recurse only when "
     "both values are dicts; for added/removed use None for the missing side.",
     "tests": "a={'x':1,'y':{'z':2,'w':3},'k':[1]}\nb={'x':1,'y':{'z':5},'k':[1,2],'n':{'m':1}}\n"
              "assert dict_diff(a,b)==[('k','changed',[1],[1,2]),('n','added',None,{'m':1}),('y.w','removed',3,None),('y.z','changed',2,5)]\n"
              "assert dict_diff({},{})==[]\nassert dict_diff({'a':{'b':1}},{'a':2})==[('a','changed',{'b':1},2)]\n"},
    {"id": "json_plan", "prompt": "Write `parse_semver_constraints(s)` that parses a comma-separated list of version constraints "
     "like '>=1.2.0, <2.0.0, !=1.5.3' and returns a list of dicts {'op': op, 'version': (major, minor, patch)} in input order. "
     "Allowed ops: >= <= > < == !=. A bare version means ==. Missing minor/patch default to 0 ('>=1' -> (1,0,0)). Raise "
     "ValueError for anything else.",
     "tests": "assert parse_semver_constraints('>=1.2.0, <2.0.0, !=1.5.3')==[{'op':'>=','version':(1,2,0)},{'op':'<','version':(2,0,0)},{'op':'!=','version':(1,5,3)}]\n"
              "assert parse_semver_constraints('1.4')==[{'op':'==','version':(1,4,0)}]\nassert parse_semver_constraints('>3')==[{'op':'>','version':(3,0,0)}]\n"
              "for bad in ['=>1.0','1.2.3.4','~1.0','','>=a.b','>=1.0,']:\n    try:\n        parse_semver_constraints(bad)\n        assert False, bad\n"
              "    except ValueError:\n        pass\n"},
    {"id": "wrap", "prompt": "Write `wrap(text, width)` that word-wraps text into a list of lines no longer than width, "
     "breaking only at spaces; collapse runs of whitespace (including newlines) to single spaces; a single word longer than "
     "width is split into chunks of exactly width characters (last chunk may be shorter). Empty or all-space text returns [].",
     "tests": "assert wrap('the quick brown fox',10)==['the quick','brown fox']\nassert wrap('  a   b\\n c ',3)==['a b','c']\n"
              "assert wrap('abcdefghij',4)==['abcd','efgh','ij']\nassert wrap('',5)==[]\nassert wrap('hi abcdefgh x',4)==['hi','abcd','efgh','x']\n"},
]

SYSTEM = ("You are an expert Python engineer. Answer with ONE ```python code block containing the complete solution "
          "(imports included, no example usage, no tests). Keep any explanation to one short sentence.")


def stdlib_corpus():
    """Real public source to use as repository context: the running Python's own stdlib .py files."""
    lib = sysconfig.get_paths()["stdlib"]
    files = []
    for root, _, names in os.walk(lib):
        if "test" in root or "idlelib" in root or "site-packages" in root:
            continue
        for n in sorted(names):
            if n.endswith(".py"):
                files.append(os.path.join(root, n))
    files.sort()
    text = []
    for p in files[:400]:
        try:
            text.append(f"# ===== file: {os.path.relpath(p, lib)} =====\n" + open(p, encoding="utf-8").read())
        except (UnicodeDecodeError, OSError):
            pass
    return "\n".join(text)


CORPUS = None


def padding(tokens, seed):
    """~tokens of real source at a seeded offset (4 chars ~ 1 token for code)."""
    global CORPUS
    if tokens <= 0:
        return ""
    if CORPUS is None:
        CORPUS = stdlib_corpus()
    n = tokens * 4
    off = random.Random(seed).randrange(0, max(1, len(CORPUS) - n))
    return CORPUS[off:off + n]


def padding_exact(base, tokens, seed):
    """Padding sized to `tokens` with the engine's /tokenize (token density varies along the corpus)."""
    global CORPUS
    if CORPUS is None:
        CORPUS = stdlib_corpus()
    off = random.Random(seed).randrange(0, len(CORPUS) // 3)
    n = tokens * 3
    for _ in range(4):
        txt = CORPUS[off:off + n]
        body = json.dumps({"model": MODEL, "prompt": txt}).encode()
        cnt = json.load(urllib.request.urlopen(urllib.request.Request(base + "/tokenize", body,
                                                                      {"Content-Type": "application/json"}), timeout=120))["count"]
        if abs(cnt - tokens) <= tokens * 0.01:
            break
        n = int(n * tokens / max(cnt, 1))
    return CORPUS[off:off + n]


# ---------------------------------------------------------------------------------------------------------------
def stream_chat(base, messages, max_tokens, effort=None, extra=None, timeout=REQ_TIMEOUT):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
    body.update(extra or {})
    t0 = time.time()
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first, content, reasoning, usage, finish, chunks = None, [], [], None, None, 0
    tool_calls = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if time.time() - t0 > timeout:
                raise TimeoutError("request exceeded client timeout")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece or d.get("tool_calls"):
                    chunks += 1
                    if first is None:
                        first = time.time() - t0
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or d.get("reasoning") or "")
                for tc in d.get("tool_calls") or []:
                    slot = tool_calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    wall = time.time() - t0
    out_tok = (usage or {}).get("completion_tokens") or chunks
    return {"ttft": first if first is not None else wall, "wall": wall, "content": "".join(content),
            "reasoning": "".join(reasoning), "out_tok": out_tok, "prompt_tok": (usage or {}).get("prompt_tokens"),
            "finish": finish, "tool_calls": [tool_calls[k] for k in sorted(tool_calls)]}


def get_stats(base):
    try:
        return json.load(urllib.request.urlopen(base + "/stats", timeout=10))
    except Exception:  # noqa: BLE001
        return {}


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        withdef = [b for b in blocks if "def " in b or "class " in b]
        return (withdef or blocks)[-1]
    return text


def run_tests(code, tests):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code + "\n\n" + tests + "\nprint('ALLPASS')\n")
        try:
            r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=15, cwd=d)
            return "ALLPASS" in r.stdout, (r.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "test timeout"


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def stats_delta(s0, s1):
    def dp(s):
        pos = s.get("draft_positions") or []
        return (pos[0]["reached"] if pos else 0), sum(x["accepted"] for x in pos)
    r0, a0 = dp(s0)
    r1, a1 = dp(s1)
    return {"verify_steps": r1 - r0, "accepted_tokens": a1 - a0,
            "accepted_per_verify": (a1 - a0) / (r1 - r0) if r1 > r0 else None,
            "preemptions": (s1.get("preemptions") or 0) - (s0.get("preemptions") or 0),
            "requests": (s1.get("total_requests") or 0) - (s0.get("total_requests") or 0)}


class KVWatch(threading.Thread):
    def __init__(self, base):
        super().__init__(daemon=True)
        self.base, self.stop, self.peak, self.waiting_peak, self.running_peak = base, threading.Event(), 0, 0, 0

    def run(self):
        while not self.stop.is_set():
            s = get_stats(self.base)
            self.peak = max(self.peak, s.get("kv_tokens_used") or 0)
            self.waiting_peak = max(self.waiting_peak, s.get("waiting") or 0)
            self.running_peak = max(self.running_peak, s.get("running") or 0)
            self.stop.wait(1.0)


def cmd_code(a):
    os.makedirs(a.out, exist_ok=True)
    pads = [int(x) for x in a.pad.split(",")]
    results = {}
    # warm-up (not measured)
    try:
        stream_chat(a.base, [{"role": "user", "content": "Say ok."}], 16, a.effort, timeout=120)
    except Exception as e:  # noqa: BLE001
        print("warm-up failed:", e)
    for conc in [int(x) for x in a.conc.split(",")]:
        jobs = []
        n = conc * a.tasks_per_slot
        for i in range(n):
            t = TASKS[i % len(TASKS)]
            pad = pads[i % len(pads)]
            seed = f"{t['id']}|{i}|{conc}|{a.seed}"
            jobs.append((t, pad, int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)))
        s0 = get_stats(a.base)
        watch = KVWatch(a.base)
        watch.start()
        t_start = time.time()

        def one(job):
            t, pad, seed = job
            ctx = padding(pad, seed)
            user = (f"Repository context (for reference only):\n```python\n{ctx}\n```\n\n" if ctx else "") + t["prompt"]
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            try:
                r = stream_chat(a.base, msgs, a.max_tokens, a.effort)
            except Exception as e:  # noqa: BLE001
                return {"task": t["id"], "pad": pad, "ok": False, "error": str(e)[:200]}
            passed, err = run_tests(extract_code(r["content"]), t["tests"])
            decode = r["wall"] - r["ttft"]
            return {"task": t["id"], "pad": pad, "ok": True, "passed": passed, "err": "" if passed else err,
                    "ttft": r["ttft"], "wall": r["wall"], "out_tok": r["out_tok"], "prompt_tok": r["prompt_tok"],
                    "finish": r["finish"], "tok_s": r["out_tok"] / decode if decode > 0 else None}

        with cf.ThreadPoolExecutor(conc) as ex:
            rows = list(ex.map(one, jobs))
        elapsed = time.time() - t_start
        watch.stop.set()
        s1 = get_stats(a.base)
        okrows = [r for r in rows if r.get("ok")]
        passed = [r for r in okrows if r["passed"]]
        cell = {
            "conc": conc, "n": len(rows), "errors": len(rows) - len(okrows), "passed": len(passed),
            "pass_rate": len(passed) / len(rows), "elapsed_s": elapsed,
            "tasks_per_min_ok": len(passed) / elapsed * 60,
            "agg_out_tok_s": sum(r["out_tok"] for r in okrows) / elapsed,
            "per_stream_tok_s_p50": pct([r["tok_s"] for r in okrows if r["tok_s"]], 0.5),
            "ttft_p50": pct([r["ttft"] for r in okrows], 0.5), "ttft_p95": pct([r["ttft"] for r in okrows], 0.95),
            "e2e_p50": pct([r["wall"] for r in okrows], 0.5), "e2e_p95": pct([r["wall"] for r in okrows], 0.95),
            "out_tok_mean": statistics.mean([r["out_tok"] for r in okrows]) if okrows else None,
            "finish_length": sum(1 for r in okrows if r["finish"] == "length"),
            "kv_tokens_peak": watch.peak, "running_peak": watch.running_peak, "waiting_peak": watch.waiting_peak,
            **stats_delta(s0, s1),
        }
        results[conc] = {"cell": cell, "rows": rows}
        print(f"C{conc:<2} n={cell['n']:<3} pass {cell['passed']}/{cell['n']} err {cell['errors']}  "
              f"ok-tasks/min {cell['tasks_per_min_ok']:.1f}  agg {cell['agg_out_tok_s']:.0f} tok/s  "
              f"stream p50 {cell['per_stream_tok_s_p50'] or 0:.0f} tok/s  ttft p50/p95 {cell['ttft_p50'] or 0:.2f}/{cell['ttft_p95'] or 0:.2f}s  "
              f"e2e p50/p95 {cell['e2e_p50'] or 0:.1f}/{cell['e2e_p95'] or 0:.1f}s  acc/verify {cell['accepted_per_verify'] or 0:.2f}  "
              f"kv peak {cell['kv_tokens_peak']}  run/wait peak {cell['running_peak']}/{cell['waiting_peak']}  "
              f"preempt {cell['preemptions']}  len-cut {cell['finish_length']}", flush=True)
    json.dump({"args": vars(a), "model": MODEL, "results": results}, open(os.path.join(a.out, "code.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------------
def cmd_long(a):
    os.makedirs(a.out, exist_ok=True)
    out = []
    for size in [int(x) for x in a.sizes.split(",")]:
        rnd = random.Random(size)
        names = [f"_resolve_{rnd.choice(['quota', 'lease', 'shard', 'ticket'])}_{rnd.randrange(1000, 9999)}" for _ in range(3)]
        consts = [rnd.randrange(100000, 999999) for _ in range(3)]
        ctx = padding(size, f"long|{size}")
        third = len(ctx) // 4
        pieces = [ctx[:third], ctx[third:2 * third], ctx[2 * third:3 * third], ctx[3 * third:]]
        body = pieces[0]
        for k in range(3):
            body += f"\n\ndef {names[k]}(request):\n    \"\"\"Internal helper.\"\"\"\n    return request.get('id', 0) ^ {consts[k]}\n\n" + pieces[k + 1]
        q1 = (f"In the repository above, three functions are named {names[0]}, {names[1]} and {names[2]}. "
              "For each, give the integer constant it XORs with, as lines NAME=CONSTANT, nothing else.")
        q2 = f"In the same repository, which file header (the '# ===== file: ... =====' line) comes right before the definition of {names[1]}? Answer with the path only."
        msgs = [{"role": "user", "content": f"```python\n{body}\n```\n\n{q1}"}]
        row = {"size": size}
        try:
            r = stream_chat(a.base, msgs, 300, "low", timeout=1800)
            hits = sum(str(c) in r["content"] for c in consts)
            row.update(cold_ttft=r["ttft"], prompt_tok=r["prompt_tok"], hits=hits,
                       prefill_tok_s=(r["prompt_tok"] or 0) / r["ttft"] if r["ttft"] else None)
            msgs2 = msgs + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": q2}]
            r2 = stream_chat(a.base, msgs2, 200, "low", timeout=1800)
            hdrs = re.findall(r"# ===== file: (.*?) =====", body[:body.index(f"def {names[1]}")])
            row.update(warm_ttft=r2["ttft"], warm_answer_ok=bool(hdrs) and hdrs[-1] in r2["content"])
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[:200]
        out.append(row)
        print(json.dumps(row), flush=True)
    json.dump(out, open(os.path.join(a.out, "long.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------------
def tiny_png():
    """64x64 PNG: left half red, right half blue."""
    w = h = 64
    rows = b"".join(b"\x00" + b"".join(b"\xff\x00\x00" if x < 32 else b"\x00\x00\xff" for x in range(w)) for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def cmd_smoke(a):
    os.makedirs(a.out, exist_ok=True)
    res = []

    def check(name, fn):
        try:
            ok, info = fn()
        except Exception as e:  # noqa: BLE001
            ok, info = False, str(e)[:200]
        res.append({"check": name, "ok": ok, "info": info})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)

    def nonstream():
        body = {"model": MODEL, "messages": [{"role": "user", "content": "What is 12*12? Number only."}], "max_tokens": 400}
        r = json.load(urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=120))
        c = r["choices"][0]["message"].get("content") or ""
        return "144" in c, c[:60]
    check("non-stream chat", nonstream)
    for eff in ["low", "medium", "high", "xhigh", "max"]:
        check(f"stream effort {eff}", lambda e=eff: (lambda r: ("391" in r["content"], f"{r['out_tok']} tok, finish {r['finish']}"))(
            stream_chat(a.base, [{"role": "user", "content": "What is 17*23? Answer with the number only."}], 4000, e, timeout=300)))
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                              "required": ["city"]}}}]

    def tool():
        r = stream_chat(a.base, [{"role": "user", "content": "What's the weather in Oslo? Use the tool."}], 800, "low",
                        {"tools": tools}, timeout=120)
        tc = r["tool_calls"]
        ok = r["finish"] == "tool_calls" and len(tc) == 1 and tc[0]["name"] == "get_weather" and \
            json.loads(tc[0]["arguments"]).get("city", "").lower() == "oslo"
        return ok, f"finish {r['finish']} calls {tc}"
    check("tool call", tool)

    def tool_followup():
        # Tool result turn: the model must answer from it and stop, not repeat the call (the QAT pack's <|eot|> fix).
        msgs = [{"role": "user", "content": "What's the weather in Oslo? Use the tool."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": -7, \"sky\": \"snow\"}"}]
        r = stream_chat(a.base, msgs, 800, "low", {"tools": tools}, timeout=120)
        c = r["content"].lower()
        ok = r["finish"] == "stop" and not r["tool_calls"] and ("-7" in c or "7" in c) and "snow" in c
        return ok, f"finish {r['finish']} calls {len(r['tool_calls'])} {r['content'][:70]!r}"
    for i in range(3):
        check(f"tool follow-up {i + 1}", tool_followup)

    def image():
        url = "data:image/png;base64," + base64.b64encode(tiny_png()).decode()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "What two colors are in this image, left then right? Two words."},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
        r = stream_chat(a.base, msgs, 600, "low", timeout=120)
        c = r["content"].lower()
        return "red" in c and "blue" in c and c.find("red") < c.find("blue"), r["content"][:80]
    check("image", image)

    def bad_model():
        body = {"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]}
        try:
            urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                                          {"Content-Type": "application/json"}), timeout=30)
            return False, "200"
        except urllib.error.HTTPError as e:
            return 400 <= e.code < 500, str(e.code)
    check("bad model 4xx", bad_model)
    json.dump(res, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)


def cmd_pressure(a):
    """Phase 3: shared-pool behaviour. (1) one near-limit request + short coding requests at once; (2) a burst of
    big contexts whose sum exceeds the KV pool (expect queue/preempt, no errors); (3) cancelled streams free slots."""
    os.makedirs(a.out, exist_ok=True)
    res = {}
    s0 = get_stats(a.base)
    pool = s0.get("kv_tokens_total") or 0
    print(f"pool {pool} tokens, max_num_seqs {s0.get('max_num_seqs')}", flush=True)

    def short(i):
        t = TASKS[i % len(TASKS)]
        try:
            r = stream_chat(a.base, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}],
                            4000, "low", timeout=900)
            ok, _ = run_tests(extract_code(r["content"]), t["tests"])
            return {"ttft": r["ttft"], "wall": r["wall"], "passed": ok}
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)[:160]}

    def big(size, tag):
        ctx = padding_exact(a.base, size, f"pressure|{tag}|{size}")
        msgs = [{"role": "user", "content": f"```python\n{ctx}\n```\n\nName the first function defined above. One line."}]
        try:
            r = stream_chat(a.base, msgs, 100, "low", timeout=2400)
            return {"prompt_tok": r["prompt_tok"], "ttft": r["ttft"], "wall": r["wall"], "finish": r["finish"]}
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)[:160]}

    # (1) contention: one ~240K request, then short requests arriving while it prefills
    watch = KVWatch(a.base)
    watch.start()
    s1 = get_stats(a.base)
    with cf.ThreadPoolExecutor(1 + a.shorts) as ex:
        fb = ex.submit(big, 240000, "contention")
        time.sleep(5)
        fs = [ex.submit(short, i) for i in range(a.shorts)]
        shorts = [f.result() for f in fs]
        bigr = fb.result()
    watch.stop.set()
    s2 = get_stats(a.base)
    res["contention"] = {"big": bigr, "shorts": shorts, "kv_peak": watch.peak, **stats_delta(s1, s2)}
    st = [x for x in shorts if "error" not in x]
    print(f"(1) contention: big {bigr}  shorts ok {len(st)}/{len(shorts)} passed {sum(x['passed'] for x in st)} "
          f"ttft p50/max {pct([x['ttft'] for x in st], .5) or 0:.1f}/{max([x['ttft'] for x in st] or [0]):.1f}s  "
          f"kv peak {watch.peak}  preempt {res['contention']['preemptions']}", flush=True)

    # (2) burst over the pool: N big contexts at once, sum > pool
    watch = KVWatch(a.base)
    watch.start()
    s1 = get_stats(a.base)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.burst) as ex:
        bursts = list(ex.map(lambda i: big(a.burst_size, f"burst{i}"), range(a.burst)))
    watch.stop.set()
    s2 = get_stats(a.base)
    res["burst"] = {"rows": bursts, "elapsed": time.time() - t0, "kv_peak": watch.peak, "running_peak": watch.running_peak,
                    "waiting_peak": watch.waiting_peak, **stats_delta(s1, s2)}
    ok = [x for x in bursts if "error" not in x]
    print(f"(2) burst {a.burst} x ~{a.burst_size} (sum tokens {sum(x.get('prompt_tok') or 0 for x in ok)} vs pool {pool}): "
          f"ok {len(ok)}/{a.burst} errors {[x['error'] for x in bursts if 'error' in x]}  elapsed {res['burst']['elapsed']:.0f}s  "
          f"kv peak {watch.peak} run/wait peak {watch.running_peak}/{watch.waiting_peak}  preempt {res['burst']['preemptions']}",
          flush=True)

    # (3) cancellation: start streams, drop them after the first chunk, the engine must drain to idle
    def cancel_one(i):
        body = {"model": MODEL, "messages": [{"role": "user", "content": "Write a 2000-word essay about rivers."}],
                "max_tokens": 4000, "stream": True}
        r = urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                                          {"Content-Type": "application/json"}), timeout=120)
        r.readline()
        r.close()
    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(cancel_one, range(6)))
    t0 = time.time()
    idle = None
    while time.time() - t0 < 60:
        s = get_stats(a.base)
        if (s.get("running") or 0) == 0 and (s.get("waiting") or 0) == 0:
            idle = time.time() - t0
            break
        time.sleep(1)
    after = short(0)
    res["cancel"] = {"idle_after_s": idle, "next_request": after}
    print(f"(3) cancel 6 streams: engine idle after {idle}s; next request {after}", flush=True)
    json.dump(res, open(os.path.join(a.out, "pressure.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("code")
    c.add_argument("base")
    c.add_argument("--conc", default="1,2")
    c.add_argument("--tasks-per-slot", type=int, default=3)
    c.add_argument("--pad", default="0,2000,8000")
    c.add_argument("--effort", default="low")
    c.add_argument("--max-tokens", type=int, default=6000)
    c.add_argument("--seed", default="r1")
    c.add_argument("--out", required=True)
    lg = sp.add_parser("long")
    lg.add_argument("base")
    lg.add_argument("--sizes", default="8000,32000,64000,128000")
    lg.add_argument("--out", required=True)
    sm = sp.add_parser("smoke")
    sm.add_argument("base")
    sm.add_argument("--out", required=True)
    pr = sp.add_parser("pressure")
    pr.add_argument("base")
    pr.add_argument("--shorts", type=int, default=5)
    pr.add_argument("--burst", type=int, default=6)
    pr.add_argument("--burst-size", type=int, default=200000)  # prompt tokens each (sized with /tokenize)
    pr.add_argument("--out", required=True)
    a = ap.parse_args()
    {"code": cmd_code, "long": cmd_long, "smoke": cmd_smoke, "pressure": cmd_pressure}[a.cmd](a)


if __name__ == "__main__":
    main()
