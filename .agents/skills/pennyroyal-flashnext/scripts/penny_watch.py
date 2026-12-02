#!/usr/bin/env python3
"""Live load/speed tracker for Pennyroyal (any SGLang server with --enable-metrics). Stdlib only.

Samples /metrics every --interval seconds and prints one line per window:
  run / queue        sglang:num_running_reqs / num_queue_reqs (instant)
  gen t/s            generated tokens per second over the window (counter delta; real served throughput)
  per-req t/s        1 / mean inter-token latency over the window (what one user sees while decoding)
  ttft avg s         mean time-to-first-token of requests that started in the window (includes queueing)
  kv%                sglang:token_usage (KV pool fill), acc = speculative accept length
It owns a `kubectl port-forward svc/pennyroyal-flashnext` and restarts it when the pod rolls, so it can run
across a redeploy. Gaps (pod down) print "down".

usage: python3 penny_watch.py --interval 30 --log penny-live.log
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
import urllib.request

PAT = re.compile(r'^(sglang:[a-z_]+)\{([^}]*)\}\s+([-0-9.e+]+)$')


def scrape(url):
    m = {}
    with urllib.request.urlopen(url, timeout=5) as r:
        for line in r.read().decode().splitlines():
            g = PAT.match(line)
            if g:
                m[g.group(1)] = m.get(g.group(1), 0.0) + float(g.group(3))  # sum over label sets
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--port", type=int, default=18201)
    ap.add_argument("--svc", default="svc/pennyroyal-flashnext")
    ap.add_argument("--target-port", default="8001")
    ap.add_argument("--context", default="admin@home")
    ap.add_argument("--log")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/metrics"
    pf = None
    log = open(a.log, "a", buffering=1) if a.log else None

    def emit(s):
        print(s, flush=True)
        if log:
            log.write(s + "\n")

    emit(f"{'time':8} {'run':>4} {'queue':>5} {'gen t/s':>8} {'per-req t/s':>11} {'ttft avg s':>10} {'kv%':>5} {'acc':>5}")
    prev = None
    while True:
        try:
            if pf is None or pf.poll() is not None:
                pf = subprocess.Popen(["kubectl", "--context", a.context, "port-forward", a.svc,
                                       f"{a.port}:{a.target_port}"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(3)
            m = scrape(url)
            now = time.time()
            if prev:
                pt, pm = prev
                dt = now - pt
                d = lambda k: m.get(k, 0) - pm.get(k, 0)  # noqa: E731
                gen = d("sglang:generation_tokens_total") / dt
                itl_n = d("sglang:inter_token_latency_seconds_count")
                itl = d("sglang:inter_token_latency_seconds_sum") / itl_n if itl_n > 0 else None
                tt_n = d("sglang:time_to_first_token_seconds_count")
                tt = d("sglang:time_to_first_token_seconds_sum") / tt_n if tt_n > 0 else None
                if gen < 0:  # counters reset = pod restarted
                    emit(f"{time.strftime('%H:%M:%S')} counters reset (pod restarted)")
                else:
                    emit(f"{time.strftime('%H:%M:%S')} {m.get('sglang:num_running_reqs', 0):>4.0f} "
                         f"{m.get('sglang:num_queue_reqs', 0):>5.0f} {gen:>8.1f} "
                         f"{(1 / itl if itl else 0):>11.1f} {(tt if tt is not None else float('nan')):>10.2f} "
                         f"{100 * m.get('sglang:token_usage', 0):>5.0f} {m.get('sglang:spec_accept_length', 0):>5.2f}")
            prev = (now, m)
        except Exception as e:  # noqa: BLE001
            emit(f"{time.strftime('%H:%M:%S')} down ({type(e).__name__})")
            prev = None
            if pf and pf.poll() is None:
                pf.kill()
            pf = None
        time.sleep(a.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
