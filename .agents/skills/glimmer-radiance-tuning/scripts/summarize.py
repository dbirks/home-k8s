#!/usr/bin/env python3
"""Reduce glimmer_eval.py code runs (one dir per rep) to a markdown table: median [min-max] per concurrency.

usage: summarize.py LABEL DIR_REP1 DIR_REP2 ... [--vs LABEL_B DIR_B1 DIR_B2 ...]
"""
import json
import statistics
import sys

KEYS = [("pass_rate", "pass", "{:.0%}"), ("tasks_per_min_ok", "ok tasks/min", "{:.1f}"),
        ("agg_out_tok_s", "agg tok/s", "{:.0f}"), ("per_stream_tok_s_p50", "stream tok/s", "{:.0f}"),
        ("ttft_p50", "TTFT p50 s", "{:.1f}"), ("ttft_p95", "TTFT p95 s", "{:.1f}"),
        ("e2e_p95", "e2e p95 s", "{:.1f}"), ("accepted_per_verify", "acc/verify", "{:.2f}"),
        ("kv_tokens_peak", "KV peak", "{:.0f}"), ("preemptions", "preempt", "{:.0f}")]


def load(dirs):
    cells = {}
    for d in dirs:
        res = json.load(open(f"{d}/code.json"))["results"]
        for c, v in res.items():
            cells.setdefault(int(c), []).append(v["cell"])
    return cells


def fmt(vals, f):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    m = statistics.median(vals)
    return f.format(m) + (f" [{f.format(min(vals))}-{f.format(max(vals))}]" if len(vals) > 1 else "")


def table(label, cells):
    print(f"\n**{label}** (median [min-max] over {max(len(v) for v in cells.values())} reps)\n")
    print("| C | " + " | ".join(k[1] for k in KEYS) + " |")
    print("|---" * (len(KEYS) + 1) + "|")
    for c in sorted(cells):
        print(f"| {c} | " + " | ".join(fmt([x.get(k) for x in cells[c]], f) for k, _, f in KEYS) + " |")


def main():
    args = sys.argv[1:]
    groups, cur = [], None
    for a in args:
        if a == "--vs":
            cur = None
            continue
        if cur is None:
            cur = [a, []]
            groups.append(cur)
        else:
            cur[1].append(a)
    for label, dirs in groups:
        table(label, load(dirs))


if __name__ == "__main__":
    main()
