#!/usr/bin/env python3
"""Coding-agent suite (issue #200): pi agents fix fixture repos, C at a time, against one engine.

usage: agent_suite.py OUTDIR [--model glimmer-direct/muse-glimmer-1-5-30b] [--thinking medium] [--conc 1]
                      [--rounds 1] [--timeout 900]
Fixtures: agentfix (nemochonk skill, 6 tests), ledger (8 failing), routecfg (6 failing). Each job copies a fixture to a
fresh dir, runs `pi -p --no-session` with a hard timeout, then runs pytest and checks the tests were not edited.
Prints per-job lines and a summary (solved, median/max wall). pi needs the provider in ~/.pi/agent/models.json.
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
FIXTURES = {
    "agentfix": os.path.join(REPO, ".agents/skills/nemochonk-nano-basalt/scripts/agentfix"),
    "ledger": os.path.join(HERE, "fixtures/ledger"),
    "routecfg": os.path.join(HERE, "fixtures/routecfg"),
}
PROMPT = ("In this repo, make all tests in tests/ pass. Read README.md for the spec first. Do not edit anything under "
          "tests/. Run `timeout 60 uv run -q --with pytest python -m pytest -q` to check, and stop when it passes. "
          "Give every shell command you run a timeout (prefix it with `timeout 60`).")
PYTEST = ["timeout", "60", "uv", "run", "-q", "--with", "pytest", "python", "-m", "pytest", "-q"]


def same_tree(a, b):
    r = subprocess.run(["diff", "-rq", "-x", "__pycache__", "-x", ".pytest_cache", a, b], capture_output=True)
    return r.returncode == 0


def job(name, model, thinking, tmo, work):
    src = FIXTURES[name]
    w = tempfile.mkdtemp(prefix=f"{name}.", dir=work)
    shutil.copytree(src, w, dirs_exist_ok=True)
    if name == "agentfix":
        open(os.path.join(w, "invlib/__init__.py"), "a").close()
    t0 = time.time()
    log = open(os.path.join(w, "pi.log"), "w")
    try:
        rc = subprocess.run(["timeout", str(tmo), "bash", "-lic", f"pi -p --no-session --model '{model}:{thinking}' \"$0\"",
                             PROMPT], cwd=w, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        log.close()
    wall = time.time() - t0
    res = subprocess.run(PYTEST, cwd=w, capture_output=True, text=True)
    last = (res.stdout.strip().splitlines() or [""])[-1]
    untouched = same_tree(os.path.join(src, "tests"), os.path.join(w, "tests"))
    solved = res.returncode == 0 and untouched
    return {"fixture": name, "wall": round(wall, 1), "rc": rc, "pytest": last, "tests_untouched": untouched,
            "solved": solved, "timed_out": rc == 124, "dir": w}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="glimmer-direct/muse-glimmer-1-5-30b")
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [n for _ in range(a.rounds) for n in FIXTURES]
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.conc) as ex:
        futs = [ex.submit(job, n, a.model, a.thinking, a.timeout, a.out) for n in jobs]
        rows = []
        for f in cf.as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"{r['fixture']:9s} solved={r['solved']} {r['wall']:6.1f}s rc={r['rc']} {r['pytest']} "
                  f"tests_untouched={r['tests_untouched']}", flush=True)
    walls = sorted(r["wall"] for r in rows)
    summ = {"conc": a.conc, "jobs": len(rows), "solved": sum(r["solved"] for r in rows),
            "timeouts": sum(r["timed_out"] for r in rows), "wall_median": walls[len(walls) // 2], "wall_max": walls[-1],
            "suite_elapsed": round(time.time() - t0, 1)}
    print("SUMMARY " + json.dumps(summ), flush=True)
    json.dump({"args": vars(a), "summary": summ, "rows": rows}, open(os.path.join(a.out, "agent.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
