"""Spero tests: transcribe outputs via Collective qwen3-asr, streaming TTFA, concurrency, Collective speech path."""
import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.request

DIRECT = "http://127.0.0.1:18000"
COLL = os.environ.get("COLL", "https://llm-collective.e-gineering.com/v1")
KEY = os.environ["LLMC_API_KEY"]
HERE = os.path.dirname(os.path.abspath(__file__))


def post(url, body, headers=None, stream=False):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h)
    return urllib.request.urlopen(req, timeout=300)


def transcribe(path):
    import subprocess
    out = subprocess.run(["curl", "-s", f"{COLL}/audio/transcriptions", "-H", f"Authorization: Bearer {KEY}",
                          "-F", "model=qwen3-asr-1-7b", "-F", f"file=@{path}"], capture_output=True, text=True)
    try:
        return json.loads(out.stdout).get("text")
    except ValueError:
        return out.stdout[:200]


def speech(base, voice, text, auth=False, stream=False, fmt="wav"):
    h = {"Authorization": f"Bearer {KEY}"} if auth else {}
    t0 = time.time()
    r = post(f"{base}/audio/speech" if auth else f"{base}/v1/audio/speech",
             {"model": "spero-1", "voice": voice, "input": text, "response_format": fmt, "stream": stream,
              "normalize": True}, h)
    first = None
    data = b""
    while True:
        c = r.read(4096)
        if not c:
            break
        if first is None:
            first = time.time() - t0
        data += c
    return r.status, r.headers.get("content-type"), first, time.time() - t0, data


mode = sys.argv[1]
if mode == "asr":
    for f in sys.argv[2:]:
        print(f, "->", transcribe(os.path.join(HERE, f)))
elif mode == "stream":
    text = ("The lighthouse keeper climbed the spiral stairs every evening at dusk. He trimmed the wick, polished "
            "the lens, and watched the ships slide past the rocks until the morning came.")
    for base, auth in ((DIRECT, False), (COLL, True)):
        st, ct, first, tot, data = speech(base, "spero-f1", text, auth=auth, stream=True)
        secs = len(data) / 2 / 24000
        print(f"{'collective' if auth else 'direct'} stream: {st} {ct} TTFA {first:.2f}s total {tot:.2f}s audio {secs:.2f}s RTF {tot/secs:.2f}")
elif mode == "conc":
    text = "Please confirm your appointment for Tuesday at ten thirty in the morning."
    t0 = time.time()
    with cf.ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(speech, DIRECT, "spero-f1", text) for _ in range(3)]
        for f in futs:
            st, ct, first, tot, data = f.result()
            print(f"conc: {st} done at {tot:.2f}s, {len(data)} bytes")
    print(f"3 concurrent wall {time.time()-t0:.2f}s")
elif mode == "seq":
    text = "Your order number is 48213. It will arrive on Friday, January 2nd, between 9 and 11 AM."
    ts = []
    for i in range(10):
        st, ct, first, tot, data = speech(DIRECT, "spero-f1" if i % 2 == 0 else "spero-m1", text)
        ts.append(tot)
    print("10 sequential:", " ".join(f"{t:.2f}" for t in ts))
elif mode == "coll":
    for v in ("spero-f1", "spero-m1"):
        st, ct, first, tot, data = speech(COLL, v, "Hello from the home cluster. Your total is $42.50, due at 3:15 PM.", auth=True)
        p = os.path.join(HERE, f"coll-{v}.wav")
        open(p, "wb").write(data)
        print(f"collective {v}: {st} {ct} {tot:.2f}s {len(data)} bytes ->", transcribe(p))
