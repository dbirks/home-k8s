"""Caesura acceptance checks (issue #199). usage: LLMC_API_KEY=... python caesura-check.py [DIRECT_BASE]

DIRECT_BASE defaults to http://127.0.0.1:18001 (kubectl port-forward svc/caesura-tts 18001:8000).
Checks: discovery, 4xx on bad input, fixed-seed determinism, controls reach the engine through the Collective
(emotion/level change the audio), concurrent requests serialize, a cancelled stream frees the slot, long text.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

D = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18001"
COLL = "https://llm-collective.e-gineering.com/v1"
KEY = os.environ["LLMC_API_KEY"]
LONG = " ".join(["The quick brown fox jumps over the lazy dog, and then it naps in the warm afternoon sun."] * 10)


def call(body, coll=False, read=True):
    url = f"{COLL}/audio/speech" if coll else f"{D}/v1/audio/speech"
    h = {"Content-Type": "application/json", **({"Authorization": f"Bearer {KEY}"} if coll else {})}
    body = {"model": "caesura-0-6b" if coll else "caesura-0.6b", **body}
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), h), timeout=600)
        return r.status, (r.read() if read else r)
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def ok(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {extra}", flush=True)


def main():
    m = json.load(urllib.request.urlopen(f"{D}/v1/models"))
    v = json.load(urllib.request.urlopen(f"{D}/v1/voices"))
    ok("discovery", m["data"][0]["id"] == "caesura-0.6b" and len(v["voices"]) == 23, f"{len(v['voices'])} voices")
    for name, body in [("bad voice", {"input": "hi", "voice": "alloy"}), ("mp3", {"input": "hi", "response_format": "mp3"}),
                       ("empty", {"input": ""}), ("blank", {"input": "   "}), ("level 5", {"input": "hi", "level": 5}),
                       ("emotion bogus", {"input": "hi", "emotion": "smug"}),
                       ("stream wav", {"input": "hi", "stream": True, "response_format": "wav"}),
                       ("speed 2", {"input": "hi", "speed": 2.0})]:
        code, b = call(body)
        ok(f"4xx {name}", 400 <= code < 500, str(code))
    t = "Wait, really? That's absolutely incredible!"
    a = call({"input": t, "voice": "emma", "seed": 42, "response_format": "pcm"})[1]
    b = call({"input": t, "voice": "emma", "seed": 42, "response_format": "pcm"})[1]
    ok("seed determinism (direct)", hashlib.sha256(a).digest() == hashlib.sha256(b).digest(), f"{len(a)} bytes")
    base = {"input": t, "voice": "emma", "seed": 42, "response_format": "pcm", "stream": True}
    c0 = call({**base, "level": 0}, coll=True)[1]
    c2 = call({**base, "level": 2}, coll=True)[1]
    ce = call({**base, "level": 2, "emotion": "surprised"}, coll=True)[1]
    c2b = call({**base, "level": 2}, coll=True)[1]
    ok("collective seed repeat", c2 == c2b, f"{len(c2)}B")
    ok("collective level changes audio", c0 != c2, f"l0 {len(c0)}B l2 {len(c2)}B")
    ok("collective emotion changes audio", ce != c2, f"{len(ce)}B")
    # concurrency: 3 at once serialize (no 5xx, total wall ~ sum)
    t0 = time.time()
    with cf.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda i: call({"input": f"Request number {i} is speaking now.", "voice": "james"}), range(3)))
    ok("3 concurrent serialize", all(c == 200 for c, _ in res), f"wall {time.time() - t0:.1f}s")
    # cancel a long stream after the first chunk, then a new request must start promptly
    code, r = call({"input": LONG, "stream": True, "response_format": "pcm"}, read=False)
    r.read(4096)
    r.close()
    t0 = time.time()
    code, b = call({"input": "Are you free now?", "voice": "emma"})
    ok("cancel frees slot", code == 200 and time.time() - t0 < 10, f"next request {time.time() - t0:.1f}s")
    t0 = time.time()
    code, b = call({"input": LONG, "response_format": "pcm"})
    ok("long text (~180 words)", code == 200, f"{len(b) / 48000:.1f}s audio in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
