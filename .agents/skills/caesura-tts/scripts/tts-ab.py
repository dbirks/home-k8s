"""TTS A/B bench (issue #199): same texts against any OpenAI /v1/audio/speech server that streams PCM16 24 kHz.

usage: LLMC_API_KEY=... python tts-ab.py BASE MODEL VOICE OUTDIR [REPS] [extra-json]
  BASE: http://127.0.0.1:18000 (direct) or https://llm-collective.e-gineering.com/v1 (Collective, adds the key).
  extra-json: fields merged into every request, e.g. '{"level":1}'.
Per text: TTFA and wall p50/p95 over REPS streamed requests, real-time factor (wall / audio seconds), then the first
take saved as WAV and transcribed by Collective qwen3-asr-1-7b for a word-accuracy check. Prints a table + writes
OUTDIR/summary.json.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import wave

COLL = "https://llm-collective.e-gineering.com/v1"
KEY = os.environ["LLMC_API_KEY"]
TEXTS = {
    "short": "Sure, I can help with that.",
    "turn": "Okay, so I checked the calendar and you're free after lunch. Want me to book the meeting room?",
    "numbers": "Your total is forty-two dollars and fifty cents, due at three fifteen p.m. on December twenty-sixth.",
    "names": "Please forward the report to Priya Raman and Tomasz Kowalski before the Thursday stand-up.",
    "long": ("Honestly, the deployment went better than I expected. The first build failed because the cache was "
             "stale, but once we cleared it everything came up in about four minutes. Tomorrow I want to look at "
             "the memory graphs, because something is still creeping up overnight, and I'd rather catch it now."),
}


def stream_once(base, model, voice, text, extra):
    coll = base.startswith("https://")
    url = f"{base}/audio/speech" if coll else f"{base}/v1/audio/speech"
    body = {"model": model, "voice": voice, "input": text, "response_format": "pcm", "stream": True, **extra}
    h = {"Content-Type": "application/json"}
    if coll:
        h["Authorization"] = f"Bearer {KEY}"
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), h), timeout=300)
    first, data = None, b""
    while True:
        c = r.read(4096)
        if not c:
            break
        if first is None:
            first = time.time() - t0
        data += c
    return first, time.time() - t0, data


def words(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def accuracy(ref, hyp):
    r, h = words(ref), words(hyp)
    # word-level edit distance -> 1 - WER
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return max(0.0, 1 - d[len(h)] / max(1, len(r)))


def main():
    base, model, voice, out = sys.argv[1:5]
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    os.makedirs(out, exist_ok=True)
    stream_once(base, model, voice, "Warm up.", extra)
    rows = {}
    for name, text in TEXTS.items():
        ttfa, wall, rtf = [], [], []
        for k in range(reps):
            f, w, pcm = stream_once(base, model, voice, text, extra)
            sec = len(pcm) / 2 / 24000
            ttfa.append(f)
            wall.append(w)
            rtf.append(w / max(sec, 1e-6))
            if k == 0:
                path = f"{out}/{name}.wav"
                with wave.open(path, "wb") as wv:
                    wv.setnchannels(1)
                    wv.setsampwidth(2)
                    wv.setframerate(24000)
                    wv.writeframes(pcm)
                first_sec = sec
        asr = subprocess.run(["curl", "-s", f"{COLL}/audio/transcriptions", "-H", f"Authorization: Bearer {KEY}",
                              "-F", "model=qwen3-asr-1-7b", "-F", f"file=@{path}"], capture_output=True, text=True)
        try:
            hyp = json.loads(asr.stdout).get("text", "")
        except ValueError:
            hyp = ""
        q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]  # noqa: E731
        rows[name] = {"ttfa_p50": statistics.median(ttfa), "ttfa_p95": q(ttfa, 0.95),
                      "wall_p50": statistics.median(wall), "wall_p95": q(wall, 0.95),
                      "rtf_p50": statistics.median(rtf), "audio_s": first_sec, "acc": accuracy(text, hyp),
                      "asr": hyp}
        r = rows[name]
        print(f"{name:8s} ttfa {r['ttfa_p50']:.2f}/{r['ttfa_p95']:.2f}s  wall {r['wall_p50']:.2f}/{r['wall_p95']:.2f}s"
              f"  audio {r['audio_s']:5.1f}s  rtf {r['rtf_p50']:.2f}  asr-acc {r['acc']:.2f}", flush=True)
    json.dump({"base": base, "model": model, "voice": voice, "extra": extra, "rows": rows},
              open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
