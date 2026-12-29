"""Minimal MiniCPM-o 5.5 full-duplex client: streams a 16 kHz WAV (plus trailing silence) in 1 s units in real
time, logs every event type, saves model audio, prints time-to-first-audio after the speech ends.
usage: duplex_client.py URL in.wav out_prefix [--tail 10] [--frame img.jpg] [--header 'Authorization: Bearer x']"""
import argparse, asyncio, base64, collections, json, sys, time, wave
import numpy as np, websockets

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("wav"); ap.add_argument("out")
ap.add_argument("--tail", type=float, default=10.0)
ap.add_argument("--frame", default="")
ap.add_argument("--header", action="append", default=[])
ap.add_argument("--prompt", default="You are a helpful voice assistant. Answer briefly in English.")
a = ap.parse_args()

w = wave.open(a.wav); assert w.getframerate() == 16000 and w.getnchannels() == 1, (w.getframerate(), w.getnchannels())
pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
speech_s = len(pcm) / 16000
pcm = np.concatenate([pcm, np.zeros(int(a.tail * 16000), np.float32)])
n_units = int(np.ceil(len(pcm) / 16000)); pcm = np.pad(pcm, (0, n_units * 16000 - len(pcm)))
frame_b64 = base64.b64encode(open(a.frame, "rb").read()).decode() if a.frame else None
headers = dict(h.split(": ", 1) for h in a.header)

async def main():
    mode = "omni" if frame_b64 else "audio"
    url = a.url + ("&" if "?" in a.url else "?") + f"mode={mode}&model=MiniCPM-o-5.5"
    counts, texts, audio_chunks, first_audio = collections.Counter(), [], [], None
    async with websockets.connect(url, max_size=None, open_timeout=30, additional_headers=headers,
                                  subprotocols=["map.realtime"]) as ws:
        init = {"mode": "full_duplex", "input_mode": mode, "system_prompt": a.prompt}
        await ws.send(json.dumps({"type": "session.init", "payload": init}))
        t_start = None
        async def reader():
            nonlocal first_audio
            async for raw in ws:
                ev = json.loads(raw); t = ev.get("type", "")
                counts[t] += 1
                if (counts[t] <= 2 or t == "response.done") and "delta" not in t:
                    print(f"[{time.monotonic() - (t_start or time.monotonic()):6.2f}s] {t}: {json.dumps(ev)[:300]}", flush=True)
                for k in ("text", "delta"):
                    if isinstance(ev.get(k), str) and ev[k] and t != "response.output_audio.delta":
                        texts.append(ev[k])
                au = ev.get("audio")
                if isinstance(au, str) and au:
                    if first_audio is None:
                        first_audio = time.monotonic()
                    audio_chunks.append(base64.b64decode(au))
                if t == "session.closed":
                    return
        rt = asyncio.create_task(reader())
        await asyncio.sleep(1.0)
        t_start = time.monotonic()
        for i in range(n_units):
            inp = {"audio": base64.b64encode(pcm[i * 16000:(i + 1) * 16000].tobytes()).decode(), "input_id": f"input_{i:06d}"}
            if frame_b64:
                inp["video_frames"] = [frame_b64]
            await ws.send(json.dumps({"type": "input.append", "input": inp}))
            await asyncio.sleep(max(0, t_start + (i + 1) - time.monotonic()))
        await asyncio.sleep(2)
        await ws.send(json.dumps({"type": "session.close"}))
        try:
            await asyncio.wait_for(rt, 15)
        except asyncio.TimeoutError:
            rt.cancel()
    raw = b"".join(audio_chunks)
    open(a.out + ".raw", "wb").write(raw)
    print("events:", dict(counts))
    print("text:", "".join(texts)[:800])
    print(f"speech ends at {speech_s:.2f}s; audio bytes {len(raw)};",
          f"first audio at {first_audio - t_start:.2f}s (= {first_audio - t_start - speech_s:+.2f}s after speech end)" if first_audio else "NO AUDIO")

asyncio.run(main())
