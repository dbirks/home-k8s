#!/usr/bin/env python3
"""Smoke test for AmphionLive-VoiceControl-9B (issue #196, skill amphionlive-voice).

Run with:
  uv run --with websockets .agents/skills/amphionlive-voice/scripts/ws-smoke.py <ws-url> [options]

Through the adapter Service (port-forward first: kubectl port-forward svc/amphionlive-voice-control
18602:8000):
  ... ws-smoke.py ws://127.0.0.1:18602/v1/realtime --tts-free
  ... ws-smoke.py ws://127.0.0.1:18602/v1/realtime --wav /path/to/16k-mono-pcm16.wav

Through the Collective (once its contributor registers this backend), pass its bearer:
  ... ws-smoke.py wss://<collective-host>/v1/realtime?model=<alias> --bearer <token> --tts-free

The adapter needs no bearer of its own (it injects the pod-local backend token). The
websockets client sends no Origin header, which the native server requires.

Modes: exactly one of --wav FILE (stream the file as 640-byte = 20 ms PCM16 frames at
real-time pace, then 1 s of silence so the VAD closes the utterance) or --tts-free
(send {"type":"input.text"} instead of audio — no TTS needed to make test audio).

Exits 0 when session.ready is seen AND a tool_call arrives (it then answers tool.result
"done" and waits briefly for the closing reply); 1 on timeout/miss; 2 on a close frame
(e.g. 1013 Busy: the server serves exactly one session at a time).
"""
import argparse
import asyncio
import json
import sys
import time
import wave

import websockets

T_SPEECH_END = None

# A strict-schema tool the model can actually call: properties must be string enums,
# all fields required, <= 4 fields, name [a-z][a-z0-9]*(_[a-z0-9]+)*, no <> in text.
TOOL = {
    "name": "click_button",
    "description": "Click a button on the desktop.",
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"label": {"type": "string", "enum": ["Submit", "Cancel", "OK"]}},
        "required": ["label"],
    },
}
MODEL = "AmphionLive-VoiceControl-9B"


async def run(args):
    headers = {"Authorization": "Bearer " + args.bearer} if args.bearer else {}
    ready = called = False
    async with websockets.connect(args.url, additional_headers=headers, max_size=2**22,
                                  open_timeout=30) as ws:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + args.timeout
        await ws.send(json.dumps({"type": "session.start", "model": MODEL, "lang": "en",
                                  "session_tools": [TOOL]}))

        async def expect_ready():
            nonlocal ready
            while loop.time() < deadline:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - loop.time())))
                print("<-", ev.get("type"))
                if ev.get("type") == "session.ready":
                    ready = True
                    print("   session.ready: model=%s step=%s tools=%s"
                          % (ev.get("model"), ev.get("step"), ev.get("tools")))
                    return
                if ev.get("type") not in ("session.updated",):
                    raise SystemExit("unexpected first event: %s" % ev.get("type"))
            raise SystemExit("timeout waiting for session.ready")

        await expect_ready()

        # Feed the utterance: WAV frames at ~20 ms each + 1 s silence, or typed text.
        if args.wav:
            with wave.open(args.wav) as w:
                if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                    sys.exit("WAV must be 16 kHz mono signed PCM16 little-endian")
                data = w.readframes(w.getnframes())
            for i in range(0, len(data), 640):
                await ws.send(data[i:i + 640])
                await asyncio.sleep(0.02)
            global T_SPEECH_END
            T_SPEECH_END = time.monotonic()  # last speech frame sent; tool_call latency is measured from here
            await ws.send(b"\x00" * 640 * 50)  # 1 s of silence: let the VAD close the utterance
            print("--> %d audio frames + 1 s silence" % (len(data) // 640 + 1))
        else:
            await ws.send(json.dumps({"type": "input.text", "role": "user", "text": args.text}))
            print("--> input.text: %r" % args.text)

        # Collect events until a tool_call answers, then let the closing reply settle.
        replied = False
        while loop.time() < deadline and not (called and replied):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - loop.time()))
            except asyncio.TimeoutError:
                break
            if isinstance(raw, bytes):
                continue
            ev = json.loads(raw)
            typ = ev.get("type")
            if typ == "reply.text":
                print("<- reply.text: %r" % ev.get("text", "")[:80])
            elif typ == "reply.done":
                print("<- reply.done")
                replied = True
            elif typ == "tool_call":
                called = True
                print("<- tool_call: %s %r (call_id %s)" % (ev.get("name"), ev.get("arguments"), ev.get("call_id")))
                if T_SPEECH_END:
                    print("   tool_call %.2f s after the last speech frame" % (time.monotonic() - T_SPEECH_END))
                await ws.send(json.dumps({"type": "tool.result", "call_id": ev["call_id"],
                                          "status": "done", "detail": "smoke test"}))
                print("--> tool.result done")
            else:
                print("<-", typ)
    return ready and called


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="ws:// or wss:// URL (adapter /v1/realtime, or the Collective gateway)")
    ap.add_argument("--bearer", help="bearer token (only for the Collective; the adapter needs none)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wav", help="16 kHz mono PCM16 WAV to stream as 640-byte frames")
    mode.add_argument("--tts-free", action="store_true", help="send input.text instead of audio")
    ap.add_argument("--text", default="Press the Submit button.", help="text for --tts-free mode")
    ap.add_argument("--timeout", type=float, default=180, help="total seconds (default 180)")
    args = ap.parse_args()
    try:
        ok = asyncio.run(run(args))
    except websockets.exceptions.ConnectionClosed as exc:
        print("connection closed: code=%s reason=%r" % (exc.code, exc.reason), file=sys.stderr)
        sys.exit(2)
    print("RESULT: %s" % ("PASS" if ok else "FAIL (missing session.ready or tool_call)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()