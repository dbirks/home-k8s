"""Multi-session full-duplex benchmark & A/B harness for MiniCPM-o 5.5 (SGLang-Omni native /v1/realtime).

Usage:
  uv run --with websockets --with numpy python sglang_bench.py \
    ws://localhost:18000/v1/realtime question16k.wav --concurrency 4 --tail 8 \
    [--frame img.jpg] [--ref-audio voice.wav] [--tools] [--out-dir ./bench_out]

Measures per-session:
- session setup latency (connect -> session.updated)
- unit acknowledgement timing / lag (p50, p90, max)
- time to first text / first audio after end of input speech
- total output text & 24 kHz PCM16 audio duration (saved to out_dir/s<i>.wav)
- FC tool-call count & round-trip (answers a simple `get_time` / `add` tool automatically)
- clean close & error count
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import websockets

CHUNK_BYTES = 1280  # 40 ms @ 16 kHz mono int16
SAMPLE_RATE_IN = 16000
SAMPLE_RATE_OUT = 24000

DEMO_TOOLS = [
    {
        "type": "function",
        "name": "get_time",
        "description": "Return the current local time.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "type": "function",
        "name": "add_numbers",
        "description": "Add two numbers a and b and return their sum.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
]


def load_pcm16_16k(path: str, tail_s: float) -> tuple[bytes, float]:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SAMPLE_RATE_IN and w.getnchannels() == 1 and w.getsampwidth() == 2, (
            w.getframerate(),
            w.getnchannels(),
            w.getsampwidth(),
        )
        raw = w.readframes(w.getnframes())
    speech_s = len(raw) / (SAMPLE_RATE_IN * 2)
    tail_bytes = b"\x00" * int(tail_s * SAMPLE_RATE_IN * 2)
    full = raw + tail_bytes
    # Pad to whole 1 s units
    rem = len(full) % (SAMPLE_RATE_IN * 2)
    if rem:
        full += b"\x00" * ((SAMPLE_RATE_IN * 2) - rem)
    return full, speech_s


def write_wav_24k(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE_OUT)
        w.writeframes(pcm)


def run_demo_tool(name: str, args_raw: str) -> str:
    try:
        args = json.loads(args_raw) if args_raw else {}
    except json.JSONDecodeError:
        return json.dumps({"error": "invalid_json"})
    if name == "get_time":
        return json.dumps({"time": "16:30 EST"})
    if name == "add_numbers":
        return json.dumps({"sum": float(args.get("a", 0)) + float(args.get("b", 0))})
    return json.dumps({"error": f"unknown_tool:{name}"})


async def run_session(
    idx: int,
    url: str,
    pcm: bytes,
    speech_s: float,
    frame_b64: str | None,
    ref_audio_b64: str | None,
    use_tools: bool,
    prompt: str,
    duplex_protocol: str,
    out_dir: Path | None,
    stagger_s: float,
) -> dict[str, Any]:
    if stagger_s > 0:
        await asyncio.sleep(stagger_s * idx)

    res: dict[str, Any] = {
        "session": idx,
        "ok": False,
        "setup_s": None,
        "first_text_s": None,
        "first_audio_s": None,
        "unit_lags_s": [],
        "tool_calls": [],
        "text": "",
        "audio_s": 0.0,
        "errors": [],
    }
    n_units = len(pcm) // (SAMPLE_RATE_IN * 2)
    t_conn = time.monotonic()
    text_parts: list[str] = []
    audio_parts: list[bytes] = []
    unit_send_ts: dict[int, float] = {}

    try:
        async with websockets.connect(url, max_size=None, open_timeout=30, ping_interval=None) as ws:
            created = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            assert created["type"] == "session.created", created

            sgl_ext: dict[str, Any] = {
                "sampling": {
                    "duplex_protocol": duplex_protocol,
                    "greedy": True,
                    "max_new_tokens_per_unit": 24,
                    "non_spoken_budget_while_listening": 45,
                    "non_spoken_budget_while_speaking": 25,
                    "tts_pad_protocol": "revised",
                    "force_listen_count": 0,
                    "strict_unit": True,
                    "log_prob": True,
                    "listen_speak_decision_mode": "binary",
                    "speak_threshold": 0.3,
                }
            }
            if ref_audio_b64:
                ref_obj = {"media_type": "audio/wav", "data": ref_audio_b64}
                sgl_ext["reference_audio"] = ref_obj
                sgl_ext["tts_reference_audio"] = ref_obj
            sess_obj: dict[str, Any] = {
                "instructions": prompt,
                "output_modalities": ["audio", "text"],
                "sglang": sgl_ext,
            }
            if use_tools:
                sess_obj["tools"] = DEMO_TOOLS
            await ws.send(json.dumps({"type": "session.update", "event_id": f"cfg-{idx}", "session": sess_obj}))
            while True:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                if ev["type"] == "session.updated":
                    break
                if ev["type"] == "error":
                    res["errors"].append(ev)
                    return res
            res["setup_s"] = round(time.monotonic() - t_conn, 3)

            t_stream = time.monotonic()
            seq = 0
            unit_done_idx = 0

            async def reader() -> None:
                nonlocal unit_done_idx
                async for raw in ws:
                    ev = json.loads(raw)
                    t = ev.get("type", "")
                    if t in ("response.output_text.delta", "response.output_audio_transcript.delta"):
                        d = ev.get("delta", "")
                        if d:
                            if res["first_text_s"] is None:
                                res["first_text_s"] = round(time.monotonic() - t_stream, 3)
                            text_parts.append(d)
                    elif t == "response.output_audio.delta":
                        d = ev.get("delta", "")
                        if d:
                            if res["first_audio_s"] is None:
                                res["first_audio_s"] = round(time.monotonic() - t_stream, 3)
                            audio_parts.append(base64.b64decode(d))
                    elif t == "response.function_call_arguments.done":
                        name, args_raw, cid = ev["name"], ev["arguments"], ev["call_id"]
                        out = run_demo_tool(name, args_raw)
                        res["tool_calls"].append({"name": name, "args": args_raw, "out": out})
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.create",
                                    "event_id": f"tool-{cid}",
                                    "item": {"type": "function_call_output", "call_id": cid, "output": out},
                                }
                            )
                        )
                    elif t == "sglang.unit.done":
                        if unit_done_idx in unit_send_ts:
                            res["unit_lags_s"].append(round(time.monotonic() - unit_send_ts[unit_done_idx], 3))
                        unit_done_idx += 1
                    elif t == "error":
                        res["errors"].append(ev)
                    elif t in ("sglang.input_audio.drained", "session.closed"):
                        return

            rt = asyncio.create_task(reader())
            for u in range(n_units):
                if frame_b64:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "sglang.input_image.append",
                                "event_id": f"img-{idx}-{u}",
                                "image": frame_b64,
                                "sglang": {"t_ms": float(u * 1000)},
                            }
                        )
                    )
                unit_pcm = pcm[u * SAMPLE_RATE_IN * 2 : (u + 1) * SAMPLE_RATE_IN * 2]
                unit_send_ts[u] = time.monotonic()
                for off in range(0, len(unit_pcm), CHUNK_BYTES):
                    chunk = unit_pcm[off : off + CHUNK_BYTES]
                    await ws.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "event_id": f"aud-{idx}-{seq}",
                                "audio": base64.b64encode(chunk).decode("ascii"),
                                "sglang": {"seq": seq, "t_start_ms": float((seq * CHUNK_BYTES) / 32.0)},
                            }
                        )
                    )
                    seq += 1
                await asyncio.sleep(max(0.0, t_stream + (u + 1) - time.monotonic()))

            await ws.send(json.dumps({"type": "sglang.input_audio.end", "event_id": f"end-{idx}"}))
            try:
                await asyncio.wait_for(rt, timeout=20.0)
            except asyncio.TimeoutError:
                rt.cancel()
            await ws.send(json.dumps({"type": "session.close", "event_id": f"cls-{idx}"}))
            res["ok"] = len(res["errors"]) == 0
    except Exception as exc:
        res["errors"].append(repr(exc))

    res["text"] = "".join(text_parts)
    audio_bytes = b"".join(audio_parts)
    res["audio_s"] = round(len(audio_bytes) / (SAMPLE_RATE_OUT * 2), 2)
    if res["first_audio_s"] is not None:
        res["first_audio_after_speech_s"] = round(res["first_audio_s"] - speech_s, 3)
    if res["unit_lags_s"]:
        s = sorted(res["unit_lags_s"])
        res["lag_p50"] = round(statistics.median(s), 3)
        res["lag_p90"] = round(s[min(len(s) - 1, int(0.9 * len(s)))], 3)
        res["lag_max"] = round(s[-1], 3)
    if out_dir and audio_bytes:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_wav_24k(out_dir / f"s{idx}.wav", audio_bytes)
    return res


async def main_async(a: argparse.Namespace) -> None:
    pcm, speech_s = load_pcm16_16k(a.wav, a.tail)
    frame_b64 = base64.b64encode(Path(a.frame).read_bytes()).decode("ascii") if a.frame else None
    ref_b64 = base64.b64encode(Path(a.ref_audio).read_bytes()).decode("ascii") if a.ref_audio else None
    out_dir = Path(a.out_dir) if a.out_dir else None
    refs = []
    if a.ref_audio_list:
        refs = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in a.ref_audio_list.split(",")]
    tasks = []
    for i in range(a.concurrency):
        rb = refs[i % len(refs)] if refs else ref_b64
        tasks.append(
            run_session(
                i, a.url, pcm, speech_s, frame_b64, rb, a.tools, a.prompt, a.duplex_protocol, out_dir, a.stagger
            )
        )
    results = await asyncio.gather(*tasks)
    for r in results:
        summary = {k: v for k, v in r.items() if k != "unit_lags_s"}
        summary["n_units_acked"] = len(r["unit_lags_s"])
        print(json.dumps(summary, ensure_ascii=False))
    ok = sum(1 for r in results if r["ok"])
    print(f"=== SUMMARY: {ok}/{len(results)} ok (speech_s={speech_s:.2f}, tail={a.tail}s) ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("wav")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--tail", type=float, default=8.0)
    ap.add_argument("--frame", default="")
    ap.add_argument("--ref-audio", default="")
    ap.add_argument("--ref-audio-list", default="", help="comma-separated WAVs assigned round-robin per session")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--duplex-protocol", default="fc")
    ap.add_argument("--prompt", default="You are a helpful voice assistant. Answer briefly in English.")
    ap.add_argument("--stagger", type=float, default=0.0)
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
