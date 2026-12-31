"""Thin multi-session WebSocket bridge: ModelBest MiniCPM-o 5.5 realtime protocol (:8066)
<-> SGLang-Omni OpenAI-Realtime + sglang.* full-duplex protocol (:8000).

Design goals:
- Keeps apps/minicpm-o-ui.yaml (MiniCPM-o-Demo o5.5) and existing Collective `minicpm-o-5-5`
  clients (duplex_client.py, etc.) working unchanged, while unlocking MAX_SESSIONS concurrency.
- Zero disk retention (#98): all audio, images, and reference clips stay in memory only.
- Supports optional per-session ref_audio / tts_ref_audio (capped to MAX_REF_AUDIO_BYTES)
  falling back to DEFAULT_REF_AUDIO_PATH if configured.
- Passes native FC tool schemas and tool_result <-> conversation.item.create(function_call_output).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import re
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
import websockets
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger("minicpmo-sglang-bridge")

MODEL_ID = os.environ.get("BRIDGE_MODEL_ID", "MiniCPM-o-5.5")
MAX_SESSIONS = int(os.environ.get("BRIDGE_MAX_SESSIONS", "4"))
UPSTREAM_HTTP = os.environ.get("BRIDGE_UPSTREAM_HTTP", "http://127.0.0.1:8000").rstrip("/")
UPSTREAM_WS = os.environ.get("BRIDGE_UPSTREAM_WS", "ws://127.0.0.1:8000/v1/realtime")
DEFAULT_REF_AUDIO_PATH = os.environ.get("BRIDGE_DEFAULT_REF_AUDIO", "").strip()
VOICES_DIR = os.environ.get("BRIDGE_VOICES_DIR", "").strip()
DUPLEX_PROTOCOL = os.environ.get("BRIDGE_DUPLEX_PROTOCOL", "fc").strip()
MAX_REF_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap accepted from client
SGLANG_MAX_REF_BYTES = 1024 * 1024  # SGLang-Omni's MAX_REFERENCE_AUDIO_BYTES (1 MiB)
VOICE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
PCM16_CHUNK_BYTES = 1280  # 40 ms @ 16 kHz mono int16 (matches sglang-omni cookbook)
FC_UPSTREAM_TYPES = (
    "tool_result",
    "tool_result.delta",
    "tool_result.done",
    "standalone_event",
)


def _shrink_wav_for_sglang(wav_bytes: bytes) -> bytes:
    """Downsample/mix PCM16 WAV in memory to 16 kHz mono when it exceeds SGLang-Omni's 1 MiB limit."""
    if len(wav_bytes) <= SGLANG_MAX_REF_BYTES:
        return wav_bytes
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        rate = w.getframerate()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("reference audio must be PCM16 WAV")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        n_out = max(1, int(round(len(samples) * 16000.0 / rate)))
        try:
            import soxr
            samples = soxr.resample(samples, rate, 16000)
        except Exception:
            x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            samples = np.interp(x_new, x_old, samples)
    pcm16 = np.clip(samples, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(pcm16.tobytes())
    result = buf.getvalue()
    if len(result) > SGLANG_MAX_REF_BYTES:
        raise ValueError(f"reference audio still {len(result)} bytes (>1 MiB) after 16 kHz mono resample")
    return result


def _load_default_ref_b64() -> str | None:
    if not DEFAULT_REF_AUDIO_PATH:
        return None
    p = Path(DEFAULT_REF_AUDIO_PATH)
    if not p.is_file():
        logger.warning("DEFAULT_REF_AUDIO_PATH not found: %s", p)
        return None
    data = p.read_bytes()
    if len(data) > MAX_REF_AUDIO_BYTES:
        logger.warning("DEFAULT_REF_AUDIO_PATH exceeds %d bytes, ignoring", MAX_REF_AUDIO_BYTES)
        return None
    return base64.b64encode(_shrink_wav_for_sglang(data)).decode("ascii")


def _discover_voices(voices_dir: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not voices_dir:
        return out
    root = Path(voices_dir)
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not VOICE_NAME_RE.match(child.name):
            continue
        wav = child / "ref.wav"
        if wav.is_file() and wav.stat().st_size <= MAX_REF_AUDIO_BYTES:
            out[child.name] = wav
    return out


class VoiceLibrary:
    """In-memory cache of installed named voice WAVs (<voices_dir>/<name>/ref.wav)."""

    def __init__(self, voices_dir: str = "") -> None:
        self.voices_dir = voices_dir
        self._cache: dict[str, str] = {}

    def names(self) -> list[str]:
        return ["default", *_discover_voices(self.voices_dir).keys()]

    def get_b64(self, name: str) -> str | None:
        name = name.strip()
        if not name or name == "default":
            return None
        if not VOICE_NAME_RE.match(name):
            raise ValueError(f"invalid voice name: {name!r}")
        if name in self._cache:
            return self._cache[name]
        available = _discover_voices(self.voices_dir)
        wav = available.get(name)
        if wav is None:
            raise ValueError(f"unknown voice {name!r}; available: {['default', *available.keys()]}")
        b64 = base64.b64encode(_shrink_wav_for_sglang(wav.read_bytes())).decode("ascii")
        self._cache[name] = b64
        return b64


def _f32_to_pcm16_bytes(b64_f32: str) -> bytes:
    arr = np.frombuffer(base64.b64decode(b64_f32), dtype=np.float32)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def _pcm16_to_f32_bytes(b64_pcm16: str) -> bytes:
    arr = np.frombuffer(base64.b64decode(b64_pcm16), dtype=np.int16)
    return (arr.astype(np.float32) / 32768.0).tobytes()


def _error_payload(code: str, message: str, error_type: str = "server_error") -> dict[str, Any]:
    return {
        "type": "error",
        "error": {"code": code, "message": message, "type": error_type},
    }


def _normalize_ref_audio_obj(raw: Any) -> dict[str, str] | None:
    """Accept raw base64 string, data URI, or {media_type, data} dict; cap size."""
    if not raw:
        return None
    media_type = "audio/wav"
    data_b64 = ""
    if isinstance(raw, dict):
        media_type = str(raw.get("media_type") or "audio/wav")
        data_b64 = str(raw.get("data") or "")
    elif isinstance(raw, str):
        if raw.startswith("data:") and "," in raw:
            header, data_b64 = raw.split(",", 1)
            mt = header[5:].split(";", 1)[0].strip()
            if mt:
                media_type = mt
        else:
            data_b64 = raw
    else:
        return None
    data_b64 = data_b64.strip()
    if not data_b64:
        return None
    # Fast bound before decode
    if len(data_b64) > (MAX_REF_AUDIO_BYTES * 4 // 3) + 16:
        raise ValueError("reference audio exceeds 10 MiB limit")
    decoded = base64.b64decode(data_b64, validate=True)
    if len(decoded) > MAX_REF_AUDIO_BYTES:
        raise ValueError("reference audio exceeds 10 MiB limit")
    if len(decoded) > SGLANG_MAX_REF_BYTES:
        decoded = _shrink_wav_for_sglang(decoded)
        data_b64 = base64.b64encode(decoded).decode("ascii")
    return {"media_type": media_type, "data": data_b64}


def _extract_tools(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_tools = payload.get("tools") or []
    if not raw_tools and isinstance(payload.get("system"), dict):
        raw_tools = payload["system"].get("tools") or []
    out: list[dict[str, Any]] = []
    if not isinstance(raw_tools, list):
        return out
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            out.append(
                {
                    "type": "function",
                    "name": str(fn.get("name") or ""),
                    "description": str(fn.get("description") or ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        elif t.get("name"):
            out.append(
                {
                    "type": "function",
                    "name": str(t["name"]),
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                }
            )
    return [x for x in out if x["name"]]


FC_PREFIX_NO_VIDEO = (
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. "
    "In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a "
    "speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, "
    "make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not "
    "generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you "
    "receive tool results or other independent event information. Unless there are other special requirements, you "
    "must follow these interaction principles: you should not speak while the user is speaking. You should begin "
    "replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be "
    "answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the "
    "user's request requires a tool call to fulfill, then in that same unit you should begin generating a short "
    "filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool "
    "call content in the ai_non_spoken_slot of that unit. Speak using the voice in the following audio."
)
FC_PREFIX_VIDEO = (
    "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. "
    "In the user_video_slot, you receive one frame of the user's video for the current unit. "
    "In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a "
    "speak decision in the ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, "
    "make a listen decision. In the ai_non_spoken_slot, you may generate tool_call content, but you must not "
    "generate think content; if no additional action is needed, generate no_action. In the input_event_slot, you "
    "receive tool results or other independent event information. Unless there are other special requirements, you "
    "must follow these interaction principles: you should not speak while the user is speaking. You should begin "
    "replying to the user in the unit where the user finishes expressing their intent. If the user's intent can be "
    "answered without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the "
    "user's request requires a tool call to fulfill, then in that same unit you should begin generating a short "
    "filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool "
    "call content in the ai_non_spoken_slot of that unit. Speak using the voice in the following audio."
)


def _render_minicpm4_tools(tools: list[dict[str, Any]]) -> str:
    """Render flat OpenAI Realtime tool dicts using OpenBMB's minicpm4_xml format (fc_protocol.py)."""
    wrapped = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]
    return (
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        + json.dumps(wrapped)
        + "\n</tools>\n\n"
        "Tool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        '<function name="function-name"><param name="param-name">param-value</param></function>\n'
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
    )


def _build_session_update(
    payload: dict[str, Any],
    default_ref_b64: str | None,
    duplex_protocol: str,
    voice_lib: VoiceLibrary | None = None,
    query_voice: str = "",
    query_mode: str = "",
) -> dict[str, Any]:
    raw_instructions = str(payload.get("system_prompt") or payload.get("instructions") or "").strip()
    sys_segments_text: list[str] = []
    if isinstance(payload.get("system"), dict):
        for seg in payload["system"].get("segments") or []:
            if isinstance(seg, dict) and seg.get("kind") == "text" and isinstance(seg.get("text"), str):
                t_val = seg["text"].strip()
                if t_val:
                    sys_segments_text.append(t_val)
    if not raw_instructions and sys_segments_text:
        raw_instructions = sys_segments_text[0]
    tools = _extract_tools(payload)
    input_mode = str(payload.get("input_mode") or query_mode or "audio").strip().lower()
    has_video = input_mode == "omni"
    post_instr_parts: list[str] = []
    if len(sys_segments_text) > 1:
        post_instr_parts.extend(sys_segments_text[1:])
    explicit_post = payload.get("post_audio_instructions")
    if isinstance(explicit_post, str) and explicit_post.strip():
        post_instr_parts.append(explicit_post.strip())

    # OpenBMB's FC checkpoint expects its duplex Agent slot instructions before the reference audio,
    # followed by task prompt and serialized <tools> definitions after <|audio_end|>.
    # Without this prefix, the FC thinker wastes the 45-token non-spoken budget, loops, or stays silent.
    if duplex_protocol == "fc" and payload.get("use_default_fc_prefix", True) is not False:
        if raw_instructions and ("ai_spoken_slot" in raw_instructions or "ai_non_spoken_slot" in raw_instructions):
            instructions = raw_instructions
        else:
            instructions = FC_PREFIX_VIDEO if has_video else FC_PREFIX_NO_VIDEO
            if raw_instructions:
                post_instr_parts.insert(0, raw_instructions)
    else:
        instructions = raw_instructions or "You are a helpful voice assistant. Answer briefly in English."

    if tools and duplex_protocol == "fc" and not any("<tools>" in p for p in post_instr_parts):
        post_instr_parts.append(_render_minicpm4_tools(tools))

    requested_voice = str(payload.get("voice") or query_voice or "").strip()
    named_ref_b64: str | None = None
    if requested_voice and requested_voice != "default":
        if voice_lib is None:
            raise ValueError(f"named voice {requested_voice!r} requested, but no voices dir configured")
        named_ref_b64 = voice_lib.get_b64(requested_voice)

    # Named voices default to tts_reference_audio ONLY: keeps Thinker on its calibrated built-in
    # reference audio (more reliable turn-taking, closer Hayley F0) and avoids caching extra voice
    # embeddings inside perception (~580 MiB saved per voice). Callers can still pass explicit
    # ref_audio or set voice_in_thinker=true to also feed Thinker.
    explicit_ref = payload.get("ref_audio") or payload.get("ref_audio_base64")
    ref_raw = (
        explicit_ref
        or (
            {"data": named_ref_b64, "media_type": "audio/wav"}
            if (named_ref_b64 and payload.get("voice_in_thinker") is True)
            else None
        )
        or (
            {"data": default_ref_b64, "media_type": "audio/wav"}
            if (default_ref_b64 and requested_voice != "default")
            else None
        )
    )
    tts_ref_raw = (
        payload.get("tts_ref_audio")
        or payload.get("tts_ref_audio_base64")
        or ({"data": named_ref_b64, "media_type": "audio/wav"} if named_ref_b64 else None)
        or explicit_ref
        or ref_raw
    )
    ref_obj = _normalize_ref_audio_obj(ref_raw)
    tts_ref_obj = _normalize_ref_audio_obj(tts_ref_raw)

    sglang_ext: dict[str, Any] = {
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
    if ref_obj is not None:
        sglang_ext["reference_audio"] = ref_obj
    if tts_ref_obj is not None:
        sglang_ext["tts_reference_audio"] = tts_ref_obj
    if post_instr_parts:
        sglang_ext["post_audio_instructions"] = "\n\n".join(post_instr_parts)

    session_obj: dict[str, Any] = {
        "instructions": instructions,
        "output_modalities": ["audio", "text"],
        "sglang": sglang_ext,
    }
    if tools:
        session_obj["tools"] = tools
    return {
        "type": "session.update",
        "event_id": f"cfg-{uuid.uuid4().hex[:8]}",
        "session": session_obj,
    }


def _extract_tool_output_event(event: dict[str, Any]) -> tuple[str, str] | None:
    """Return (call_id, output_str) for ModelBest FC tool_result events."""
    t = str(event.get("type") or "")
    src: dict[str, Any] | None = None
    if t in FC_UPSTREAM_TYPES:
        src = event
    elif t.startswith("input.") and t[len("input.") :] in FC_UPSTREAM_TYPES:
        src = event
    elif t == "input.append" and isinstance(event.get("input"), dict):
        inner = event["input"]
        if str(inner.get("type") or "") in FC_UPSTREAM_TYPES:
            src = inner
    if src is None:
        return None
    call_id = str(src.get("call_id") or src.get("tool_call_id") or src.get("id") or "")
    if not call_id:
        return None
    raw_out = src.get("output")
    if raw_out is None:
        raw_out = src.get("result")
    if raw_out is None:
        raw_out = src.get("content", "")
    if isinstance(raw_out, (dict, list)):
        output = json.dumps(raw_out)
    else:
        output = str(raw_out)
    return call_id, output


class SessionSlotPool:
    def __init__(self, max_sessions: int) -> None:
        self.max_sessions = max_sessions
        self._lock = asyncio.Lock()
        self._active: dict[str, float] = {}

    async def acquire(self) -> str | None:
        async with self._lock:
            if len(self._active) >= self.max_sessions:
                return None
            slot_id = f"minicpm-o-{len(self._active)}-{uuid.uuid4().hex[:6]}"
            self._active[slot_id] = time.time()
            return slot_id

    async def release(self, slot_id: str) -> None:
        async with self._lock:
            self._active.pop(slot_id, None)

    async def active_count(self) -> int:
        async with self._lock:
            return len(self._active)


def create_app(
    *,
    upstream_http: str = UPSTREAM_HTTP,
    upstream_ws: str = UPSTREAM_WS,
    max_sessions: int = MAX_SESSIONS,
    model_id: str = MODEL_ID,
    default_ref_b64: str | None = None,
    voices_dir: str = VOICES_DIR,
    duplex_protocol: str = DUPLEX_PROTOCOL,
) -> FastAPI:
    app = FastAPI(title="minicpm-o-sglang-bridge")
    pool = SessionSlotPool(max_sessions)
    voice_lib = VoiceLibrary(voices_dir)
    caps = ["chat", "streaming", "half_duplex_audio", "audio_duplex", "omni_duplex"]
    if duplex_protocol == "fc":
        caps.append("omni_fc")

    @app.get("/v1/voices")
    async def list_voices() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": n, "object": "voice"} for n in voice_lib.names()]}

    @app.get("/health")
    async def health(response: Response) -> dict[str, Any]:
        active = await pool.active_count()
        upstream_ok = False
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{upstream_http}/health")
                upstream_ok = r.status_code == 200
        except Exception:
            upstream_ok = False
        if not upstream_ok:
            response.status_code = 503
        return {
            "status": "healthy" if upstream_ok else "unhealthy",
            "upstream_ok": upstream_ok,
            "workers": max_sessions,
            "available_workers": max(0, max_sessions - active),
            "active_sessions": active,
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        req_types = ["audio_duplex", "omni_duplex"]
        if duplex_protocol == "fc":
            req_types.append("omni_fc")
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "owned_by": "openbmb",
                    "capabilities": {
                        "modes": ["audio", "omni"],
                        "request_types": req_types,
                    },
                }
            ],
        }

    @app.get("/v1/info")
    async def info() -> dict[str, Any]:
        active = await pool.active_count()
        available = max(0, max_sessions - active)
        workers = [
            {
                "id": f"sglang-slot-{i}",
                "worker_id": f"sglang-slot-{i}",
                "endpoint": upstream_ws,
                "model_id": model_id,
                "gpu_group": "cuda",
                "labels": {"model": model_id, "runtime": "sglang-omni"},
                "capabilities": caps,
                "status": "busy" if i < active else "idle",
            }
            for i in range(max_sessions)
        ]
        return {
            "protocol_version": "5",
            "available_workers": available,
            "queue_length": 0,
            "workers": workers,
            "models": [
                {
                    "model": {
                        "profile_id": model_id,
                        "name": model_id,
                        "model_family": "o5.5",
                        "input_modes": ["audio", "omni"],
                    },
                    "workers": max_sessions,
                    "available": available,
                }
            ],
            "realtime_paths": {
                "audio": f"/v1/realtime?mode=audio&model={model_id}",
                "omni": f"/v1/realtime?mode=omni&model={model_id}",
            },
        }

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        requested = websocket.scope.get("subprotocols") or []
        subprotocol = "map.realtime" if "map.realtime" in requested else None
        await websocket.accept(subprotocol=subprotocol)

        slot_id = await pool.acquire()
        if slot_id is None:
            with contextlib.suppress(Exception):
                await websocket.send_json(_error_payload("server_busy", "All sessions busy"))
                await websocket.close(code=1013)
            return

        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        client_closed = False
        closing = False
        session_closed_sent = False
        seq = 0
        unit_index = 0
        unit_text_parts: list[str] = []
        unit_audio_chunks: list[bytes] = []
        unit_is_listen = False
        upstream = None

        async def send_client(ev: dict[str, Any]) -> bool:
            nonlocal client_closed
            if client_closed:
                return False
            try:
                await websocket.send_json(ev)
                return True
            except Exception:
                client_closed = True
                return False

        try:
            # Wait for client session.init first so we can map instructions/tools/ref_audio.
            init_payload: dict[str, Any] = {}
            while True:
                msg = await asyncio.wait_for(websocket.receive(), timeout=30.0)
                if msg["type"] == "websocket.disconnect":
                    return
                raw = msg.get("text")
                if not raw:
                    continue
                ev = json.loads(raw)
                et = ev.get("type")
                if et == "session.init":
                    init_payload = ev.get("payload") or {}
                    break
                if et == "session.close":
                    await send_client({"type": "session.closed", "session_id": session_id, "reason": "client_closed"})
                    return

            try:
                query_voice = str(websocket.query_params.get("voice") or "")
                query_mode = str(websocket.query_params.get("mode") or "")
                update_ev = _build_session_update(
                    init_payload,
                    default_ref_b64,
                    duplex_protocol,
                    voice_lib=voice_lib,
                    query_voice=query_voice,
                    query_mode=query_mode,
                )
            except ValueError as exc:
                await send_client(_error_payload("invalid_request", str(exc), "client_error"))
                await websocket.close(code=1008)
                return

            upstream = await websockets.connect(
                upstream_ws,
                max_size=None,
                open_timeout=30,
                ping_interval=None,
            )

            # Wait for SGLang session.created -> send session.update -> wait session.updated.
            created_raw = await asyncio.wait_for(upstream.recv(), timeout=30.0)
            created_ev = json.loads(created_raw)
            if created_ev.get("type") == "error":
                await send_client(created_ev)
                return
            if isinstance(created_ev.get("session"), dict) and created_ev["session"].get("id"):
                session_id = str(created_ev["session"]["id"])

            await upstream.send(json.dumps(update_ev))
            while True:
                ack_raw = await asyncio.wait_for(upstream.recv(), timeout=60.0)
                ack = json.loads(ack_raw)
                if ack.get("type") == "session.updated":
                    break
                if ack.get("type") == "error":
                    await send_client(ack)
                    return

            await send_client(
                {
                    "type": "session.created",
                    "session_id": session_id,
                    "mode": init_payload.get("mode") or "full_duplex",
                    "input_mode": init_payload.get("input_mode") or websocket.query_params.get("mode", "audio"),
                }
            )

            async def pump_client() -> None:
                nonlocal client_closed, closing, seq, session_closed_sent
                while True:
                    try:
                        msg = await websocket.receive()
                    except WebSocketDisconnect:
                        client_closed = True
                        return
                    if msg["type"] == "websocket.disconnect":
                        client_closed = True
                        return
                    text = msg.get("text")
                    if not text:
                        continue
                    try:
                        ev = json.loads(text)
                    except json.JSONDecodeError:
                        await send_client(_error_payload("invalid_json", "Invalid JSON", "client_error"))
                        continue
                    et = ev.get("type")
                    if et == "session.close":
                        closing = True
                        reason = str(ev.get("reason") or "client_closed")
                        with contextlib.suppress(Exception):
                            await upstream.send(json.dumps({"type": "sglang.input_audio.end", "event_id": f"end-{uuid.uuid4().hex[:6]}"}))
                            await upstream.send(json.dumps({"type": "session.close", "event_id": f"cls-{uuid.uuid4().hex[:6]}"}))
                        if not session_closed_sent:
                            session_closed_sent = True
                            await send_client({"type": "session.closed", "session_id": session_id, "reason": reason})
                        return

                    fc_out = _extract_tool_output_event(ev)
                    if fc_out is not None:
                        call_id, output = fc_out
                        await upstream.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.create",
                                    "event_id": f"tool-{uuid.uuid4().hex[:8]}",
                                    "item": {
                                        "type": "function_call_output",
                                        "call_id": call_id,
                                        "output": output,
                                    },
                                }
                            )
                        )
                        continue

                    if et == "input.append":
                        inp = ev.get("input") or {}
                        frames = inp.get("video_frames") or []
                        t_unit_ms = unit_index * 1000.0
                        for fi, frame_b64 in enumerate(frames):
                            if not isinstance(frame_b64, str) or not frame_b64:
                                continue
                            # Strip data URI prefix if present
                            if frame_b64.startswith("data:") and "," in frame_b64:
                                frame_b64 = frame_b64.split(",", 1)[1]
                            await upstream.send(
                                json.dumps(
                                    {
                                        "type": "sglang.input_image.append",
                                        "event_id": f"img-{seq}-{fi}",
                                        "image": frame_b64,
                                        "sglang": {"t_ms": t_unit_ms + fi * (1000.0 / max(1, len(frames)))},
                                    }
                                )
                            )
                        audio_b64 = inp.get("audio")
                        if isinstance(audio_b64, str) and audio_b64:
                            pcm16 = _f32_to_pcm16_bytes(audio_b64)
                            offset = 0
                            while offset < len(pcm16):
                                chunk = pcm16[offset : offset + PCM16_CHUNK_BYTES]
                                await upstream.send(
                                    json.dumps(
                                        {
                                            "type": "input_audio_buffer.append",
                                            "event_id": f"aud-{seq}",
                                            "audio": base64.b64encode(chunk).decode("ascii"),
                                            "sglang": {"seq": seq, "t_start_ms": (seq * PCM16_CHUNK_BYTES) / 32.0},
                                        }
                                    )
                                )
                                seq += 1
                                offset += PCM16_CHUNK_BYTES
                        continue

            async def pump_upstream() -> None:
                nonlocal unit_index, unit_is_listen, session_closed_sent
                try:
                    async for raw in upstream:
                        ev = json.loads(raw)
                        et = ev.get("type", "")
                        if et in ("response.output_text.delta", "response.output_audio_transcript.delta"):
                            delta = str(ev.get("delta") or "")
                            if delta:
                                unit_text_parts.append(delta)
                                await send_client(
                                    {
                                        "type": "response.output.delta",
                                        "kind": "text",
                                        "delta": delta,
                                        "text": delta,
                                        "unit_index": unit_index,
                                        "server_send_ts": time.time(),
                                    }
                                )
                        elif et == "response.output_audio.delta":
                            delta_b64 = str(ev.get("delta") or "")
                            if delta_b64:
                                f32 = _pcm16_to_f32_bytes(delta_b64)
                                unit_audio_chunks.append(f32)
                                await send_client(
                                    {
                                        "type": "response.output.delta",
                                        "kind": "audio",
                                        "audio": base64.b64encode(f32).decode("ascii"),
                                        "unit_index": unit_index,
                                        "server_send_ts": time.time(),
                                    }
                                )
                        elif et == "sglang.unit.decision":
                            if ev.get("is_listen"):
                                unit_is_listen = True
                                await send_client(
                                    {
                                        "type": "response.output.delta",
                                        "kind": "listen",
                                        "unit_index": unit_index,
                                        "speak_probability": ev.get("speak_probability"),
                                        "end_of_turn": ev.get("end_of_turn"),
                                        "server_send_ts": time.time(),
                                    }
                                )
                        elif et == "response.function_call_arguments.done":
                            call_id = ev.get("call_id")
                            fn_name = ev.get("name")
                            raw_args = ev.get("arguments")
                            try:
                                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                            except Exception:
                                parsed_args = {}
                            ts_now = time.time()
                            # Emit ModelBest playground FC events (MiniCPM-o-Demo controller.ts)
                            await send_client(
                                {
                                    "type": "response.tool_call.begin",
                                    "tool_call_id": call_id,
                                    "unit_index": unit_index,
                                    "call": {"name": fn_name},
                                    "server_send_ts": ts_now,
                                }
                            )
                            await send_client(
                                {
                                    "type": "response.tool_call.done",
                                    "tool_call_id": call_id,
                                    "unit_index": unit_index,
                                    "call": {"name": fn_name, "arguments": parsed_args},
                                    "server_send_ts": ts_now,
                                }
                            )
                            # Also emit compact delta event for simpler custom clients
                            await send_client(
                                {
                                    "type": "response.output.delta",
                                    "kind": "tool_call",
                                    "call_id": call_id,
                                    "name": fn_name,
                                    "arguments": raw_args,
                                    "unit_index": unit_index,
                                    "server_send_ts": ts_now,
                                }
                            )
                        elif et == "sglang.unit.done":
                            full_text = "".join(unit_text_parts)
                            full_audio = b"".join(unit_audio_chunks)
                            done_ev: dict[str, Any] = {
                                "type": "response.done",
                                "unit_index": unit_index,
                                "text": full_text,
                                "is_listen": unit_is_listen and not full_text and not full_audio,
                                "server_send_ts": time.time(),
                            }
                            if full_audio:
                                done_ev["audio"] = base64.b64encode(full_audio).decode("ascii")
                            await send_client(done_ev)
                            unit_text_parts.clear()
                            unit_audio_chunks.clear()
                            unit_is_listen = False
                            unit_index += 1
                        elif et == "error":
                            await send_client(ev)
                        elif et == "session.closed":
                            session_closed_sent = True
                            await send_client({"type": "session.closed", "session_id": session_id, "reason": ev.get("reason", "upstream_closed")})
                            return
                except ConnectionClosed:
                    pass
                if not closing and not session_closed_sent and not client_closed:
                    session_closed_sent = True
                    await send_client({"type": "session.closed", "session_id": session_id, "reason": "upstream_disconnected"})

            t_client = asyncio.create_task(pump_client())
            t_upstream = asyncio.create_task(pump_upstream())
            done, pending = await asyncio.wait({t_client, t_upstream}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(*done, *pending)
        except Exception as exc:
            logger.exception("session %s failed: %s", session_id, exc)
            if not session_closed_sent and not client_closed:
                await send_client(_error_payload("bridge_error", str(exc)))
        finally:
            if upstream is not None:
                with contextlib.suppress(Exception):
                    await upstream.close()
            await pool.release(slot_id)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8066)
    ap.add_argument("--upstream-http", default=UPSTREAM_HTTP)
    ap.add_argument("--upstream-ws", default=UPSTREAM_WS)
    ap.add_argument("--max-sessions", type=int, default=MAX_SESSIONS)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--duplex-protocol", default=DUPLEX_PROTOCOL)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    default_ref_b64 = _load_default_ref_b64()
    if default_ref_b64:
        logger.info("loaded default reference audio from %s (%d b64 chars)", DEFAULT_REF_AUDIO_PATH, len(default_ref_b64))
    app = create_app(
        upstream_http=args.upstream_http,
        upstream_ws=args.upstream_ws,
        max_sessions=args.max_sessions,
        model_id=args.model_id,
        default_ref_b64=default_ref_b64,
        duplex_protocol=args.duplex_protocol,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
