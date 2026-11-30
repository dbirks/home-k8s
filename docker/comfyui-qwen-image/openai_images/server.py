"""aiohttp routes for the OpenAI Images surface, plus the generate/edit pipeline.

Endpoints
    GET  /healthz                     liveness, gated on ComfyUI /system_stats
    GET  /v1/models                   one model (+ aliases accepted, not listed)
    GET  /v1/models/{model}
    POST /v1/images/generations       application/json
    POST /v1/images/edits             multipart/form-data or application/json
    POST /v1/images/variations        410 endpoint_retired (the real API retired it)

Anything else 404s with the OpenAI envelope, and every response - success, 4xx,
5xx, unrouted - carries ``x-request-id``.
"""

from __future__ import annotations

import asyncio
import binascii
import json
import logging
import re
import time
import uuid
from base64 import b64decode
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import web
from PIL import Image

from . import graph as graphs
from .comfy import ComfyClient, ComfyTimeout
from .config import MAX_DATA_URL_CHARS, MAX_INPUT_IMAGES, Config
from .errors import (
    REQ_ID_HEADER,
    REQ_ID_KEY,
    ClientDisconnected,
    OpenAIError,
    make_middleware_chain,
)
from .images import InputFiles, b64_json, decode_input_image, encode_output, open_image
from .params import ImageParams, parse_multipart_fields, parse_params

log = logging.getLogger("openai_images")

# A JSON edit body is base64 text we must buffer whole: 16 data URLs at the
# spec's 20 MiB each, plus slack for the rest of the document.
MAX_JSON_BODY_BYTES = MAX_INPUT_IMAGES * (MAX_DATA_URL_CHARS + 1024)

_APP_KEY = getattr(web, "AppKey", None)
CONFIG_KEY = _APP_KEY("config", Config) if _APP_KEY else "config"
COMFY_KEY = _APP_KEY("comfy", object) if _APP_KEY else "comfy"
MAX_SEED = 2**63 - 1
DATA_URL_RE = re.compile(r"^data:image/(?P<subtype>png|jpeg|jpg|webp);base64,(?P<data>[A-Za-z0-9+/=\s]+)$")
SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}
STREAM_EVENT = {"generation": "image_generation.completed", "edit": "image_edit.completed"}


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------
def create_app(cfg: Config | None = None) -> web.Application:
    cfg = cfg or Config.from_env()
    app = web.Application(middlewares=make_middleware_chain(cfg), client_max_size=cfg.max_body_bytes)
    app[CONFIG_KEY] = cfg

    async def _startup(_app: web.Application) -> None:
        import aiohttp

        _app[COMFY_KEY] = ComfyClient(
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=10.0, sock_read=120.0)),
            cfg,
        )

    async def _cleanup(_app: web.Application) -> None:
        client: ComfyClient | None = _app.get(COMFY_KEY)
        if client is not None:
            await client.session.close()

    app.on_startup.append(_startup)
    app.on_cleanup.append(_cleanup)

    app.router.add_get("/healthz", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/v1/models/{model_id}", handle_model)
    app.router.add_post("/v1/images/generations", handle_generations)
    app.router.add_post("/v1/images/edits", handle_edits)
    app.router.add_post("/v1/images/variations", handle_variations)
    return app


def run(cfg: Config | None = None) -> None:  # pragma: no cover - entry point
    cfg = cfg or Config.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    web.run_app(create_app(cfg), host=cfg.listen_host, port=cfg.listen_port, print=None)


# --------------------------------------------------------------------------
# simple endpoints
# --------------------------------------------------------------------------
def model_object(cfg: Config) -> dict[str, Any]:
    return {"id": cfg.model_id, "object": "model", "created": cfg.started_at, "owned_by": "home-k8s"}


async def handle_health(request: web.Request) -> web.Response:
    client: ComfyClient = request.app[COMFY_KEY]
    await client.system_stats()  # raises 503 comfy_unavailable with Retry-After
    return web.json_response({"status": "ok"}, dumps=_dumps)


async def handle_models(request: web.Request) -> web.Response:
    cfg: Config = request.app[CONFIG_KEY]
    return web.json_response({"object": "list", "data": [model_object(cfg)]}, dumps=_dumps)


async def handle_model(request: web.Request) -> web.Response:
    cfg: Config = request.app[CONFIG_KEY]
    model_id = request.match_info["model_id"]
    if model_id not in cfg.known_models:
        raise OpenAIError.model_not_found(model_id)
    return web.json_response(model_object(cfg), dumps=_dumps)


async def handle_variations(request: web.Request) -> web.Response:
    raise OpenAIError.gone(
        "The /v1/images/variations endpoint is retired and no longer available. "
        "Use /v1/images/edits with the original image as the reference.",
        "endpoint_retired",
    )


# --------------------------------------------------------------------------
# request bodies
# --------------------------------------------------------------------------
def _require_json_content(request: web.Request) -> None:
    if request.content_type != "application/json":
        raise OpenAIError.invalid_request(
            f"Expected content type 'application/json' but received {request.content_type or 'none'!r}.",
            None,
        )


CHUNK = 65536


async def _read_limited(request: web.Request, limit: int) -> bytes:
    """Read the request body without ever buffering more than ``limit`` bytes.

    Content-Length is a claim, not a fact, and a chunked body has none, so the
    only honest check is the one we do while reading. The remainder is drained
    (and discarded) so the keep-alive connection stays in sync.
    """
    chunks: list[bytes] = []
    total = 0
    overflow = False
    while True:
        chunk = await request.content.read(CHUNK)
        if not chunk:
            break
        if not overflow:
            total += len(chunk)
            if total > limit:
                overflow = True
                chunks.clear()
            else:
                chunks.append(chunk)
    if overflow:
        raise OpenAIError.too_large(
            f"Request body is larger than the {limit} byte limit for JSON image requests. "
            "Send reference images as multipart/form-data uploads, or shrink them.",
            None,
        )
    return b"".join(chunks)


async def _read_json(request: web.Request) -> dict[str, Any]:
    """JSON bodies are buffered whole, so they get their own (smaller) cap.

    The app-wide client_max_size is sized for the multipart worst case (16
    references streaming past us at a time each); a JSON body is base64 text
    with no such streaming, so 16 data URLs plus slack is the honest ceiling.
    """
    cfg: Config = request.app[CONFIG_KEY]
    _require_json_content(request)
    raw = await _read_limited(request, min(cfg.max_body_bytes, MAX_JSON_BODY_BYTES))
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise OpenAIError.invalid_request("Request body must be a JSON object.", None)
    return payload


async def _read_multipart(request: web.Request) -> tuple[dict[str, str], list[Image.Image]]:
    """Collect text fields and reference images from a multipart edit body.

    Accepts the single ``image`` spelling *and* the repeated ``image[]`` spelling
    the official SDK emits whenever a list is passed (even a list of one), and
    concatenates both in arrival order.
    """
    if request.content_type != "multipart/form-data":
        raise OpenAIError.invalid_request(
            f"Expected content type 'multipart/form-data' or 'application/json' but received "
            f"{request.content_type or 'none'!r}.",
            None,
        )
    fields: dict[str, str] = {}
    images: list[Image.Image] = []
    reader = await request.multipart()
    async for part in reader:
        name = part.name or ""
        if name in ("mask", "markup"):
            raise OpenAIError.invalid_request(
                f"Invalid parameter: '{name}' is not supported: this model edits from reference "
                "images without inpainting."
                if name == "mask"
                else f"Invalid parameter: '{name}' is not supported by this model.",
                name,
            )
        if name in ("image", "image[]"):
            if part.filename is None:
                raise OpenAIError.invalid_request(
                    f"Form field '{name}' must be a file upload, not text.", "image"
                )
            if len(images) >= MAX_INPUT_IMAGES:
                raise OpenAIError.invalid_request(
                    f"Invalid input: at most {MAX_INPUT_IMAGES} images may be provided.", "image"
                )
            raw = await part.read()
            images.append(
                decode_input_image(raw, index=len(images), source=f"upload '{name}'", param="image")
            )
            continue
        if name not in fields:  # first value wins for repeated text fields
            fields[name] = await part.text()
    return fields, images


def _parse_json_images(payload: dict[str, Any]) -> list[Image.Image]:
    """``images: [{"image_url": "data:image/png;base64,..."}]`` -> decoded images."""
    if "images" not in payload:
        raise OpenAIError.invalid_request("Missing required parameter: 'images'.", "images")
    items = payload["images"]
    if not isinstance(items, list):
        raise OpenAIError.invalid_request("Expected 'images' to be an array of image references.", "images")
    if not 1 <= len(items) <= MAX_INPUT_IMAGES:
        raise OpenAIError.invalid_request(
            f"Invalid input: 'images' must contain between 1 and {MAX_INPUT_IMAGES} entries, got {len(items)}.",
            "images",
        )
    images: list[Image.Image] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}]' must be an object with exactly one of "
                "'image_url' or 'file_id'.",
                "images",
            )
        unknown = sorted(set(item) - {"image_url", "file_id"})
        if unknown:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}]' has unsupported keys {unknown}.", "images"
            )
        has_url, has_file = "image_url" in item, "file_id" in item
        if has_url == has_file:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}]' must provide exactly one of 'image_url' or 'file_id'.",
                "images",
            )
        if has_file:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}].file_id' is not supported - only base64 data URLs are "
                "supported, and this server never fetches remote URLs.",
                "images",
            )
        url = item["image_url"]
        if not isinstance(url, str) or not url:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}].image_url' must be a non-empty string.", "images"
            )
        if len(url) > MAX_DATA_URL_CHARS:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}].image_url' exceeds the {MAX_DATA_URL_CHARS} character limit.",
                "images",
            )
        match = DATA_URL_RE.match(url)
        if match is None:
            hint = (
                " only base64 data URLs are supported (remote URLs are never fetched)."
                if re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I)
                else " expected a 'data:image/<png|jpeg|webp>;base64,...' URL."
            )
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}].image_url'{hint}", "images"
            )
        try:
            raw = b64decode(match.group("data"), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise OpenAIError.invalid_request(
                f"Invalid input: 'images[{index}].image_url' is not valid base64 ({exc}).", "images"
            ) from exc
        images.append(
            decode_input_image(raw, index=index, source=f"images[{index}].image_url", param="images")
        )
    return images


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------
ImageCallback = Callable[[int, bytes, tuple[int, int]], Awaitable[None]]


def _connection_alive(request: web.Request) -> bool:
    """False once the peer has closed: aiohttp itself uses this to mean 'cannot write'.

    aiohttp does not reliably cancel a handler that is only awaiting an upstream
    poll, so we look at the transport on every poll and cancel ComfyUI ourselves.
    """
    transport = request.transport
    return transport is not None and not transport.is_closing()


async def _render(
    request: web.Request,
    cfg: Config,
    client: ComfyClient,
    params: ImageParams,
    request_id: str,
    names: list[str],
    on_image: ImageCallback,
) -> None:
    """Render params.n images, one ComfyUI prompt each, and hand them to ``on_image``.

    ``n>1`` is n sequential single-image prompts rather than a batch because a
    32 GB card cannot hold a batch of this model's latents plus activations.
    """
    kind = "edit" if names else "generation"
    deadline = asyncio.get_running_loop().time() + cfg.request_timeout_s
    pending: str | None = None

    async def cancel_pending() -> None:
        nonlocal pending
        if pending is None:
            return
        prompt_id, pending = pending, None
        # shield: when we are here because the *client* went away, this task is
        # already cancelled and another cancellation would kill the cleanup.
        try:
            await asyncio.shield(asyncio.ensure_future(client.abort(prompt_id)))
        except asyncio.CancelledError:
            log.info("client disconnected; cancelling ComfyUI prompt %s in the background", prompt_id)

    try:
        for index in range(params.n):
            seed = (params.seed + index) % (MAX_SEED + 1)
            prefix = graphs.save_prefix(request_id, index)
            if kind == "edit":
                prompt = graphs.edit_graph(
                    cfg,
                    prompt=params.prompt,
                    image_names=names,
                    seed=seed,
                    prefix=prefix,
                    width=params.width,
                    height=params.height,
                )
            else:
                assert params.width and params.height
                prompt = graphs.generation_graph(
                    cfg,
                    prompt=params.prompt,
                    width=params.width,
                    height=params.height,
                    seed=seed,
                    prefix=prefix,
                )
            if not _connection_alive(request):
                raise ClientDisconnected()
            prompt_id = await client.submit(prompt, str(uuid.uuid4()))
            pending = prompt_id
            try:
                entry = await client.wait_for_done(prompt_id, deadline, lambda: _connection_alive(request))
                raw = await client.collect_images(entry, prompt_id)
            except ComfyTimeout:
                pending = None
                await client.abort(prompt_id)
                raise OpenAIError.timeout(cfg.request_timeout_s) from None
            pending = None
            try:
                image = open_image(raw[0])
            except ValueError as exc:
                raise OpenAIError.server(
                    f"ComfyUI produced output for prompt {prompt_id} that is not a readable image ({exc}).",
                    "comfy_output_invalid",
                ) from exc
            encoded = encode_output(image, params.output_format, params.output_compression)
            await on_image(index, encoded, (image.width, image.height))
    except (asyncio.CancelledError, ClientDisconnected):
        await cancel_pending()
        raise
    except OpenAIError:
        await cancel_pending()
        raise
    except ComfyTimeout:  # pragma: no cover - only raised inside wait_for_done
        await cancel_pending()
        raise OpenAIError.timeout(cfg.request_timeout_s) from None


async def _generate(request: web.Request, params: ImageParams, references: list[Image.Image]) -> web.StreamResponse:
    cfg: Config = request.app[CONFIG_KEY]
    client: ComfyClient = request.app[COMFY_KEY]
    request_id = request[REQ_ID_KEY]
    names: list[str] = []
    files = InputFiles(cfg.input_dir, request_id)
    if references:
        names = files.write(references)
    try:
        if not params.stream:
            collected: list[dict[str, Any]] = []
            sizes: list[tuple[int, int]] = []

            async def gather(_i: int, encoded: bytes, size: tuple[int, int]) -> None:
                collected.append({"b64_json": b64_json(encoded)})
                sizes.append(size)

            await _render(request, cfg, client, params, request_id, names, gather)
            if not collected:  # pragma: no cover - _render raises first
                raise OpenAIError.server("Rendering produced no images.", "comfy_no_output")
            width, height = sizes[0]
            if len(set(sizes)) > 1:
                log.warning("request %s produced mixed sizes %s", request_id, sizes)
            body = {
                "created": int(time.time()),
                "data": collected,
                "background": params.background,
                "output_format": params.output_format,
                "quality": params.quality,
                "size": f"{width}x{height}",
            }
            return web.json_response(body, dumps=_dumps)
        return await _stream(request, cfg, client, params, request_id, names)
    except ClientDisconnected:
        log.info("request %s: client hung up, ComfyUI prompt cancelled", request_id)
        return web.Response(status=499, text="")  # nobody is listening to claim otherwise
    finally:
        files.cleanup()


def _sse(event: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {_dumps(payload)}\n\n".encode()


async def _stream(
    request: web.Request,
    cfg: Config,
    client: ComfyClient,
    params: ImageParams,
    request_id: str,
    names: list[str],
) -> web.StreamResponse:
    event = STREAM_EVENT["edit" if names else "generation"]
    response = web.StreamResponse(status=200, headers=dict(SSE_HEADERS))
    response.headers[REQ_ID_HEADER] = request_id
    await response.prepare(request)

    async def emit(index: int, encoded: bytes, size: tuple[int, int]) -> None:
        payload = {
            "type": event,
            "b64_json": b64_json(encoded),
            "created_at": int(time.time()),
            "size": f"{size[0]}x{size[1]}",
            "quality": params.quality,
            "background": params.background,
            "output_format": params.output_format,
            # usage is REQUIRED on completed events; this is local GPU time, so
            # every counter is a real zero (never a partial object, which trips
            # strict SDK clients).
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
            },
        }
        if params.safety_identifier:
            payload["safety_identifier"] = params.safety_identifier
        await response.write(_sse(event, payload))

    try:
        await _render(request, cfg, client, params, request_id, names, emit)
    except ClientDisconnected:
        log.info("request %s: client hung up mid-stream, ComfyUI prompt cancelled", request_id)
    except OpenAIError as exc:
        # The stream already started, so a 4xx/5xx status is impossible now.
        await _safe_write(response, _sse("error", {"type": "error", "error": exc.body()["error"]}))
    except Exception:
        log.exception("unexpected failure while streaming %s", request_id)
        wrapped = OpenAIError.server("The image server encountered an internal error.", "internal_error")
        await _safe_write(response, _sse("error", {"type": "error", "error": wrapped.body()["error"]}))
    # No [DONE] sentinel: the spec's stream ends after the final completed event.
    try:
        await response.write_eof()
    except (ConnectionResetError, RuntimeError):  # pragma: no cover
        log.debug("client went away before the stream closed")
    return response


async def _safe_write(response: web.StreamResponse, data: bytes) -> None:
    try:
        await response.write(data)
    except (ConnectionResetError, RuntimeError):  # pragma: no cover - client already gone
        log.debug("could not deliver the error event; client disconnected")


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------
async def handle_generations(request: web.Request) -> web.StreamResponse:
    cfg: Config = request.app[CONFIG_KEY]
    payload = await _read_json(request)
    params = parse_params(payload, cfg, kind="generation")
    return await _generate(request, params, [])


async def handle_edits(request: web.Request) -> web.StreamResponse:
    cfg: Config = request.app[CONFIG_KEY]
    if request.content_type == "application/json":
        payload = await _read_json(request)
        params = parse_params(payload, cfg, kind="edit")
        references = _parse_json_images(payload)
    else:
        fields, references = await _read_multipart(request)
        if not references:
            raise OpenAIError.invalid_request(
                "Missing required parameter: 'image' (send it as a file part named 'image' or 'image[]').",
                "image",
            )
        params = parse_multipart_fields(fields, cfg)
    return await _generate(request, params, references)
