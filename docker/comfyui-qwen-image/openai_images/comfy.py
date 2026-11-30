"""ComfyUI HTTP client: submit -> poll -> collect -> clean up.

Everything the shim reports about ComfyUI failures is an OpenAIError, so
handlers never see raw aiohttp or transport exceptions:

* graph rejected (HTTP 400 from ``POST /prompt``)  -> 500 ``server_error``
  carrying ComfyUI's own message plus the first node error,
* execution reported failed in history             -> 500 ``execution_error``,
* prompt gone from both history and the queue      -> 500 ``comfy_prompt_vanished``,
* cannot reach ComfyUI                             -> 503 ``comfyui_unavailable`` + Retry-After,
* REQUEST_TIMEOUT_S elapsed                        -> 504 ``timeout`` (after queue-delete + interrupt).

Waiting is history polling at 0.25s. We deliberately do not use ``/ws``: the
websocket preview frames are the only thing it adds (we emit no partial images)
and one socket per request would be another failure mode to clean up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import posixpath
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiohttp

from .config import Config
from .errors import ClientDisconnected, OpenAIError
from .graph import SAVE_NODE

log = logging.getLogger("openai_images.comfy")

POLL_INTERVAL_S = 0.25
MISSING_CHECKS_BEFORE_GONE = 3
TEXT_LIMIT = 400
RETRY_AFTER_S = "5"


def trim(text: str, limit: int = TEXT_LIMIT) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class ComfyClient:
    def __init__(self, session: aiohttp.ClientSession, cfg: Config) -> None:
        self.session = session
        self.cfg = cfg
        self.base = cfg.comfy_url.rstrip("/")

    # ---------------------------------------------------------------- plumbing
    def _url(self, path: str) -> str:
        return f"{self.base}{path}"

    async def _request(self, method: str, path: str, **kwargs: Any) -> tuple[int, bytes]:
        """One HTTP round trip to ComfyUI; a socket error is never 'the model failed'.

        ClientDisconnected is the caller hanging up, not ComfyUI being down, so
        it is re-raised instead of being mapped to 503.
        """
        try:
            async with self.session.request(method, self._url(path), **kwargs) as resp:
                return resp.status, await resp.read()
        except ClientDisconnected:
            raise
        except (TimeoutError, aiohttp.ClientError) as exc:
            raise OpenAIError.comfy_unavailable(
                f"Could not reach ComfyUI at {self.base}: {trim(str(exc), 160)}"
            ) from exc

    async def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        """JSON round-trip. Anything but '200 + JSON' from ComfyUI is a 503.

        ``/history/{id}`` may 404 on some builds while the prompt is still
        queued; that reads as 'not finished yet', not 'unavailable'.
        """
        status, payload = await self._request(method, path, **kwargs)
        if status != 200:
            if status == 404 and path.startswith("/history/"):
                return {}
            raise OpenAIError.comfy_unavailable(
                f"ComfyUI answered {method} {path} with HTTP {status}: "
                f"{trim(payload.decode('utf-8', 'replace'), 160)}"
            )
        if not payload:
            return {}
        try:
            return json.loads(payload)
        except ValueError:
            raise OpenAIError.comfy_unavailable(
                f"ComfyUI answered {method} {path} with a body that is not JSON."
            ) from None

    async def system_stats(self) -> Any:
        """Returns the stats document; raises 503 if ComfyUI is not answering."""
        return await self._json("GET", "/system_stats")

    # ---------------------------------------------------------------- submit
    async def submit(self, graph: dict[str, dict[str, Any]], client_id: str) -> str:
        """Queue one prompt. 200 -> prompt_id; ComfyUI's own 400 body becomes our 500."""
        status, payload = await self._request("POST", "/prompt", json={"prompt": graph, "client_id": client_id})
        try:
            body = json.loads(payload or b"{}")
        except ValueError:
            body = None
        if status == 200:
            prompt_id = body.get("prompt_id") if isinstance(body, dict) else None
            if not isinstance(prompt_id, str) or not prompt_id:
                raise OpenAIError.server(
                    "ComfyUI accepted the graph but answered "
                    + ("with no prompt_id." if isinstance(body, dict) else "with a body that is not a JSON object."),
                    "comfy_no_prompt_id",
                )
            return prompt_id
        if status == 400 and isinstance(body, dict):
            raise _graph_rejected(body)
        raise OpenAIError.server(
            f"ComfyUI returned HTTP {status} while queueing the graph: {trim(payload.decode('utf-8', 'replace'))}",
            "comfy_graph_rejected",
        )

    # ------------------------------------------------------------------ wait
    async def queue_ids(self) -> tuple[list[str], list[str]]:
        body = await self._json("GET", "/queue")
        return _queue_prompt_ids(body.get("queue_running")), _queue_prompt_ids(body.get("queue_pending"))

    async def wait_for_done(
        self,
        prompt_id: str,
        deadline: float,
        connection_alive: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Poll history until this prompt has an entry, then validate its status."""
        missing = 0
        entry: dict[str, Any] | None = None
        while entry is None:
            if connection_alive is not None and not connection_alive():
                raise ClientDisconnected()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise _SENTINEL_TIMEOUT
            body = await self._json("GET", f"/history/{prompt_id}")
            history = body if isinstance(body, dict) else {}
            candidate = history.get(prompt_id)
            if isinstance(candidate, dict):
                entry = candidate
                break
            running, pending = await self.queue_ids()
            if prompt_id in running or prompt_id in pending:
                missing = 0
            else:
                missing += 1
                if missing >= MISSING_CHECKS_BEFORE_GONE:
                    raise OpenAIError.server(
                        f"ComfyUI dropped prompt {prompt_id} from both its queue and its history "
                        "without producing a result.",
                        "comfy_prompt_vanished",
                    )
            await asyncio.sleep(min(POLL_INTERVAL_S, max(0.005, remaining)))

        status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
        status_str = status.get("status_str")
        if status_str != "success":
            raise OpenAIError.server(_execution_error_message(status, status_str), "execution_error")
        return entry

    # ---------------------------------------------------------------- collect
    async def collect_images(self, entry: dict[str, Any], prompt_id: str) -> list[bytes]:
        outputs = entry.get("outputs") if isinstance(entry.get("outputs"), dict) else {}
        saved = outputs.get(SAVE_NODE) if isinstance(outputs.get(SAVE_NODE), dict) else {}
        items = saved.get("images") if isinstance(saved.get("images"), list) else []
        images: list[bytes] = []
        for item in items:
            if not isinstance(item, dict) or item.get("type", "output") != "output":
                continue
            filename = item.get("filename")
            if not isinstance(filename, str) or not filename:
                continue
            subfolder = item.get("subfolder") or ""
            images.append(await self._read_output(filename, subfolder, prompt_id))
        if not images:
            raise OpenAIError.server(
                f"ComfyUI finished prompt {prompt_id} without writing any output image.",
                "comfy_no_output",
            )
        return images

    async def _read_output(self, filename: str, subfolder: str, prompt_id: str) -> bytes:
        path = _safe_output_path(self.cfg.output_dir, subfolder, filename)
        raw: bytes | None = None
        if path is not None:
            try:
                raw = path.read_bytes()
            except OSError:
                raw = None
            else:
                # Shared volume: ComfyUI's /output is ours to clean, and nobody
                # else does it (a documented failure mode of the shims we read).
                try:
                    path.unlink(missing_ok=True)
                except OSError:  # pragma: no cover
                    log.warning("could not delete %s", path)
        if raw is None:
            raw = await self._view(filename, subfolder)
        if raw is None:
            raise OpenAIError.server(
                f"ComfyUI reported output {subfolder}/{filename} for prompt {prompt_id} but the file "
                "was not on the shared volume and GET /view did not serve it.",
                "comfy_output_missing",
            )
        return raw

    async def _view(self, filename: str, subfolder: str) -> bytes | None:
        try:
            async with self.session.get(
                self._url("/view"),
                params={"filename": filename, "subfolder": subfolder, "type": "output"},
            ) as resp:
                if resp.status != 200:
                    return None
                return await resp.read()
        except (TimeoutError, aiohttp.ClientError):
            return None

    # ----------------------------------------------------------------- abort
    async def abort(self, prompt_id: str) -> None:
        """Best-effort cancel: drop from the queue, interrupt if it is running."""
        try:
            running, _pending = await self.queue_ids()
            was_running = prompt_id in running
            await self.session.post(self._url("/queue"), json={"delete": [prompt_id]})
            if was_running:
                # Targeted interrupt (ComfyUI >= 0.4x): a no-op unless THIS prompt is the running one, so a
                # race with the queue never kills another caller's image.
                await self.session.post(self._url("/interrupt"), json={"prompt_id": prompt_id})
        except Exception:
            log.debug("could not cancel prompt %s", prompt_id, exc_info=True)


class ComfyTimeout(Exception):
    """Internal marker: REQUEST_TIMEOUT_S elapsed while waiting for ComfyUI.

    The caller owns the prompt id, so the caller cancels it and turns this into
    the spec-shaped 504.
    """


_SENTINEL_TIMEOUT = ComfyTimeout()


def _queue_prompt_ids(entries: Any) -> list[str]:
    """Queue rows are ``[number, prompt_id, workflow, server_sn, prompt_inputs]``."""
    ids: list[str] = []
    if isinstance(entries, list):
        for row in entries:
            if isinstance(row, (list, tuple)) and len(row) > 1 and isinstance(row[1], str):
                ids.append(row[1])
    return ids


def _graph_rejected(body: dict[str, Any]) -> OpenAIError:
    error = body.get("error")
    parts: list[str] = []
    if isinstance(error, dict):
        message = error.get("message") or error.get("type")
        if message:
            parts.append(str(message))
    elif isinstance(error, str) and error:
        parts.append(error)
    node_errors = body.get("node_errors")
    if isinstance(node_errors, dict):
        for node_id in sorted(node_errors):
            entry = node_errors[node_id]
            errors = entry.get("errors") if isinstance(entry, dict) else None
            if not isinstance(errors, list) or not errors:
                continue
            first = errors[0] if isinstance(errors[0], dict) else {}
            detail = ", ".join(
                str(x) for x in (first.get("message") or "", first.get("details") or "") if x
            )
            class_type = entry.get("class_type") if isinstance(entry, dict) else None
            parts.append(f"node {node_id} ({class_type or '?'}): {detail or trim(json.dumps(first))}")
            break
    message = trim(" - ".join(parts)) or "ComfyUI rejected the workflow graph."
    return OpenAIError.server(f"ComfyUI rejected the graph: {message}", "comfy_graph_rejected")


def _execution_error_message(status: dict[str, Any], status_str: Any) -> str:
    for message in reversed(status.get("messages") or []):
        if isinstance(message, (list, tuple)) and len(message) >= 2 and message[0] == "execution_error":
            detail = message[1] if isinstance(message[1], dict) else {}
            text = detail.get("exception_message") or detail.get("exception_type") or ""
            node = detail.get("node_id")
            if text:
                return trim(f"ComfyUI failed while rendering{' node ' + str(node) if node else ''}: {text}")
    return trim(
        "ComfyUI reported an unsuccessful execution status "
        f"({status_str if status_str is not None else 'missing'}).",
    )


def _safe_output_path(output_dir: str, subfolder: str, filename: str) -> Path | None:
    """Resolve a ComfyUI-reported output path, refusing anything but a plain child.

    ``subfolder`` is "" or slash-separated (SaveImage splits its filename_prefix);
    ``filename`` must be a bare name. ComfyUI is a trusted peer, but our process
    also runs with write access to both dirs, so a hostile-looking name from a
    buggy or compromised upstream must not become an arbitrary read/delete.
    """
    base = Path(output_dir)
    bare = str(filename).replace("\\", "/")
    if not filename or "/" in bare or bare != Path(bare).name:
        log.warning("refusing suspicious output filename %r", filename)
        return None
    folder = str(subfolder).replace("\\", "/")
    if folder:
        parts = posixpath.normpath(folder).split("/")
        if posixpath.isabs(folder) or ".." in parts or "" in parts or folder == ".":
            log.warning("refusing suspicious output subfolder %r", subfolder)
            return None
    else:
        parts = []
    try:
        resolved = (base / Path(*parts) / filename).resolve()
    except OSError:  # pragma: no cover
        return None
    return resolved if resolved.is_relative_to(base.resolve()) else None
