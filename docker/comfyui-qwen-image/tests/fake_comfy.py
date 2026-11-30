"""A minimal stand-in for headless ComfyUI's HTTP API, for tests only.

Implements ``POST /prompt``, ``GET /history/{id}``, ``GET /queue``,
``POST /queue`` (``{"delete": [...]}``), ``POST /interrupt``, ``GET /view`` and
``GET /system_stats``. "Rendering" means writing a solid-colour PNG whose size
comes from the graph itself: the EmptyLatentImage when there is one, otherwise
the (16-rounded) size of the first LoadImage file - which is exactly the
size-``auto`` behaviour the shim is supposed to rely on.

Failure modes are selectable at runtime via ``mode``:
    success | validation_error | execution_error | hang | vanished
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web
from PIL import Image

MODES = ("success", "validation_error", "execution_error", "hang", "vanished")
SAVE_NODE = "8"


class FakeComfy:
    def __init__(self, input_dir: Path, output_dir: Path, mode: str = "success", delay_s: float = 0.0) -> None:
        assert mode in MODES, mode
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.mode = mode
        # publish history only after delay_s, with the prompt "running" until then
        self.delay_s = delay_s
        self.stats_status = 200
        # what the shim did, for assertions
        self.graphs: list[dict[str, Any]] = []
        self.client_ids: list[str] = []
        self.prompt_ids: list[str] = []
        self.running: list[str] = []
        self.pending: list[str] = []
        self.deleted: list[str] = []
        self.interrupts = 0
        self.submits = 0
        self.history_calls = 0
        self.view_calls = 0
        self.opened_inputs: list[str] = []
        self.render_sizes: list[tuple[int, int]] = []
        self.history: dict[str, Any] = {}
        self.served_bytes: dict[str, bytes] = {}
        # the error the fake returns in validation_error mode (ComfyUI's shape)
        self.validation_body = {
            "error": {
                "type": "invalid_prompt",
                "message": "Value not in input_graph",
                "details": None,
                "extra_info": {},
            },
            "node_errors": {
                "4": {
                    "errors": [
                        {
                            "type": "value_not_in_list",
                            "message": "value not in list",
                            "details": 'resolution: "1025" not in list',
                            "extra_info": {"input_name": "resolution"},
                        }
                    ],
                    "dependent_outputs": ["8"],
                    "class_type": "TextEncodeQwenImage21",
                }
            },
        }
        self.execution_message = "CUDA out of memory while decoding (fake)"

    # ------------------------------------------------------------------ api
    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/prompt", self._prompt)
        app.router.add_get("/history", self._history_all)
        app.router.add_get("/history/{prompt_id}", self._history_one)
        app.router.add_get("/queue", self._queue)
        app.router.add_post("/queue", self._queue_post)
        app.router.add_post("/interrupt", self._interrupt)
        app.router.add_get("/view", self._view)
        app.router.add_get("/system_stats", self._system_stats)
        return app

    # ------------------------------------------------------------- handlers
    async def _prompt(self, request: web.Request) -> web.Response:
        self.submits += 1
        body = await request.json()
        graph = body.get("prompt")
        if not isinstance(graph, dict):
            return web.json_response({"error": "missing prompt"}, status=400)
        self.graphs.append(graph)
        self.client_ids.append(body.get("client_id"))
        if self.mode == "validation_error":
            return web.json_response(self.validation_body, status=400)
        prompt_id = uuid.uuid4().hex
        self.prompt_ids.append(prompt_id)
        if self.mode == "vanished":
            return web.json_response({"prompt_id": prompt_id, "number": self.submits, "node_errors": {}})
        if self.mode == "hang":
            self.running.append(prompt_id)
            return web.json_response({"prompt_id": prompt_id, "number": self.submits, "node_errors": {}})
        if self.mode == "execution_error":
            self.history[prompt_id] = {
                "prompt": [self.submits, prompt_id, graph, {}, ""],
                "outputs": {},
                "status": {
                    "status_str": "error",
                    "completed": False,
                    "messages": [
                        ["execution_start", {"prompt_id": prompt_id}],
                        [
                            "execution_error",
                            {
                                "exception_message": self.execution_message,
                                "exception_type": "OutOfMemoryError",
                                "traceback": ["fake"],
                                "current_node": None,
                                "node_id": "7",
                                "node_type": "VAEDecode",
                            },
                        ],
                    ],
                },
            }
            return web.json_response({"prompt_id": prompt_id, "number": self.submits, "node_errors": {}})
        # success: render now, publish history now (or later, when delay_s is set)
        images = self._render(prompt_id, graph)
        entry = {
            "prompt": [self.submits, prompt_id, graph, {}, ""],
            "outputs": {SAVE_NODE: {"images": images}},
            "status": {
                "status_str": "success",
                "completed": True,
                "messages": [["execution_success", {}]],
            },
        }
        if self.delay_s:
            self.running.append(prompt_id)

            def publish() -> None:
                self.history[prompt_id] = entry
                if prompt_id in self.running:
                    self.running.remove(prompt_id)

            asyncio.get_running_loop().call_later(self.delay_s, publish)
        else:
            self.history[prompt_id] = entry
        return web.json_response({"prompt_id": prompt_id, "number": self.submits, "node_errors": {}})

    def _render(self, prompt_id: str, graph: dict[str, Any]) -> list[dict[str, str]]:
        width, height = self._latent_size(graph)
        prefix = self._save_prefix(graph)
        subfolder, base = (prefix.rsplit("/", 1) + [""])[:2] if "/" in prefix else ("", prefix)  # noqa: RUF005
        filename = f"{base}_00001_.png"
        target = self.output_dir / subfolder / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), (0x42, 0x8d, 0x3f)).save(target, "PNG")
        self.render_sizes.append((width, height))
        return [{"filename": filename, "subfolder": subfolder, "type": "output"}]

    def _latent_size(self, graph: dict[str, Any]) -> tuple[int, int]:
        for node in graph.values():
            if node.get("class_type") == "EmptyLatentImage":
                inputs = node.get("inputs", {})
                return int(inputs["width"]), int(inputs["height"])
        # size "auto": the encoder's latent output takes the first reference image's size
        load_nodes = sorted(
            (nid, n) for nid, n in graph.items() if n.get("class_type") == "LoadImage"
        )
        if not load_nodes:
            raise AssertionError("fake graph has neither EmptyLatentImage nor LoadImage")
        name = load_nodes[0][1]["inputs"]["image"]
        path = self.input_dir / name
        self.opened_inputs.append(name)
        with Image.open(path) as img:
            width, height = img.size
        return max(16, width - width % 16), max(16, height - height % 16)

    @staticmethod
    def _save_prefix(graph: dict[str, Any]) -> str:
        node = graph.get(SAVE_NODE)
        if node is None or node.get("class_type") != "SaveImage":
            raise AssertionError("fake graph has no SaveImage in node 8")
        return str(node["inputs"]["filename_prefix"])

    async def _history_all(self, request: web.Request) -> web.Response:
        return web.json_response(self.history)

    async def _history_one(self, request: web.Request) -> web.Response:
        self.history_calls += 1
        prompt_id = request.match_info["prompt_id"]
        if prompt_id in self.history:
            return web.json_response({prompt_id: self.history[prompt_id]})
        return web.json_response({})

    async def _queue(self, request: web.Request) -> web.Response:
        def row(prompt_id: str) -> list[Any]:
            return [1, prompt_id, {}, "fake-client", [None, None, []]]

        return web.json_response(
            {
                "queue_running": [row(pid) for pid in self.running],
                "queue_pending": [row(pid) for pid in self.pending],
                "queue_changed": True,
            }
        )

    async def _queue_post(self, request: web.Request) -> web.Response:
        body = await request.json()
        for prompt_id in body.get("delete") or []:
            self.deleted.append(prompt_id)
            for bucket in (self.running, self.pending):
                if prompt_id in bucket:
                    bucket.remove(prompt_id)
        return web.json_response({"delete": list(self.deleted)})

    async def _interrupt(self, request: web.Request) -> web.Response:
        self.interrupts += 1
        return web.json_response({})

    async def _view(self, request: web.Request) -> web.Response:
        self.view_calls += 1
        filename = request.query.get("filename", "")
        subfolder = request.query.get("subfolder", "")
        if request.query.get("type", "output") != "output":
            return web.Response(status=404, text="wrong type")
        path = self.output_dir / subfolder / filename
        if not path.is_file():
            return web.Response(status=404, text="File not found")
        return web.Response(body=path.read_bytes(), content_type="image/png")

    async def _system_stats(self, request: web.Request) -> web.Response:
        if self.stats_status != 200:
            return web.Response(status=self.stats_status, text="stats unavailable")
        return web.json_response(
            {
                "system": {"os": "posix", "python_version": "3.12", "comfyui_version": "0.46.0-fake"},
                "devices": [{"name": "cuda:0", "type": "cuda", "vram_total": 34359738368}],
            }
        )

    # ------------------------------------------------------------- helpers
    def node(self, call_index: int, node_id: str) -> dict[str, Any]:
        return self.graphs[call_index][node_id]

    def seed(self, call_index: int) -> int:
        return int(self.graphs[call_index]["9"]["inputs"]["noise_seed"])

    def json(self) -> str:  # pragma: no cover - debugging aid
        return json.dumps(
            {
                "mode": self.mode,
                "submits": self.submits,
                "deleted": self.deleted,
                "interrupts": self.interrupts,
                "opened_inputs": self.opened_inputs,
                "render_sizes": self.render_sizes,
            },
            indent=1,
        )
