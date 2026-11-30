"""Test harness.

The shim and the fake ComfyUI both run in one background thread with its own
event loop, so tests can be plain synchronous functions and use the *official*
``openai.OpenAI`` client against a real socket (a client that blocks the test's
own loop would deadlock against an in-loop server).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from fake_comfy import FakeComfy
from PIL import Image

from openai_images.config import Config
from openai_images.server import create_app

MODEL_ID = "qwen-image-2.1-turbo"
ERROR_KEYS = {"message", "type", "param", "code"}


def error_envelope(payload: Any) -> dict[str, Any]:
    """Assert the four-key envelope shape and hand back the inner error object."""
    assert isinstance(payload, dict), payload
    assert set(payload) == {"error"}, payload
    error = payload["error"]
    assert set(error) == ERROR_KEYS, error
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["type"], str) and error["type"]
    assert error["param"] is None or isinstance(error["param"], str)
    assert error["code"] is None or isinstance(error["code"], str)
    return error


def expect_error(response: Any, status: int, type_: str, param: Any = ..., code: Any = ...) -> dict[str, Any]:
    assert response.status_code == status, (response.status_code, response.text[:400])
    error = error_envelope(response.json())
    assert error["type"] == type_, error
    if param is not ...:
        assert error["param"] == param, error
    if code is not ...:
        assert error["code"] == code, error
    assert response.headers.get("x-request-id", "").startswith("req_")
    return error


def png_bytes(size: tuple[int, int] = (64, 48), colour: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, "PNG")
    return buffer.getvalue()


def data_url(size: tuple[int, int] = (64, 48), subtype: str = "png") -> str:
    import base64

    return f"data:image/{subtype};base64,{base64.b64encode(png_bytes(size)).decode()}"


def write_file(directory: Path, name: str, payload: bytes) -> Path:
    path = Path(directory) / name
    path.write_bytes(payload)
    return path


class _LoopThread:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name="oai-images-test-loop", daemon=True)
        self.runners: list[web.AppRunner] = []

    def _run(self) -> None:  # pragma: no cover - thread body
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def start(self) -> None:
        self.thread.start()

    def submit(self, coro: Any, timeout: float = 30.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _serve(self, app: web.Application) -> int:
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.runners.append(runner)
        address = runner.addresses[0]
        return address.getsockname()[1] if hasattr(address, "getsockname") else address[1]

    def serve(self, app: web.Application) -> int:
        return self.submit(self._serve(app))

    def stop(self) -> None:  # pragma: no cover - teardown
        async def _cleanup() -> None:
            for runner in self.runners:
                await runner.cleanup()

        with contextlib.suppress(Exception):
            self.submit(_cleanup(), timeout=15)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        if not self.thread.is_alive():
            self.loop.close()


class Stack:
    """One fake ComfyUI + one shim, plus their shared-volume directories."""

    def __init__(self, loop: _LoopThread, fake: FakeComfy, cfg: Config, port: int, fake_port: int) -> None:
        self.loop = loop
        self.fake = fake
        self.cfg = cfg
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.raw_url = f"http://127.0.0.1:{port}"
        self.comfy_url = f"http://127.0.0.1:{fake_port}"
        self.input_dir = Path(cfg.input_dir)
        self.output_dir = Path(cfg.output_dir)

    def files(self, directory: Path) -> list[str]:
        return sorted(p.name for p in Path(directory).rglob("*") if p.is_file())

    def stop(self) -> None:  # pragma: no cover - teardown
        self.loop.stop()


StackFactory = Callable[..., Stack]


@pytest.fixture
def stacks(tmp_path: Path) -> StackFactory:
    """Factory fixture: ``stacks(mode=..., api_key=..., **config_overrides)``."""
    created: list[Stack] = []

    def make(
        *,
        mode: str = "success",
        delay_s: float = 0.0,
        comfy_url: str | None = None,
        aliases: tuple[str, ...] = ("qwen-turbo",),
        split_output: bool = False,
        **overrides: Any,
    ) -> Stack:
        input_dir = tmp_path / "comfy-input"
        output_dir = tmp_path / "comfy-output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        loop = _LoopThread()
        loop.start()
        # split_output: the fake writes where the shim cannot see, so collection
        # has to fall back to GET /view.
        fake_output_dir = tmp_path / "fake-output" if split_output else output_dir
        if split_output:
            fake_output_dir.mkdir(parents=True, exist_ok=True)
        fake = FakeComfy(input_dir, fake_output_dir, mode=mode, delay_s=delay_s)
        fake_port = loop.serve(fake.app())
        cfg = Config(
            comfy_url=comfy_url or f"http://127.0.0.1:{fake_port}",
            listen_host="127.0.0.1",
            listen_port=0,
            model_id=MODEL_ID,
            model_aliases=aliases,
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            **overrides,
        )
        port = loop.serve(create_app(cfg))
        stack = Stack(loop, fake, cfg, port, fake_port)
        created.append(stack)
        return stack

    yield make  # type: ignore[misc]
    for stack in created:
        stack.stop()


@pytest.fixture
def stack(stacks: StackFactory) -> Stack:
    return stacks()


@pytest.fixture
def http(stack: Stack):
    """Raw httpx client: the SDK cannot send the illegal requests we must reject."""
    import httpx

    with httpx.Client(base_url=stack.raw_url, timeout=60.0) as client:
        yield client


def make_client(stack: Stack, **kwargs: Any):
    """Official OpenAI python client (v3.60.0) pointed at a stack."""
    import openai

    return openai.OpenAI(base_url=stack.base_url, api_key="test-key-please-ignore", **kwargs)


@pytest.fixture
def client(stack: Stack):
    """Official OpenAI python client pointed at the default stack."""
    return make_client(stack)


@pytest.fixture
def strict_client(stack: Stack):
    return make_client(stack, _strict_response_validation=True)
