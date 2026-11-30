"""OpenAI-compatible Images API in front of headless ComfyUI.

Serves Qwen-Image-2.1-Turbo behind ``/v1/images/generations`` and
``/v1/images/edits`` with the official request/response/error contract, so any
OpenAI SDK or router can call it. Runtime dependencies are exactly what
ComfyUI already ships: aiohttp + Pillow.

Run with::

    python -m openai_images            # uses the env vars in config.py
"""

from __future__ import annotations

from .config import Config
from .errors import OpenAIError
from .server import create_app, run

__all__ = ["Config", "OpenAIError", "create_app", "run"]
