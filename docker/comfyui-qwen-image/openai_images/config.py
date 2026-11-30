"""Environment-driven configuration for the OpenAI Images shim.

Stdlib only, so this module imports under ComfyUI's own interpreter (which
already ships aiohttp + Pillow) with nothing extra installed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

DEFAULT_MODEL_ID = "qwen-image-2.1-turbo"

# Upload limits come from the OpenAI spec: edits accept up to 16 images, each
# png/webp/jpg under 50 MB.
MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_INPUT_IMAGES = 16
# ImageRefParam.image_url has maxLength 20971520 (20 MiB of data URL text).
MAX_DATA_URL_CHARS = 20_971_520
# The hard socket limit is the *multipart* worst case: 16 references at just
# under 50 MB each. Individual offenders still get a spec-shaped 400 with the
# right param (per-image 50 MB, per-data-URL 20 MiB); 413 is only for a body
# that cannot possibly be legal, and it protects us from unbounded buffering.
DEFAULT_MAX_BODY_BYTES = MAX_INPUT_IMAGES * MAX_IMAGE_BYTES + 8 * 1024 * 1024


def _str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else value


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    """Every tunable. Defaults match the docker/comfyui-qwen-image deployment."""

    comfy_url: str = "http://127.0.0.1:8188"
    listen_host: str = "0.0.0.0"
    listen_port: int = 8000
    model_id: str = DEFAULT_MODEL_ID
    model_aliases: tuple[str, ...] = ()
    unet_file: str = "qwen_image_2.1_turbo_nvfp4_BdB_SR.safetensors"
    clip_file: str = "qwen3vl_8b_turbo_nvfp4.safetensors"
    vae_file: str = "qwen_image_2.1_vae_bf16.safetensors"
    input_dir: str = "/comfy/input"
    output_dir: str = "/comfy/output"
    request_timeout_s: float = 300.0
    max_pixels: int = 4_194_304
    min_edge: int = 256
    max_edge: int = 2560
    api_key: str = ""
    # Extra knob (not in the documented env contract): we need to shrink it to
    # exercise the 413 path in tests without uploading 336 MB.
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    # "created" value reported by /v1/models (process start), per the task.
    started_at: int = field(default_factory=lambda: int(time.time()))

    @classmethod
    def from_env(cls) -> Config:
        aliases = tuple(p.strip() for p in _str("MODEL_ALIASES", "").split(",") if p.strip())
        return cls(
            comfy_url=_str("COMFY_URL", cls.comfy_url).rstrip("/") or cls.comfy_url,
            listen_host=_str("LISTEN_HOST", cls.listen_host),
            listen_port=_int("LISTEN_PORT", cls.listen_port),
            model_id=_str("MODEL_ID", cls.model_id),
            model_aliases=aliases,
            unet_file=_str("UNET_FILE", cls.unet_file),
            clip_file=_str("CLIP_FILE", cls.clip_file),
            vae_file=_str("VAE_FILE", cls.vae_file),
            input_dir=_str("COMFY_INPUT_DIR", cls.input_dir),
            output_dir=_str("COMFY_OUTPUT_DIR", cls.output_dir),
            request_timeout_s=_float("REQUEST_TIMEOUT_S", cls.request_timeout_s),
            max_pixels=_int("MAX_PIXELS", cls.max_pixels),
            min_edge=_int("MIN_EDGE", cls.min_edge),
            max_edge=_int("MAX_EDGE", cls.max_edge),
            api_key=_str("API_KEY", ""),
            max_body_bytes=_int("MAX_BODY_BYTES", cls.max_body_bytes),
        )

    @property
    def known_models(self) -> tuple[str, ...]:
        return (self.model_id, *self.model_aliases)
