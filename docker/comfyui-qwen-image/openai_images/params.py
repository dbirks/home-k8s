"""Request-parameter validation for ``/v1/images/generations`` and ``/edits``.

Every rule here mirrors ``CreateImageRequest`` / ``CreateImageEditRequest`` /
``EditImageBodyJsonParam`` from the pinned spec, with the deliberate deviations
listed in the module report (transparent backgrounds, svg/gif output, url
responses and masks are not possible with this engine and 400 instead of being
silently ignored). Bad input is always ``400 invalid_request_error`` with
``param`` set -- never FastAPI's 422 shape, which the SDK renders useless.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass

from .config import Config
from .errors import OpenAIError

MAX_PROMPT_CHARS = 32000
MAX_SAFETY_IDENTIFIER_CHARS = 128
MAX_SEED = 2**63 - 1

QUALITY_ACCEPTED = ("low", "medium", "high", "xhigh", "max", "auto", "standard", "hd")
# The response enum is low|medium|high|xhigh|max, so "auto" (and the retired
# DALL-E values) have to be resolved before we echo them.
QUALITY_ECHO = {"auto": "high", "standard": "high", "hd": "high"}
OUTPUT_FORMATS = ("png", "jpeg", "webp")
FORMATS_WITH_COMPRESSION = ("jpeg", "webp")
BACKGROUNDS = ("transparent", "opaque", "auto")
MODERATION = ("low", "auto")
STYLES = ("vivid", "natural")
COMPLEXITY = ("low", "medium", "high")
INPUT_FIDELITY = ("high", "low")
RESPONSE_FORMATS = ("url", "b64_json")
# Accepted-and-ignored fields whose type we bother to check.
ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "moderation": MODERATION,
    "style": STYLES,
    "complexity": COMPLEXITY,
    "input_fidelity": INPUT_FIDELITY,
}
# Spec fields we can never honour with this engine.
UNSUPPORTED_FIELDS = ("frame_count", "frame_duration_ms", "svg")
SIZE_RE = re.compile(r"^(\d+)x(\d+)$")


@dataclass(frozen=True)
class ImageParams:
    """Validated, resolved parameters for one image request."""

    prompt: str
    model: str
    n: int
    requested_size: str  # exactly what the caller sent ("auto" or "WxH")
    width: int | None  # None => derive from the first reference image (edits only)
    height: int | None
    output_format: str
    output_compression: int
    background: str  # always resolved ("opaque"); the response enum has no "auto"
    quality: str  # resolved for echoing (never "auto")
    stream: bool
    partial_images: int
    seed: int
    safety_identifier: str | None


def bad(message: str, param: str) -> OpenAIError:
    return OpenAIError.invalid_request(message, param)


# --------------------------------------------------------------------------
# primitive helpers
# --------------------------------------------------------------------------
def _present(payload: dict, key: str) -> bool:
    return key in payload and payload[key] is not None


def _check_str(payload: dict, key: str, *, enum: tuple[str, ...] | None = None, max_len: int | None = None) -> None:
    value = payload.get(key)
    if not isinstance(value, str):
        raise bad(f"Expected a string for '{key}', got {type(value).__name__}.", key)
    if enum is not None and value not in enum:
        raise bad(f"Invalid value for '{key}': {value!r}. Supported values are: {', '.join(enum)}.", key)
    if max_len is not None and len(value) > max_len:
        raise bad(f"Invalid input: '{key}' is too long. Maximum length is {max_len} characters.", key)


def _check_int(payload: dict, key: str, low: int, high: int) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise bad(f"Expected an integer between {low} and {high} for '{key}', got {value!r}.", key)
    if not low <= value <= high:
        raise bad(f"Invalid value for '{key}': must be between {low} and {high}, got {value}.", key)
    return value


def _check_bool(payload: dict, key: str, default: bool = False) -> bool:
    if not _present(payload, key):
        return default
    value = payload.get(key)
    if not isinstance(value, bool):
        raise bad(f"Expected a boolean for '{key}', got {value!r}.", key)
    return value


def _parse_size(payload: dict, cfg: Config, *, derive: bool) -> tuple[str, int | None, int | None]:
    raw = payload.get("size", "auto")
    if raw is None:
        raw = "auto"
    if not isinstance(raw, str):
        raise bad(f"Expected a string like '1024x1024' for 'size', got {raw!r}.", "size")
    rule = (
        f"Width and height must both be multiples of 16, each edge must be between "
        f"{cfg.min_edge} and {cfg.max_edge}, width*height must be at most {cfg.max_pixels} "
        f"pixels, and the aspect ratio must be between 1:3 and 3:1."
    )
    if raw == "auto":
        if derive:
            # Edits: the model derives the output size from the first reference image.
            return "auto", None, None
        return "auto", 1024, 1024
    match = SIZE_RE.match(raw)
    if not match:
        raise bad(f"Invalid value for 'size': {raw!r}. Use 'auto' or 'WIDTHxHEIGHT'. {rule}", "size")
    width, height = int(match.group(1)), int(match.group(2))
    problems: list[str] = []
    if width % 16 or height % 16:
        problems.append(f"{width}x{height} has an edge that is not a multiple of 16")
    if not cfg.min_edge <= width <= cfg.max_edge or not cfg.min_edge <= height <= cfg.max_edge:
        problems.append(f"{width}x{height} has an edge outside {cfg.min_edge}..{cfg.max_edge}")
    if width * height > cfg.max_pixels:
        problems.append(f"{width}x{height} exceeds the {cfg.max_pixels} pixel budget")
    if width * 3 < height or height * 3 < width:
        problems.append(f"{width}x{height} is outside the 1:3..3:1 aspect range")
    if problems:
        raise bad(f"Invalid value for 'size': {raw!r} - " + "; ".join(problems) + f". {rule}", "size")
    return raw, width, height


def _check_seed(payload: dict) -> int:
    if not _present(payload, "seed"):
        return secrets.randbelow(MAX_SEED + 1)
    return _check_int(payload, "seed", 0, MAX_SEED)


# --------------------------------------------------------------------------
# multipart coercion
# --------------------------------------------------------------------------
_INT_FORM_FIELDS = ("n", "seed", "output_compression", "partial_images")
_INT_BOUNDS = {"n": (1, 10), "output_compression": (0, 100), "partial_images": (0, 3), "seed": (0, MAX_SEED)}


def form_payload(fields: dict[str, str]) -> dict[str, object]:
    """Convert multipart text fields (always strings) into typed values."""
    payload: dict[str, object] = {}
    for key, raw in fields.items():
        if key in _INT_FORM_FIELDS:
            low, high = _INT_BOUNDS[key]
            try:
                payload[key] = int(raw.strip())
            except ValueError:
                raise bad(
                    f"Expected an integer between {low} and {high} for form field '{key}', got {raw!r}.", key
                ) from None
        elif key == "stream":
            lowered = raw.strip().lower()
            if lowered not in ("true", "false"):
                raise bad(f"Expected 'true' or 'false' for form field 'stream', got {raw!r}.", key)
            payload[key] = lowered == "true"
        else:
            payload[key] = raw
    return payload


# --------------------------------------------------------------------------
# top-level parsers
# --------------------------------------------------------------------------
def parse_params(
    payload: dict,
    cfg: Config,
    *,
    kind: str,
) -> ImageParams:
    """Validate a generation (``kind="generation"``) or edit (``kind="edit"``) body.

    ``kind`` only changes what ``size: "auto"`` resolves to.
    """
    if not isinstance(payload, dict):
        raise OpenAIError.invalid_request("Request body must be a JSON object.", None)

    # --- prompt ---------------------------------------------------------
    if "prompt" not in payload:
        raise bad("Missing required parameter: 'prompt'.", "prompt")
    _check_str(payload, "prompt")
    prompt = payload["prompt"]
    if not prompt.strip():
        raise bad("Invalid input: 'prompt' must be a non-empty string.", "prompt")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise bad(
            f"Invalid input: 'prompt' is too long. Maximum length is {MAX_PROMPT_CHARS} characters, "
            f"got {len(prompt)}.",
            "prompt",
        )

    # --- model (optional: the official python client may omit it) --------
    model = cfg.model_id
    if _present(payload, "model"):
        _check_str(payload, "model")
        if payload["model"] not in cfg.known_models:
            raise OpenAIError.model_not_found(payload["model"])

    # --- n / stream / partial_images -------------------------------------
    n = 1
    if _present(payload, "n"):
        n = _check_int(payload, "n", 1, 10)
    stream = _check_bool(payload, "stream", False)
    partial_images = 0
    if _present(payload, "partial_images"):
        partial_images = _check_int(payload, "partial_images", 0, 3)

    size_raw, width, height = _parse_size(payload, cfg, derive=kind == "edit")

    # --- output_format ---------------------------------------------------
    fmt = payload.get("output_format", "png")
    if fmt is None:
        fmt = "png"
    if not isinstance(fmt, str):
        raise bad(f"Expected a string for 'output_format', got {fmt!r}.", "output_format")
    if fmt not in OUTPUT_FORMATS:
        extra = " This model cannot produce that format." if fmt in ("gif", "svg") else ""
        raise bad(
            f"Invalid value for 'output_format': {fmt!r}. Supported values are: "
            f"{', '.join(OUTPUT_FORMATS)}.{extra}",
            "output_format",
        )

    compression = 100
    if _present(payload, "output_compression"):
        compression = _check_int(payload, "output_compression", 0, 100)

    # --- background ------------------------------------------------------
    if _present(payload, "background"):
        _check_str(payload, "background", enum=BACKGROUNDS)
    background = payload.get("background", "auto")
    if background is None:
        background = "auto"
    if background == "transparent":
        raise bad(
            "Invalid value for 'background': 'transparent' is not supported by this model.",
            "background",
        )

    # --- quality (does not change rendering; echoed resolved) -------------
    if _present(payload, "quality"):
        _check_str(payload, "quality", enum=QUALITY_ACCEPTED)
    quality = payload.get("quality", "auto")
    if quality is None:
        quality = "auto"
    echoed_quality = QUALITY_ECHO.get(quality, quality)

    # --- response_format (deprecated; we never host URLs) ----------------
    if "response_format" in payload:
        rf = payload["response_format"]
        if rf is None:
            pass
        elif not isinstance(rf, str) or rf not in RESPONSE_FORMATS:
            raise bad(
                f"Invalid value for 'response_format': {rf!r}. Supported values are: "
                f"{', '.join(RESPONSE_FORMATS)}.",
                "response_format",
            )
        elif rf == "url":
            raise bad(
                "Invalid value for 'response_format': 'url' is not supported; this server always "
                "returns base64 in data[].b64_json and never hosts image URLs.",
                "response_format",
            )

    # --- accepted and ignored --------------------------------------------
    for key, enum in ENUM_FIELDS.items():
        if _present(payload, key):
            _check_str(payload, key, enum=enum)
    for key in ("user", "safety_identifier"):
        if _present(payload, key):
            _check_str(payload, key, max_len=MAX_SAFETY_IDENTIFIER_CHARS)
    for key in (*UNSUPPORTED_FIELDS, "mask", "markup"):
        if payload.get(key) is not None:
            if key == "mask":
                raise bad(
                    "Invalid parameter: 'mask' is not supported: this model edits from reference "
                    "images without inpainting.",
                    "mask",
                )
            raise bad(f"Invalid parameter: '{key}' is not supported by this model.", key)

    safety_identifier = payload.get("safety_identifier") or payload.get("user") or None

    return ImageParams(
        prompt=prompt,
        model=model,
        n=n,
        requested_size=size_raw,
        width=width,
        height=height,
        output_format=fmt,
        output_compression=compression,
        background="opaque",
        quality=echoed_quality,
        stream=stream,
        partial_images=partial_images,
        seed=_check_seed(payload),
        safety_identifier=safety_identifier if isinstance(safety_identifier, str) else None,
    )


def parse_multipart_fields(fields: dict[str, str], cfg: Config) -> ImageParams:
    return parse_params(form_payload(fields), cfg, kind="edit")
