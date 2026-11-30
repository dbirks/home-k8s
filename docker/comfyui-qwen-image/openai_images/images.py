"""Image plumbing: input decoding, output encoding, and the shared input volume.

Rules implemented here are the ones the spec puts on uploads: png/jpeg/webp
only -- judged by what Pillow actually decodes, never by the filename -- at
most 50 MB and 16 images per edit request. Reference images are normalised to
PNG under ``COMFY_INPUT_DIR`` as ``oai_<reqid>_<k>.png`` and deleted when the
request finishes, successfully or not.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import re
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import MAX_IMAGE_BYTES
from .errors import OpenAIError

ALLOWED_INPUT_FORMATS = ("PNG", "JPEG", "WEBP")
# Pillow's own decompression-bomb threshold is ~89 MP; ours is lower because a
# reference image bigger than this has no chance of fitting the GPU slice.
MAX_DECODED_PIXELS = 40_000_000
_OUTPUT_MODES = {"png": ("RGB", "RGBA"), "jpeg": ("RGB",), "webp": ("RGB",)}


def open_image(data: bytes) -> Image.Image:
    """Decode bytes, raising ValueError (not a PIL error) on any failure."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            # copy() detaches the pixels from the file, and with them .format,
            # which is exactly the field we use to reject gif/bmp/etc.
            out = img.copy()
            out.format = img.format
            return out
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"not a decodable image: {exc}") from exc


def decode_input_image(data: bytes, *, index: int, source: str, param: str = "image") -> Image.Image:
    """Validate one reference image; every failure is 400 with ``param``.

    ``param`` is ``image`` for multipart uploads and ``images`` for the JSON
    body variant, matching where the caller put the offending value.
    """
    label = f"{source} (image {index + 1})"
    if not data:
        raise OpenAIError.invalid_request(f"Empty image upload{label}.", param)
    if len(data) > MAX_IMAGE_BYTES:
        raise OpenAIError.invalid_request(
            f"Invalid input image: {label} is {len(data)} bytes, the limit is {MAX_IMAGE_BYTES} bytes.",
            param,
        )
    try:
        img = open_image(data)
    except ValueError as exc:
        raise OpenAIError.invalid_request(
            f"Invalid input image: {label} could not be decoded ({exc.args[0]}). "
            f"Supported formats are {', '.join(ALLOWED_INPUT_FORMATS)}.",
            param,
        ) from exc
    if img.format not in ALLOWED_INPUT_FORMATS:
        raise OpenAIError.invalid_request(
            f"Invalid input image: {label} is a {img.format} image. Supported formats are "
            f"{', '.join(ALLOWED_INPUT_FORMATS)} (checked after decoding, so renaming does not help).",
            param,
        )
    if img.width * img.height > MAX_DECODED_PIXELS:
        raise OpenAIError.invalid_request(
            f"Invalid input image: {label} is {img.width}x{img.height}, more than "
            f"{MAX_DECODED_PIXELS} pixels.",
            param,
        )
    return img


def _mode_for(img: Image.Image, fmt: str) -> Image.Image:
    allowed = _OUTPUT_MODES[fmt]
    if img.mode in allowed:
        return img
    if ("RGBA" in allowed and img.mode in ("RGBA", "LA", "PA")) or (
        img.mode == "P" and "transparency" in img.info and "RGBA" in allowed
    ):
        return img.convert("RGBA")
    return img.convert("RGB")


def to_png_bytes(img: Image.Image) -> bytes:
    """Normalise an input image to a PNG (RGB, or RGBA when it carries alpha)."""
    out = io.BytesIO()
    _mode_for(img, "png").save(out, "PNG", optimize=True)
    return out.getvalue()


def encode_output(img: Image.Image, fmt: str, compression: int) -> bytes:
    """Encode a rendered image in the requested format.

    ``output_compression`` is the encoder quality for jpeg/webp only; PNG is
    lossless and ignores it (per spec).
    """
    buffer = io.BytesIO()
    image = _mode_for(img, fmt)
    if fmt == "png":
        image.save(buffer, "PNG", optimize=True)
    elif fmt == "jpeg":
        image.save(buffer, "JPEG", quality=max(1, min(100, compression)), optimize=True)
    elif fmt == "webp":
        image.save(buffer, "WEBP", quality=max(0, min(100, compression)), method=4)
    else:  # pragma: no cover - params.py validates the enum first
        raise OpenAIError.invalid_request(f"Unsupported output_format {fmt!r}.", "output_format")
    return buffer.getvalue()


def b64_json(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def decode_b64_json(value: str) -> bytes:
    """Inverse, for tests and for data-URL parsing."""
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64: {exc}") from exc


def image_size(data: bytes) -> tuple[int, int]:
    img = open_image(data)
    return img.width, img.height


# --------------------------------------------------------------------------
# reference images on the shared ComfyUI input volume
# --------------------------------------------------------------------------
REQ_ID_RE = re.compile(r"^[0-9a-f]{32}$")
INPUT_FILE_RE = re.compile(r"^oai_[0-9a-f]{32}_\d{1,3}\.png$")


def input_file_name(request_id: str, index: int) -> str:
    """Bare filename (what LoadImage wants); also what we write and delete."""
    req = request_id[4:] if request_id.startswith("req_") else request_id
    if not REQ_ID_RE.match(req):  # pragma: no cover - we always mint the id ourselves
        raise OpenAIError.server(f"Cannot derive an input filename from request id {request_id!r}.")
    return f"oai_{req}_{index}.png"


class InputFiles:
    """Writes reference PNGs for one request and removes them when it is done."""

    def __init__(self, input_dir: str, request_id: str) -> None:
        self.dir = Path(input_dir)
        self.request_id = request_id
        self.names: list[str] = []
        self.paths: list[Path] = []

    def write(self, images: list[Image.Image]) -> list[str]:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OpenAIError.server(
                f"The ComfyUI input directory {self.dir} is not writable: {exc}",
                "input_dir_unwritable",
            ) from exc
        for index, image in enumerate(images):
            name = input_file_name(self.request_id, index)
            path = self.dir / name
            try:
                path.write_bytes(to_png_bytes(image))
            except OSError as exc:
                self.cleanup()
                raise OpenAIError.server(
                    f"Could not write reference image {name} to {self.dir}: {exc}",
                    "input_dir_unwritable",
                ) from exc
            self.names.append(name)
            self.paths.append(path)
        return self.names

    def cleanup(self) -> None:
        for path in self.paths:
            with contextlib.suppress(OSError):  # pragma: no cover - nothing sensible to do here
                path.unlink(missing_ok=True)
        self.paths.clear()
