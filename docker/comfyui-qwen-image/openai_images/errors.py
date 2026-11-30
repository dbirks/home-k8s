"""OpenAI-shaped error envelope, exception type and aiohttp middlewares.

Contract (verified against openai-openapi ``Error`` / ``ErrorResponse``):

    {"error": {"message": str, "type": str, "param": str|null, "code": str|null}}

All four keys are always present; ``param`` and ``code`` may be null. The
official SDK surfaces ``error.code`` / ``error.param`` / ``error.request_id`` on
the exception it raises and gives up on FastAPI-style ``{"detail": ...}`` bodies
(empty message, ``code=None``), so nothing else is ever emitted here.
"""

from __future__ import annotations

import hmac
import json
import logging
import secrets
from typing import TYPE_CHECKING, Any

from aiohttp import web

if TYPE_CHECKING:  # pragma: no cover
    from .config import Config

log = logging.getLogger("openai_images")

REQ_ID_HEADER = "x-request-id"
_KEY = getattr(web, "RequestKey", None) or getattr(web, "AppKey", None)
REQ_ID_KEY = _KEY("req_id", str) if _KEY else "req_id"

# Error types used by the real API:
# https://developers.openai.com/api/docs/guides/error-codes
INVALID_REQUEST = "invalid_request_error"
SERVER_ERROR = "server_error"
SERVICE_UNAVAILABLE = "service_unavailable_error"
TIMEOUT = "timeout"

BAD_JSON_MESSAGE = (
    "We could not parse the body of your request as JSON. If you are sending a "
    "multipart/form-data, ensure that you are setting your Content-Type header appropriately."
)


class ClientDisconnected(Exception):
    """The caller hung up; there is nobody left to send a result or an error to.

    Raised by the ComfyUI wait loop when the server-side transport is closing.
    Handlers catch it: there is no response to send, and rendering one would
    only fail again on the dead socket. The ComfyUI prompt is cancelled on the
    way out all the same.
    """


def new_request_id() -> str:
    return "req_" + secrets.token_hex(16)


def _dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


class OpenAIError(Exception):
    """An error rendered verbatim as an OpenAI error envelope."""

    def __init__(
        self,
        status: int,
        message: str,
        type_: str = INVALID_REQUEST,
        param: str | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.type = type_
        self.param = param
        self.code = code
        self.headers = dict(headers or {})

    # --- factories -------------------------------------------------------
    @classmethod
    def invalid_request(cls, message: str, param: str | None = None, code: str | None = None) -> OpenAIError:
        return cls(400, message, INVALID_REQUEST, param, code)

    @classmethod
    def model_not_found(cls, model: str) -> OpenAIError:
        return cls(404, f"The model `{model}` does not exist.", INVALID_REQUEST, "model", "model_not_found")

    @classmethod
    def unauthorized(cls, message: str = "Incorrect API key provided.") -> OpenAIError:
        return cls(401, message, INVALID_REQUEST, None, "invalid_api_key")

    @classmethod
    def too_large(cls, message: str, param: str | None = None) -> OpenAIError:
        return cls(413, message, INVALID_REQUEST, param, "request_too_large")

    @classmethod
    def gone(cls, message: str, code: str) -> OpenAIError:
        return cls(410, message, INVALID_REQUEST, None, code)

    @classmethod
    def server(cls, message: str, code: str | None = None) -> OpenAIError:
        return cls(500, message, SERVER_ERROR, None, code)

    @classmethod
    def comfy_unavailable(cls, message: str = "ComfyUI is not reachable from the image server.") -> OpenAIError:
        return cls(
            503,
            message,
            SERVICE_UNAVAILABLE,
            None,
            "comfyui_unavailable",
            headers={"Retry-After": "5"},
        )

    @classmethod
    def timeout(cls, seconds: float) -> OpenAIError:
        return cls(504, f"Image generation did not finish within {seconds:g}s.", TIMEOUT, None, "timeout")

    # --- rendering -------------------------------------------------------
    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "param": self.param,
                "code": self.code,
            }
        }

    def to_response(self, request_id: str | None = None) -> web.Response:
        resp = web.json_response(self.body(), status=self.status, dumps=_dumps)
        resp.headers[REQ_ID_HEADER] = request_id or new_request_id()
        for key, value in self.headers.items():
            resp.headers[key] = value
        return resp


def error_fields(message: str, type_: str, param: str | None = None, code: str | None = None) -> dict[str, Any]:
    """The inner ``error`` object, for mid-stream ``event: error`` payloads."""
    return {
        "message": message,
        "type": type_,
        "param": param,
        "code": code,
    }


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8", "surrogatepass"), b.encode("utf-8", "surrogatepass"))


def _json_decode_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [json.JSONDecodeError, UnicodeDecodeError]
    invalid = getattr(web, "InvalidJsonError", None)
    if isinstance(invalid, type) and issubclass(invalid, BaseException):
        errors.append(invalid)
    return tuple(errors)


JSON_ERRORS = _json_decode_errors()


def make_middleware_chain(cfg: Config) -> list:
    """Build ``[error, auth]`` closed over the app's :class:`Config`.

    The error middleware is first, i.e. outermost: it stamps x-request-id on
    every response and converts everything the rest of the stack raises - auth
    failures, aiohttp's 404/405/413, malformed JSON, unexpected crashes - into
    the OpenAI envelope.
    """

    @web.middleware
    async def error_middleware(request: web.Request, handler) -> web.StreamResponse:
        """Assign ``x-request-id``, then turn every failure into an OpenAI envelope.

        Registered as the *outermost* middleware, so authentication failures raised
        by an inner middleware and unexpected crashes both land here.
        ``asyncio.CancelledError`` derives from ``BaseException`` in 3.8+, so client
        disconnects propagate untouched instead of becoming a 500.
        """
        # Always our own id: OpenAI generates these server-side, and echoing a
        # client-supplied value could break the req_<32 hex> shape we promise.
        request_id = new_request_id()
        request[REQ_ID_KEY] = request_id
        try:
            response = await handler(request)
        except OpenAIError as exc:  # the only error path that reaches the caller
            log.info("%s %s -> %s %s %s", request.method, request.path, exc.status, exc.type, exc.code)
            return exc.to_response(request_id)
        except JSON_ERRORS:
            return OpenAIError.invalid_request(BAD_JSON_MESSAGE).to_response(request_id)
        except web.HTTPException as exc:
            # aiohttp's own 404/405/413 bodies are HTML, not the OpenAI envelope.
            status = exc.status
            message = (
                f"Unknown route: {request.method} {request.path}."
                if status == 404
                else f"Method {request.method} is not allowed for route {request.path}."
                if status == 405
                else f"Request body exceeds the {cfg.max_body_bytes} byte limit."
                if status == 413
                else (exc.text if isinstance(exc.text, str) and exc.text else (exc.reason or "Request failed."))
            )
            code = {404: "not_found", 405: "method_not_supported", 413: "request_too_large", 408: "timeout"}.get(status)
            return OpenAIError(
                status, message, SERVER_ERROR if status >= 500 else INVALID_REQUEST, None, code
            ).to_response(request_id)
        except Exception:
            log.exception("unhandled error while serving %s %s", request.method, request.path)
            return OpenAIError(
                500, "The image server encountered an internal error.", SERVER_ERROR, None, "internal_error"
            ).to_response(request_id)

        # A StreamResponse has already sent its headers by the time we get here
        # (those handlers set x-request-id themselves before prepare()).
        if REQ_ID_HEADER not in response.headers:
            try:
                response.headers[REQ_ID_HEADER] = request_id
            except RuntimeError:  # pragma: no cover - defensive
                log.debug("could not add %s to an already-prepared response", REQ_ID_HEADER)
        return response


    @web.middleware
    async def auth_middleware(request: web.Request, handler) -> web.StreamResponse:
        """Bearer auth for ``/v1/*`` when API_KEY is set; /healthz stays open."""
        if cfg.api_key and request.path.startswith("/v1/"):
            provided = request.headers.get("Authorization", "")
            token = provided[7:].strip() if provided.startswith("Bearer ") else ""
            if not token or not constant_time_equals(token, cfg.api_key):
                raise OpenAIError.unauthorized(
                    "Incorrect API key provided."
                    if provided
                    else "No API key provided. Send it as 'Authorization: Bearer <key>'."
                )
        return await handler(request)

    return [error_middleware, auth_middleware]
