"""Every documented request rule: 400 (never 422), right param, envelope intact."""

from __future__ import annotations

import io
import json

import httpx
import openai
import pytest
from conftest import MODEL_ID, error_envelope, expect_error, png_bytes

GENERATIONS = "/v1/images/generations"
EDITS = "/v1/images/edits"


def body(**overrides):
    payload = {"model": MODEL_ID, "prompt": "an otter"}
    for key, value in overrides.items():
        if value is _DROP:
            payload.pop(key, None)
        else:
            payload[key] = value
    return payload


class _Drop:
    def __repr__(self) -> str:  # pragma: no cover - test ids only
        return "<drop>"


_DROP = _Drop()


# --------------------------------------------------------------------------
# the table: (id, payload, expected param) -> 400 invalid_request_error
# --------------------------------------------------------------------------
BAD = [
    ("missing-prompt", {"prompt": _DROP}, "prompt"),
    ("empty-prompt", {"prompt": ""}, "prompt"),
    ("whitespace-prompt", {"prompt": "   \t\n "}, "prompt"),
    ("null-prompt", {"prompt": None}, "prompt"),
    ("int-prompt", {"prompt": 1234}, "prompt"),
    ("list-prompt", {"prompt": ["a"]}, "prompt"),
    ("long-prompt", {"prompt": "x" * 32001}, "prompt"),
    ("n-zero", {"n": 0}, "n"),
    ("n-eleven", {"n": 11}, "n"),
    ("n-string", {"n": "2"}, "n"),
    ("n-float", {"n": 1.5}, "n"),
    ("n-true", {"n": True}, "n"),
    ("n-false", {"n": False}, "n"),
    ("size-not-multiple-16", {"size": "1024x1023"}, "size"),
    ("size-below-min-edge", {"size": "128x128"}, "size"),
    ("size-above-max-edge", {"size": "3200x3200"}, "size"),
    ("size-too-many-pixels", {"size": "2048x2064"}, "size"),
    ("size-bad-aspect", {"size": "256x800"}, "size"),
    ("size-not-a-shape", {"size": "large"}, "size"),
    ("size-no-times", {"size": "1024"}, "size"),
    ("size-unicode-times", {"size": "1024×1024"}, "size"),
    ("size-int", {"size": 1024}, "size"),
    ("size-empty", {"size": ""}, "size"),
    ("format-gif", {"output_format": "gif"}, "output_format"),
    ("format-svg", {"output_format": "svg"}, "output_format"),
    ("format-tiff", {"output_format": "tiff"}, "output_format"),
    ("format-int", {"output_format": 3}, "output_format"),
    ("compression-negative", {"output_compression": -1}, "output_compression"),
    ("compression-101", {"output_compression": 101}, "output_compression"),
    ("compression-bool", {"output_compression": True}, "output_compression"),
    ("background-transparent", {"background": "transparent"}, "background"),
    ("background-bogus", {"background": "sideways"}, "background"),
    ("quality-bogus", {"quality": "ultra"}, "quality"),
    ("quality-int", {"quality": 9000}, "quality"),
    ("response-format-url", {"response_format": "url"}, "response_format"),
    ("response-format-file", {"response_format": "file"}, "response_format"),
    ("response-format-int", {"response_format": 1}, "response_format"),
    ("stream-string", {"stream": "true"}, "stream"),
    ("stream-int", {"stream": 1}, "stream"),
    ("partial-too-many", {"partial_images": 4}, "partial_images"),
    ("partial-negative", {"partial_images": -1}, "partial_images"),
    ("partial-bool", {"partial_images": True}, "partial_images"),
    ("moderation-bogus", {"moderation": "none"}, "moderation"),
    ("style-bogus", {"style": "cool"}, "style"),
    ("complexity-bogus", {"complexity": "extreme"}, "complexity"),
    ("fidelity-bogus", {"input_fidelity": "medium"}, "input_fidelity"),
    ("safety-identifier-long", {"safety_identifier": "u" * 129}, "safety_identifier"),
    ("safety-identifier-int", {"safety_identifier": 42}, "safety_identifier"),
    ("user-int", {"user": 42}, "user"),
    ("frame-count", {"frame_count": 3}, "frame_count"),
    ("frame-duration", {"frame_duration_ms": 200}, "frame_duration_ms"),
    ("svg-object", {"svg": {"model": "gpt-image-2"}}, "svg"),
    ("markup-object", {"markup": {"image_url": "data:image/png;base64,AAA"}}, "markup"),
    ("model-int", {"model": 7}, "model"),
    ("seed-negative", {"seed": -1}, "seed"),
    ("seed-huge", {"seed": 2**63}, "seed"),
    ("seed-string", {"seed": "42"}, "seed"),
]

GOOD = [
    ("bare", {"prompt": "p"}),
    ("null-model", {"model": None, "prompt": "p"}),
    ("n-one", {"prompt": "p", "n": 1}),
    ("n-ten", {"prompt": "p", "n": 10}),
    ("size-auto", {"prompt": "p", "size": "auto"}),
    ("size-null", {"prompt": "p", "size": None}),
    ("size-square", {"prompt": "p", "size": "1024x1024"}),
    ("size-landscape", {"prompt": "p", "size": "1536x1024"}),
    ("size-portrait", {"prompt": "p", "size": "1024x1536"}),
    ("size-small-legal", {"prompt": "p", "size": "256x256"}),
    ("size-aspect-3to1", {"prompt": "p", "size": "256x768"}),
    ("size-max-pixels", {"prompt": "p", "size": "2048x2048"}),
    ("size-big-edge-2560", {"prompt": "p", "size": "1600x2560"}),
    ("format-png", {"prompt": "p", "output_format": "png"}),
    ("format-jpeg", {"prompt": "p", "output_format": "jpeg"}),
    ("format-webp", {"prompt": "p", "output_format": "webp"}),
    ("compression-zero", {"prompt": "p", "output_compression": 0}),
    ("background-opaque", {"prompt": "p", "background": "opaque"}),
    ("background-auto", {"prompt": "p", "background": "auto"}),
    ("background-null", {"prompt": "p", "background": None}),
    ("quality-all", {"prompt": "p", "quality": "max"}),
    ("quality-standard", {"prompt": "p", "quality": "standard"}),
    ("quality-hd", {"prompt": "p", "quality": "hd"}),
    ("response-format-null", {"prompt": "p", "response_format": None}),
    ("response-format-b64", {"prompt": "p", "response_format": "b64_json"}),
    ("stream-false", {"prompt": "p", "stream": False}),
    ("partials-3", {"prompt": "p", "partial_images": 3}),
    ("ignored-fields", {
        "prompt": "p",
        "moderation": "low",
        "style": "natural",
        "complexity": "low",
        "input_fidelity": "high",
        "user": "someone",
        "safety_identifier": "hashed-someone",
        "unknown_extension": {"a": [1, 2]},
    }),
    ("seed-zero", {"prompt": "p", "seed": 0}),
    ("seed-max", {"prompt": "p", "seed": 2**63 - 1}),
]


@pytest.mark.parametrize(("case", "payload", "param"), BAD, ids=[row[0] for row in BAD])
def test_bad_requests_are_400_with_the_right_param(http, case, payload, param):
    response = http.post(GENERATIONS, json=body(**payload))
    error = expect_error(response, 400, "invalid_request_error", param, None)
    assert param in error["message"], error  # the message names the offending parameter


@pytest.mark.parametrize(("case", "payload"), GOOD, ids=[row[0] for row in GOOD])
def test_good_requests_are_accepted(http, case, payload):
    response = http.post(GENERATIONS, json=payload)
    assert response.status_code == 200, response.text[:400]
    data = response.json()
    assert data["data"] and set(data["data"][0]) == {"b64_json"}


def test_size_message_states_the_rule(http):
    error = expect_error(http.post(GENERATIONS, json=body(size="1000x1000")), 400, "invalid_request_error", "size")
    for fragment in ("multiple of 16", "256", "2560", "4194304", "1:3 and 3:1"):
        assert fragment in error["message"], fragment


def test_model_mismatch_is_404_not_400(http):
    expect_error(
        http.post(GENERATIONS, json=body(model="gpt-image-2")),
        404,
        "invalid_request_error",
        "model",
        "model_not_found",
    )
    error = expect_error(http.get("/v1/models/gpt-image-2"), 404, "invalid_request_error", "model", "model_not_found")
    assert error["message"] == "The model `gpt-image-2` does not exist."


def test_transparent_background_names_the_limit(http):
    error = expect_error(
        http.post(GENERATIONS, json=body(background="transparent")), 400, "invalid_request_error", "background"
    )
    assert "not supported by this model" in error["message"]


def test_url_response_format_is_rejected_because_we_never_host(http):
    error = expect_error(
        http.post(GENERATIONS, json=body(response_format="url")), 400, "invalid_request_error", "response_format"
    )
    assert "base64" in error["message"]


@pytest.mark.parametrize("content_type", ["text/plain", "application/xml", None])
def test_generations_only_accepts_json(stack, content_type):
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as client:
        headers = {"Content-Type": content_type} if content_type else {}
        response = client.post(GENERATIONS, content=b'{"prompt": "x"}', headers=headers)
    expect_error(response, 400, "invalid_request_error", None)
    assert "application/json" in response.json()["error"]["message"]


def test_malformed_json_is_400_not_500(stack):
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as client:
        response = client.post(GENERATIONS, content=b'{"prompt": "x"', headers={"Content-Type": "application/json"})
    error = expect_error(response, 400, "invalid_request_error", None, None)
    assert "could not parse" in error["message"].lower()


def test_json_scalar_body_is_400(stack):
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as client:
        response = client.post(GENERATIONS, content=b'"just a string"', headers={"Content-Type": "application/json"})
    expect_error(response, 400, "invalid_request_error", None)


def test_empty_body_is_400(stack):
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as client:
        response = client.post(GENERATIONS, content=b"", headers={"Content-Type": "application/json"})
    expect_error(response, 400, "invalid_request_error")
    assert json.dumps(response.json())  # still parseable


def test_oversized_body_is_413(stacks):
    """A tiny max_body_bytes makes the limit observable without a 336 MB upload."""
    stack = stacks(max_body_bytes=2048)
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as client:
        response = client.post(GENERATIONS, json={"prompt": "a" * 8000})
    expect_error(response, 413, "invalid_request_error", None, "request_too_large")
    assert "2048" in response.json()["error"]["message"]
    assert len(stack.fake.graphs) == 0  # rejected before it ever reached ComfyUI


def test_method_not_allowed_and_unknown_routes_still_use_the_envelope(http):
    expect_error(http.get(GENERATIONS), 405, "invalid_request_error", None, "method_not_supported")
    expect_error(http.post("/v1/chat/completions"), 404, "invalid_request_error", None, "not_found")
    expect_error(http.get("/nope"), 404, "invalid_request_error", None, "not_found")


def test_variations_endpoint_is_retired(http):
    error = expect_error(
        http.post("/v1/images/variations", json=body(image="x")), 410, "invalid_request_error", None, "endpoint_retired"
    )
    assert "edits" in error["message"]


def test_sdk_sees_param_on_bad_requests(client):
    """Task test 6, second half: BadRequestError carries param (we do not set codes on 400s)."""
    with pytest.raises(openai.BadRequestError) as excinfo:
        client.images.generate(model=MODEL_ID, prompt="too big", size="4096x4096")
    assert excinfo.value.param == "size"
    assert excinfo.value.code is None
    assert excinfo.value.status_code == 400
    assert excinfo.value.request_id.startswith("req_")
    with pytest.raises(openai.BadRequestError) as excinfo:
        client.images.generate(model=MODEL_ID, prompt="too many", n=11)
    assert excinfo.value.param == "n"


def test_error_envelope_has_exactly_four_keys_and_no_detail_field(http):
    payload = http.post(GENERATIONS, json={"prompt": ""}).json()
    assert payload == {"error": {"message": payload["error"]["message"], "type": "invalid_request_error",
                                "param": "prompt", "code": None}}
    assert error_envelope(payload)["type"] == "invalid_request_error"


def test_oversized_multipart_body_is_413(stacks, tmp_path):
    """The upload path must be capped too, not just the JSON one."""
    stack = stacks(max_body_bytes=4096)
    payload = png_bytes((64, 64)) + b"x" * 8000  # a ~180 byte PNG padded past the cap
    response = httpx.post(
        stack.raw_url + EDITS,
        data={"prompt": "big"},
        files=[("image[]", ("ref.png", io.BytesIO(payload), "image/png"))],
        timeout=30.0,
    )
    expect_error(response, 413, "invalid_request_error", None, "request_too_large")
    assert "4096" in response.json()["error"]["message"]
    assert stack.files(stack.input_dir) == []


def test_lying_content_length_does_not_trust_the_header(stacks):
    """We cap what we actually read, not what the client claims to send."""
    import socket

    stack = stacks(max_body_bytes=2048)
    body = b'{"prompt": "' + b"a" * 6000 + b'"}'
    with socket.create_connection(("127.0.0.1", int(stack.raw_url.rsplit(":", 1)[1])), timeout=10) as sock:
        sock.sendall(
            b"POST /v1/images/generations HTTP/1.1\r\n"
            + f"Host: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n".encode()
            + b"Connection: close\r\n\r\n"
            + body
        )
        collected = b""
        while True:
            piece = sock.recv(4096)
            if not piece:
                break
            collected += piece
    head, _, rest = collected.partition(b"\r\n\r\n")
    assert b"413" in head.split(b"\r\n")[0], head
    error = error_envelope(json.loads(rest.decode()))
    assert error["param"] is None and error["code"] == "request_too_large"
