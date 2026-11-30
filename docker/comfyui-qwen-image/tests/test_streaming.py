"""Streaming: ``stream: true`` -> text/event-stream with the spec's event objects."""

from __future__ import annotations

import base64
import io
import json
import time

import httpx
import openai
import pytest
from conftest import MODEL_ID, expect_error, make_client, png_bytes, write_file
from PIL import Image

EDITS = "/v1/images/edits"
COMPLETED = "image_generation.completed"
EDIT_COMPLETED = "image_edit.completed"


def sse_lines(text: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into (event, json) pairs."""
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        assert data is not None, block
        events.append((name, data))
    return events


def test_streaming_generation_events_via_the_official_client(stacks):
    """Task test 5: one completed event per image, b64 decodes, strict-parseable."""
    stack = stacks()
    client = make_client(stack)
    with client.images.generate(model=MODEL_ID, prompt="stream me", n=2, size="512x512", stream=True) as stream:
        events = list(stream)
    assert [event.type for event in events] == [COMPLETED, COMPLETED]
    for event in events:
        assert event.size == "512x512"
        assert event.quality == "high" and event.background == "opaque"
        assert event.output_format == "png"
        assert isinstance(event.created_at, int) and event.created_at > 1_700_000_000
        image = Image.open(io.BytesIO(base64.b64decode(event.b64_json)))
        assert image.size == (512, 512)
        assert event.usage.total_tokens == 0
        assert event.usage.input_tokens_details.text_tokens == 0
    assert stack.fake.submits == 2


def test_streaming_parsed_by_a_strict_client(stacks):
    stack = stacks()
    client = make_client(stack, _strict_response_validation=True)
    with client.images.generate(model=MODEL_ID, prompt="strict stream", stream=True) as stream:
        events = list(stream)
    assert len(events) == 1 and events[0].type == COMPLETED


def test_sse_wire_format(stack):
    """Raw wire check: event lines, one json per data line, content type, no [DONE]."""
    response = httpx.post(
        stack.raw_url + "/v1/images/generations",
        json={"model": MODEL_ID, "prompt": "raw sse", "n": 2, "stream": True, "output_format": "jpeg"},
        timeout=30.0,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-request-id"].startswith("req_")
    body = response.text
    assert body.endswith("\n\n")
    assert "[DONE]" not in body
    events = sse_lines(body)
    assert [name for name, _ in events] == [COMPLETED, COMPLETED]
    for name, data in events:
        assert data["type"] == name  # the discriminator must match the event line
        assert set(data) == {
            "type",
            "b64_json",
            "created_at",
            "size",
            "quality",
            "background",
            "output_format",
            "usage",
        }
        assert data["output_format"] == "jpeg"
        assert set(data["usage"]) == {"input_tokens", "output_tokens", "total_tokens", "input_tokens_details"}
        assert data["usage"] == {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": {"text_tokens": 0, "image_tokens": 0},
        }


def test_partial_images_are_not_emitted(stacks):
    """Spec allows the final image to arrive before the requested partials."""
    stack = stacks()
    client = make_client(stack)
    with client.images.generate(model=MODEL_ID, prompt="partials", partial_images=3, stream=True) as stream:
        events = list(stream)
    assert [event.type for event in events] == [COMPLETED]


def test_streaming_edit_uses_the_edit_event(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    path = write_file(tmp_path, "ref.png", png_bytes((640, 480)))
    with open(path, "rb") as handle, client.images.edit(
        model=MODEL_ID, image=handle, prompt="streamed edit", stream=True
    ) as stream:
        events = list(stream)
    assert [event.type for event in events] == [EDIT_COMPLETED]
    assert events[0].size == "640x480"
    assert Image.open(io.BytesIO(base64.b64decode(events[0].b64_json))).size == (640, 480)


def test_streaming_edit_wire_event_name(stack, tmp_path):
    path = write_file(tmp_path, "ref.png", png_bytes((320, 320)))
    with open(path, "rb") as handle:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={"prompt": "raw edit sse", "stream": "true"},
            files=[("image[]", ("ref.png", handle, "image/png"))],
            timeout=30.0,
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_lines(response.text)
    assert [name for name, _ in events] == [EDIT_COMPLETED]
    assert events[0][1]["size"] == "320x320"


def test_validation_errors_stay_plain_json_before_the_stream(stack):
    for payload in ({"prompt": ""}, {"model": "nope", "prompt": "x"}, {"prompt": "x", "size": "nope"}):
        response = httpx.post(stack.raw_url + "/v1/images/generations", json={**payload, "stream": True}, timeout=30.0)
        assert response.status_code in (400, 404), response.text[:200]
        assert response.headers["content-type"].startswith("application/json")
        expect_error(response, response.status_code, "invalid_request_error")


def test_error_after_the_stream_started_is_an_error_event(stacks):
    """Task test 5 + ErrorEvent: 200 + event: error, and the SDK still raises APIError."""
    stack = stacks(mode="execution_error")
    response = httpx.post(
        stack.raw_url + "/v1/images/generations",
        json={"model": MODEL_ID, "prompt": "boom", "stream": True},
        timeout=30.0,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_lines(response.text)
    assert [name for name, _ in events] == ["error"]
    (_name, data), = events
    assert data["type"] == "error"
    assert set(data["error"]) == {"message", "type", "param", "code"}
    assert data["error"]["type"] == "server_error"
    assert "CUDA out of memory" in data["error"]["message"]

    client = make_client(stack)
    with pytest.raises(openai.APIError) as excinfo:
        list(client.images.generate(model=MODEL_ID, prompt="boom", stream=True))
    assert "CUDA out of memory" in str(excinfo.value)


def test_streamed_images_arrive_as_they_are_ready(stacks):
    """Two slow prompts must not be held back until both are done."""
    stack = stacks(delay_s=0.6)
    started = time.monotonic()
    chunks: list[float] = []
    with httpx.Client(base_url=stack.raw_url, timeout=60.0) as client, client.stream(
        "POST", "/v1/images/generations", json={"model": MODEL_ID, "prompt": "slow", "n": 2, "stream": True}
    ) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("event: "):
                chunks.append(time.monotonic() - started)
    assert len(chunks) == 2
    assert chunks[0] >= 0.6, chunks
    # the second prompt starts only after the first finishes, so it lands later
    assert chunks[1] > chunks[0], chunks
