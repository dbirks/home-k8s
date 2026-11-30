"""ComfyUI going wrong: rejected graphs, failed runs, hangs, vanishing, absence."""

from __future__ import annotations

import time

import httpx
import openai
import pytest
from conftest import MODEL_ID, expect_error, make_client

GENERATIONS = "/v1/images/generations"


def _generate(url: str, **payload) -> httpx.Response:
    return httpx.post(url + GENERATIONS, json={"model": MODEL_ID, "prompt": "render", **payload}, timeout=60.0)


def test_graph_rejected_by_comfyui_is_500_with_the_node_error(stacks):
    """Task test 8: 500 server_error whose message carries ComfyUI's text."""
    stack = stacks(mode="validation_error")
    response = _generate(stack.raw_url)
    error = expect_error(response, 500, "server_error", None, "comfy_graph_rejected")
    assert "Value not in input_graph" in error["message"]  # the top-level ComfyUI error
    assert "node 4" in error["message"] and "TextEncodeQwenImage21" in error["message"]
    assert "value not in list" in error["message"] and "resolution" in error["message"]
    assert len(error["message"]) < 600  # trimmed, not a traceback dump

    assert stack.fake.submits == 1  # the shim itself does not retry a rejected graph

    client = make_client(stack)
    with pytest.raises(openai.InternalServerError) as excinfo:
        client.images.generate(model=MODEL_ID, prompt="render")
    assert excinfo.value.code == "comfy_graph_rejected"
    # 500 is retryable, so the SDK calls it 3 more times: worth knowing, not our bug
    assert stack.fake.submits == 4


def test_execution_failure_is_500(stacks):
    stack = stacks(mode="execution_error")
    error = expect_error(_generate(stack.raw_url), 500, "server_error", None, "execution_error")
    assert "CUDA out of memory while decoding (fake)" in error["message"]
    assert "node 7" in error["message"]  # which node blew up, when ComfyUI says
    assert stack.fake.submits == 1


def test_hang_is_504_and_cancels_the_prompt(stacks):
    """Task test 8, last clause: the fake must see the queue delete and the interrupt."""
    stack = stacks(mode="hang", request_timeout_s=1.0)
    started = time.monotonic()
    error = expect_error(_generate(stack.raw_url), 504, "timeout", None, "timeout")
    elapsed = time.monotonic() - started
    assert "1" in error["message"]  # says what the limit was
    assert 1.0 <= elapsed < 5.0, elapsed
    prompt_id, = stack.fake.prompt_ids
    assert stack.fake.deleted == [prompt_id]
    assert stack.fake.interrupts == 1  # it was running, so it was interrupted
    assert stack.fake.history_calls >= 3  # we polled at ~4 Hz, not in a tight loop


def test_vanished_prompt_is_500_not_a_hang(stacks):
    """Neither history nor queue for 3 consecutive checks -> 500 comfy_prompt_vanished."""
    stack = stacks(mode="vanished")
    started = time.monotonic()
    error = expect_error(_generate(stack.raw_url), 500, "server_error", None, "comfy_prompt_vanished")
    assert "without producing a result" in error["message"]
    assert time.monotonic() - started < 5.0
    assert 3 <= stack.fake.history_calls < 8, stack.fake.history_calls


def test_unreachable_comfyui_is_503_with_retry_after(tmp_path):
    import conftest

    from openai_images.config import Config
    from openai_images.server import create_app

    unused = conftest._LoopThread()
    unused.start()
    cfg = Config(
        comfy_url="http://127.0.0.1:9",  # nothing listens on discard port 9
        input_dir=str(tmp_path / "in"),
        output_dir=str(tmp_path / "out"),
        request_timeout_s=5.0,
    )
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    port = unused.serve(create_app(cfg))
    try:
        started = time.monotonic()
        response = httpx.post(f"http://127.0.0.1:{port}" + GENERATIONS, json={"prompt": "down"}, timeout=30.0)
        assert time.monotonic() - started < 10.0
        expect_error(response, 503, "service_unavailable_error", None, "comfyui_unavailable")
        assert response.headers["retry-after"] == "5"
        assert "127.0.0.1:9" in response.json()["error"]["message"]
        health = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=30.0)
        expect_error(health, 503, "service_unavailable_error", None, "comfyui_unavailable")
        assert health.headers["retry-after"] == "5"
    finally:
        unused.stop()


def test_healthz_tracks_system_stats(stack, http):
    assert http.get("/healthz").status_code == 200
    assert http.get("/healthz").json() == {"status": "ok"}
    stack.fake.stats_status = 503
    expect_error(http.get("/healthz"), 503, "service_unavailable_error", None, "comfyui_unavailable")
    stack.fake.stats_status = 200
    assert http.get("/healthz").json() == {"status": "ok"}


def test_comfyui_answering_garbage_is_503_not_500(stacks):
    stack = stacks()
    stack.fake.stats_status = 418  # any non-200 on /system_stats
    response = httpx.get(stack.raw_url + "/healthz", timeout=30.0)
    expect_error(response, 503, "service_unavailable_error", None, "comfyui_unavailable")
    assert "418" in response.json()["error"]["message"]


def test_slow_but_successful_run_is_polled_to_completion(stacks):
    """History appears late; the poll loop must wait for it instead of declaring it gone."""
    stack = stacks(delay_s=0.8)
    response = _generate(stack.raw_url)
    assert response.status_code == 200, response.text[:200]
    assert stack.fake.history_calls >= 3


def test_missing_output_file_falls_back_to_view(stacks):
    """The shared volume is an optimisation; /view is the correct fallback."""
    stack = stacks(split_output=True)
    response = _generate(stack.raw_url)
    assert response.status_code == 200, response.text[:200]
    assert stack.fake.view_calls == 1
    assert response.json()["size"] == "1024x1024"


def test_client_disconnect_cancels_the_prompt(stacks):
    """Hanging up must not leave ComfyUI rendering into a socket nobody reads."""
    stack = stacks(mode="hang", request_timeout_s=30.0)
    started = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(stack.raw_url + GENERATIONS, json={"prompt": "abandoned"}, timeout=0.7)
    deadline = started + 5.0
    while time.monotonic() < deadline and not stack.fake.deleted:
        time.sleep(0.05)
    assert stack.fake.deleted == stack.fake.prompt_ids
    assert stack.fake.interrupts == 1
    # noticed on the next 0.25s poll, not at the 30s timeout
    assert time.monotonic() - started < 3.0


def test_no_output_files_survive_a_failure(stacks, tmp_path):
    for mode in ("validation_error", "execution_error", "vanished", "hang"):
        stack = stacks(mode=mode, request_timeout_s=1.0)
        assert _generate(stack.raw_url).status_code in (500, 504)
        assert stack.files(stack.output_dir) == []
        assert stack.files(stack.input_dir) == []
