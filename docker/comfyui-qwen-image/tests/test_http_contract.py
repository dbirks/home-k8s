"""Transport-level promises: x-request-id, bearer auth, /v1/models, cleanliness."""

from __future__ import annotations

import base64
import io
import re

import httpx
import openai
import pytest
from conftest import MODEL_ID, expect_error, make_client, png_bytes, write_file
from PIL import Image

GENERATIONS = "/v1/images/generations"
REQ_ID_RE = re.compile(r"^req_[0-9a-f]{32}$")


def ids_of(*responses) -> list[str]:
    return [response.headers["x-request-id"] for response in responses]


# --------------------------------------------------------------------------
# task test 9: x-request-id everywhere
# --------------------------------------------------------------------------
def test_request_id_on_success_and_every_error_flavour(stacks):
    stack = stacks(mode="success")
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as http:
        ok = http.post(GENERATIONS, json={"model": MODEL_ID, "prompt": "x"})
        bad_request = http.post(GENERATIONS, json={"prompt": ""})
        not_found_route = http.get("/nope")
        model_404 = http.get("/v1/models/nope")
        health = http.get("/healthz")
    for response in (ok, bad_request, not_found_route, model_404, health):
        assert REQ_ID_RE.match(response.headers["x-request-id"]), response.headers
    assert len(set(ids_of(ok, bad_request, not_found_route, model_404, health))) == 5


def test_request_id_on_server_errors_and_streams(stacks):
    failing = stacks(mode="validation_error")
    response = httpx.post(failing.raw_url + GENERATIONS, json={"prompt": "x"}, timeout=30.0)
    expect_error(response, 500, "server_error")
    assert REQ_ID_RE.match(response.headers["x-request-id"])

    streaming = stacks()
    response = httpx.post(
        streaming.raw_url + GENERATIONS, json={"prompt": "x", "stream": True}, timeout=30.0
    )
    assert response.status_code == 200
    assert REQ_ID_RE.match(response.headers["x-request-id"])


def test_request_id_is_not_echoed_from_the_client(stack, http):
    response = http.post(GENERATIONS, json={"prompt": "x"}, headers={"x-request-id": "req_deadbeef"})
    assert response.headers["x-request-id"] != "req_deadbeef"
    assert REQ_ID_RE.match(response.headers["x-request-id"])


def test_sdk_exposes_the_request_id(client):
    with pytest.raises(openai.BadRequestError) as excinfo:
        client.images.generate(model=MODEL_ID, prompt="", size="512x512")
    assert REQ_ID_RE.match(excinfo.value.request_id)


# --------------------------------------------------------------------------
# task test 9, second half: API_KEY
# --------------------------------------------------------------------------
def test_api_key_is_optional_when_unset(stack, http):
    assert http.post(GENERATIONS, json={"prompt": "no key needed"}).status_code == 200


def test_api_key_required_when_configured(stacks):
    stack = stacks(api_key="correct horse battery staple")
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as http:
        missing = http.post(GENERATIONS, json={"prompt": "x"})
        wrong = http.post(GENERATIONS, json={"prompt": "x"}, headers={"Authorization": "Bearer nope"})
        bare = http.post(GENERATIONS, json={"prompt": "x"}, headers={"Authorization": "correct horse battery staple"})
        short = http.post(GENERATIONS, json={"prompt": "x"}, headers={"Authorization": "Bearer correct horse battery"})
        good = http.post(GENERATIONS, json={"prompt": "x"}, headers={"Authorization": "Bearer correct horse battery staple"})
        health = http.get("/healthz")
        models_missing = http.get("/v1/models")
        models_ok = http.get("/v1/models", headers={"Authorization": "Bearer correct horse battery staple"})

    for response in (missing, wrong, bare, short):
        expect_error(response, 401, "invalid_request_error", None, "invalid_api_key")
    assert "No API key provided" in missing.json()["error"]["message"]
    assert "Incorrect API key" in wrong.json()["error"]["message"]
    assert good.status_code == 200
    assert health.status_code == 200  # liveness probes never carry credentials
    expect_error(models_missing, 401, "invalid_request_error", None, "invalid_api_key")
    assert models_ok.status_code == 200
    assert stack.fake.submits == 1  # the 401s never reached ComfyUI


def test_sdk_raises_authentication_error_with_the_code(stacks):
    stack = stacks(api_key="s3cret")
    client = make_client(stack)  # conftest sends a different key
    with pytest.raises(openai.AuthenticationError) as excinfo:
        client.images.generate(model=MODEL_ID, prompt="x")
    assert excinfo.value.code == "invalid_api_key"
    assert excinfo.value.status_code == 401
    assert excinfo.value.request_id.startswith("req_")

    authorized = openai.OpenAI(base_url=stack.base_url, api_key="s3cret")
    assert authorized.images.generate(model=MODEL_ID, prompt="x").data[0].b64_json


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def test_models_list_shape(stack, http):
    payload = http.get("/v1/models").json()
    assert payload == {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": stack.cfg.started_at,
                "owned_by": "home-k8s",
            }
        ],
    }
    assert isinstance(payload["data"][0]["created"], int)
    later = http.get("/v1/models").json()
    assert later["data"][0]["created"] == payload["data"][0]["created"]  # process start, not per-request


def test_models_retrieve_and_alias(stacks):
    stack = stacks(aliases=("qwen-turbo", "collective-image"))
    with httpx.Client(base_url=stack.raw_url, timeout=30.0) as http:
        assert http.get(f"/v1/models/{MODEL_ID}").json() == {
            "id": MODEL_ID,
            "object": "model",
            "created": stack.cfg.started_at,
            "owned_by": "home-k8s",
        }
        assert http.get("/v1/models/collective-image").json()["id"] == MODEL_ID
        expect_error(http.get("/v1/models/dall-e-3"), 404, "invalid_request_error", "model", "model_not_found")


def test_models_are_listed_even_with_api_key(stacks):
    """A router that only reads /v1/models still needs the key check to pass."""
    stack = stacks(api_key="k")
    response = httpx.get(stack.raw_url + "/v1/models", headers={"Authorization": "Bearer k"}, timeout=30.0)
    assert response.json()["data"][0]["id"] == MODEL_ID


# --------------------------------------------------------------------------
# task test 10: nothing accumulates on the shared volumes
# --------------------------------------------------------------------------
def test_output_and_input_files_are_deleted(stacks, tmp_path):
    stack = stacks()
    response = httpx.post(stack.raw_url + GENERATIONS, json={"prompt": "three", "n": 3}, timeout=60.0)
    assert response.status_code == 200
    assert len(response.json()["data"]) == 3
    assert stack.files(stack.output_dir) == []

    ref = write_file(tmp_path, "ref.png", png_bytes((640, 480)))
    with open(ref, "rb") as handle:
        response = httpx.post(
            stack.raw_url + "/v1/images/edits",
            data={"prompt": "edit", "n": "2", "output_format": "webp"},
            files=[("image[]", ("ref.png", handle, "image/png"))],
            timeout=60.0,
        )
    assert response.status_code == 200
    assert stack.files(stack.input_dir) == []
    assert stack.files(stack.output_dir) == []
    # the reference really was consumed, twice, from the same file (graphs[0:3] were
    # the generation above, so the two edit prompts are the last two)
    reference = stack.fake.node(3, "21")["inputs"]["image"]
    assert stack.fake.opened_inputs == [reference, reference]
    image = Image.open(io.BytesIO(base64.b64decode(response.json()["data"][0]["b64_json"])))
    assert image.format == "WEBP"


def test_generated_image_matches_the_requested_size_exactly(stacks):
    """The size we echo is the file's real size, not what we asked ComfyUI for."""
    stack = stacks()
    response = httpx.post(
        stack.raw_url + GENERATIONS, json={"prompt": "p", "size": "1024x1536", "output_format": "png"}, timeout=30.0
    )
    image = Image.open(io.BytesIO(base64.b64decode(response.json()["data"][0]["b64_json"])))
    assert image.size == (1024, 1536) == tuple(int(x) for x in response.json()["size"].split("x"))


def test_no_secrets_or_paths_leak_into_errors(stack, http):
    for payload in ({"prompt": ""}, {"prompt": "x", "size": "wat"}, {"model": "x", "prompt": "y"}):
        body = http.post(GENERATIONS, json=payload).text
        for leak in ("Traceback", "/comfy", "127.0.0.1", "safetensors", "Authorization"):
            assert leak not in body, (leak, body[:200])


def test_healthz_does_not_render_anything(stack, http):
    before = stack.fake.submits
    assert http.get("/healthz").json() == {"status": "ok"}
    assert stack.fake.submits == before


def test_uuid_shaped_request_ids_are_unique_under_load(stacks):
    """A router will fire these concurrently; ids (and thus file names) must not collide."""
    stack = stacks()
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(
            pool.map(
                lambda _: httpx.post(stack.raw_url + GENERATIONS, json={"prompt": "parallel"}, timeout=60.0),
                range(8),
            )
        )
    assert all(response.status_code == 200 for response in responses)
    ids = ids_of(*responses)
    assert len(set(ids)) == 8
    prefixes = [stack.fake.node(index, "8")["inputs"]["filename_prefix"] for index in range(8)]
    assert len(set(prefixes)) == 8
    assert stack.files(stack.output_dir) == []
