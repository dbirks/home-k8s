"""Generations: what the official client gets back, and the ComfyUI graph behind it."""

from __future__ import annotations

import base64
import io
import uuid
from typing import Any

import openai
import pytest
from conftest import MODEL_ID
from PIL import Image

SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0"


def _decoded(item: Any) -> Image.Image:
    assert item.b64_json, "spec: GPT-image-style servers return b64_json"
    assert item.url is None and item.revised_prompt is None
    return Image.open(io.BytesIO(base64.b64decode(item.b64_json)))


def test_official_client_generation_two_jpegs(stacks):
    """Task test 1: n=2 jpeg at 512x512, correct graph, seeds differ by 1."""
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    response = client.images.generate(
        model=MODEL_ID,
        prompt="a red cube on a table",
        size="512x512",
        n=2,
        output_format="jpeg",
        output_compression=80,
        extra_body={"seed": 42},
    )
    assert response.size == "512x512"
    assert response.output_format == "jpeg"
    assert response.background == "opaque"
    assert response.quality == "high"  # "auto" resolved
    assert isinstance(response.created, int) and response.created > 1_700_000_000
    assert len(response.data) == 2
    for item in response.data:
        image = _decoded(item)
        assert image.format == "JPEG"
        assert image.size == (512, 512)

    # one ComfyUI prompt per image (never a batch: VRAM safety)
    assert stack.fake.submits == 2
    for index, graph in enumerate(stack.fake.graphs):
        assert sorted(graph) == ["1", "10", "11", "12", "2", "3", "4", "5", "6", "7", "8", "9"]
        assert graph["1"] == {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": stack.cfg.unet_file, "weight_dtype": "default"},
        }
        assert graph["2"] == {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": stack.cfg.clip_file, "type": "qwen_image", "device": "default"},
        }
        assert graph["3"] == {"class_type": "VAELoader", "inputs": {"vae_name": stack.cfg.vae_file}}
        assert graph["4"]["class_type"] == "TextEncodeQwenImage21"
        assert graph["4"]["inputs"] == {
            "clip": ["2", 0],
            "prompt": "a red cube on a table",
            "negative_prompt": "",
            "resolution": 1024,
        }
        assert graph["5"] == {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 512, "height": 512, "batch_size": 1},
        }
        assert graph["9"]["class_type"] == "RandomNoise"
        assert graph["10"]["inputs"] == {"model": ["1", 0], "conditioning": ["4", 0]}
        assert graph["11"]["inputs"] == {"sampler_name": "euler"}
        assert graph["12"]["inputs"] == {"sigmas": SIGMAS}
        assert graph["6"]["inputs"] == {
            "noise": ["9", 0],
            "guider": ["10", 0],
            "sampler": ["11", 0],
            "sigmas": ["12", 0],
            "latent_image": ["5", 0],
        }
        assert graph["7"]["inputs"] == {"samples": ["6", 0], "vae": ["3", 0]}
        assert graph["8"]["class_type"] == "SaveImage"
        assert graph["8"]["inputs"]["images"] == ["7", 0]
        assert graph["8"]["inputs"]["filename_prefix"].startswith("oai/")
        assert graph["8"]["inputs"]["filename_prefix"].endswith(f"_{index}")
        # n>1 is n prompts with distinct client_ids and seed, seed+1
        assert stack.fake.seed(index) == 42 + index
    assert stack.fake.seed(1) - stack.fake.seed(0) == 1
    assert stack.fake.client_ids[0] != stack.fake.client_ids[1]
    for client_id in stack.fake.client_ids:
        assert str(uuid.UUID(client_id)) == client_id  # a real uuid4 string
    # the shared volume is cleaned behind us
    assert stack.files(stack.output_dir) == []



def test_strict_response_validation_parses_every_success(stacks):
    """Task test 2: nothing on the success path makes a strict client choke."""
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x", _strict_response_validation=True)

    plain = client.images.generate(prompt="hi")  # model omitted entirely
    assert plain.data[0].b64_json
    assert plain.size == "1024x1024"
    assert plain.usage is None

    png = client.images.generate(model=MODEL_ID, prompt="hi", size="1024x1536", output_format="png")
    assert png.data[0].b64_json
    assert png.size == "1024x1536"

    listed = client.models.list()
    assert [m.id for m in listed.data] == [MODEL_ID]
    assert client.models.retrieve(MODEL_ID).id == MODEL_ID


def test_size_auto_defaults_to_square_and_png(stacks):
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    response = client.images.generate(model=MODEL_ID, prompt="auto size please")
    image = _decoded(response.data[0])
    assert image.format == "PNG"
    assert image.size == (1024, 1024)
    assert stack.fake.node(0, "5")["inputs"] == {"width": 1024, "height": 1024, "batch_size": 1}
    # exactly the spec's ImagesResponse keys, with nothing extra on the wire
    assert set(response.model_dump()) == {
        "created",
        "data",
        "background",
        "output_format",
        "quality",
        "size",
        "safety_identifier",
        "svg_usage",
        "usage",
    }
    assert response.usage is None and response.safety_identifier is None
    assert (response.background, response.output_format, response.quality, response.size) == (
        "opaque",
        "png",
        "high",
        "1024x1024",
    )


@pytest.mark.parametrize(
    ("given", "echoed"),
    [
        ("auto", "high"),
        ("standard", "high"),
        ("hd", "high"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
def test_quality_is_ignored_but_echoed_resolved(stacks, given, echoed):
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    response = client.images.generate(model=MODEL_ID, prompt="q", quality=given)
    assert response.quality == echoed
    # the graph is identical whatever quality says: this model has one 8-step schedule
    assert stack.fake.node(0, "12")["inputs"]["sigmas"] == SIGMAS


def test_extension_seed_defaults_random_and_increments(stacks):
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    client.images.generate(model=MODEL_ID, prompt="s", n=3)
    seeds = [stack.fake.seed(i) for i in range(3)]
    assert seeds == [seeds[0], seeds[0] + 1, seeds[0] + 2]
    assert 0 <= seeds[0] < 2**63

    client.images.generate(model=MODEL_ID, prompt="s", extra_body={"seed": 0})
    assert stack.fake.seed(3) == 0


def test_unknown_fields_are_ignored(stacks):
    """SDK users pass extra_body; OpenAI itself ignores unrecognised keys it does not own."""
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    response = client.images.generate(
        model=MODEL_ID,
        prompt="extras",
        extra_body={"weird": {"nested": [1, 2]}, "metadata": "x", "response_format": None, "user": None},
    )
    assert response.data[0].b64_json


def test_webp_output_is_honoured(stacks):
    stack = stacks()
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    response = client.images.generate(model=MODEL_ID, prompt="w", output_format="webp", output_compression=40)
    image = _decoded(response.data[0])
    assert image.format == "WEBP" and image.size == (1024, 1024)
    assert response.output_format == "webp"


def test_output_compression_is_the_encoder_quality():
    """Unit test: png ignores it, jpeg/webp use it (a solid colour would prove nothing)."""
    import random

    from openai_images.images import encode_output

    rng = random.Random(7)
    noise = Image.new("RGB", (256, 256))
    noise.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(256 * 256)])
    for fmt in ("jpeg", "webp"):
        loose = encode_output(noise, fmt, 95)
        tight = encode_output(noise, fmt, 10)
        assert len(tight) < len(loose), fmt
    png_100 = encode_output(noise, "png", 100)
    assert png_100 == encode_output(noise, "png", 1)  # lossless: compression is ignored, byte for byte
    assert Image.open(io.BytesIO(png_100)).size == (256, 256)


def test_model_may_be_omitted_and_alias_is_accepted(stacks):
    """Task test 7 (second half): omitted works, an alias works, an unknown 404s."""
    stack = stacks(aliases=("qwen-turbo", "collective-image"))
    client = openai.OpenAI(base_url=stack.base_url, api_key="x")
    assert client.images.generate(prompt="no model").data[0].b64_json
    assert client.images.generate(model="collective-image", prompt="alias").data[0].b64_json
    with pytest.raises(openai.NotFoundError) as excinfo:
        client.images.generate(model="dall-e-3", prompt="gone")
    assert excinfo.value.code == "model_not_found"
    assert excinfo.value.param == "model"
    assert "The model `dall-e-3` does not exist." in excinfo.value.message
