"""Edits: both body encodings, the SDK's image/image[] spellings, reference wiring."""

from __future__ import annotations

import base64
import io
import re

import httpx
import openai
import pytest
from conftest import MODEL_ID, expect_error, make_client, png_bytes, write_file
from PIL import Image

EDITS = "/v1/images/edits"
INPUT_NAME_RE = re.compile(r"^oai_(?P<req>[0-9a-f]{32})_(?P<index>\d)\.png$")


def _data_url(size=(640, 480), subtype="png", payload=None):
    raw = payload if payload is not None else png_bytes(size)
    return f"data:image/{subtype};base64,{base64.b64encode(raw).decode()}"


def _jpeg(size=(320, 256)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 200, 120)).save(buffer, "JPEG")
    return buffer.getvalue()


def _decoded(item) -> Image.Image:
    assert item.b64_json
    return Image.open(io.BytesIO(base64.b64decode(item.b64_json)))


def _load_image_nodes(graph):
    return sorted(nid for nid, node in graph.items() if node["class_type"] == "LoadImage")


def _reference(tmp_path, name="ref.png", size=(640, 480)) -> str:
    return str(write_file(tmp_path, name, png_bytes(size)))


# --------------------------------------------------------------------------
# task test 3: official client, one file and a list of files
# --------------------------------------------------------------------------
def test_single_file_edit_wires_one_reference(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    with open(_reference(tmp_path), "rb") as handle:
        response = client.images.edit(model=MODEL_ID, image=handle, prompt="make it night")

    assert response.size == "640x480"  # the size the engine derived from the reference
    assert _decoded(response.data[0]).size == (640, 480)
    graph = stack.fake.graphs[0]
    assert _load_image_nodes(graph) == ["21"]
    name = graph["21"]["inputs"]["image"]
    assert INPUT_NAME_RE.match(name), name
    assert graph["4"]["inputs"]["images.image_1"] == ["21", 0]
    assert graph["4"]["inputs"]["vae"] == ["3", 0]
    assert "images.image_2" not in graph["4"]["inputs"]
    assert graph["4"]["inputs"]["clip"] == ["2", 0]
    assert graph["4"]["inputs"]["prompt"] == "make it night"
    # size "auto" -> the encoder's latent output (index 2), and no EmptyLatentImage
    assert graph["6"]["inputs"]["latent_image"] == ["4", 2]
    assert "5" not in graph
    assert stack.fake.opened_inputs == [name]  # it really was on the shared volume
    assert stack.files(stack.input_dir) == []  # ...and deleted again (task test 3)
    assert stack.files(stack.output_dir) == []  # task test 10


def test_list_of_two_files_uses_image_brackets(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    first = _reference(tmp_path, "a.png", (640, 480))
    second = str(write_file(tmp_path, "b.jpg", _jpeg()))
    with open(first, "rb") as one, open(second, "rb") as two:
        response = client.images.edit(model=MODEL_ID, image=[one, two], prompt="two references")

    graph = stack.fake.graphs[0]
    assert _load_image_nodes(graph) == ["21", "22"]
    names = [graph[str(21 + i)]["inputs"]["image"] for i in range(2)]
    assert all(INPUT_NAME_RE.match(n) for n in names) and len(set(names)) == 2
    assert graph["4"]["inputs"]["images.image_1"] == ["21", 0]
    assert graph["4"]["inputs"]["images.image_2"] == ["22", 0]
    assert graph["4"]["inputs"]["vae"] == ["3", 0]
    assert graph["6"]["inputs"]["latent_image"] == ["4", 2]
    # the first reference drives the auto size, and it arrived first
    assert stack.fake.opened_inputs == [names[0]]
    assert response.size == "640x480"
    assert stack.files(stack.input_dir) == []


def test_explicit_size_on_an_edit_keeps_the_empty_latent(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    with open(_reference(tmp_path), "rb") as handle:
        response = client.images.edit(
            model=MODEL_ID, image=handle, prompt="square please", size="768x768", output_format="jpeg"
        )
    graph = stack.fake.graphs[0]
    assert graph["5"]["class_type"] == "EmptyLatentImage"
    assert graph["5"]["inputs"] == {"width": 768, "height": 768, "batch_size": 1}
    assert graph["6"]["inputs"]["latent_image"] == ["5", 0]
    assert response.size == "768x768"
    assert _decoded(response.data[0]).format == "JPEG"
    assert stack.fake.render_sizes == [(768, 768)]


def test_mixed_image_spellings_concatenate_in_order(stacks, tmp_path):
    stack = stacks()
    paths = [
        str(write_file(tmp_path, f"m{index}.png", png_bytes(size, (index, index, index))))
        for index, size in enumerate([(320, 320), (256, 256), (272, 272)])
    ]
    # deliberately open in bulk: httpx needs them all alive at once (closed in finally)
    handles = [open(path, "rb") for path in paths]  # noqa: SIM115
    try:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={"prompt": "mixed"},
            files=[
                ("image", ("a.png", handles[0], "image/png")),
                ("image[]", ("b.png", handles[1], "image/png")),
                ("image[]", ("c.png", handles[2], "image/png")),
            ],
            timeout=30.0,
        )
    finally:
        for handle in handles:
            handle.close()
    assert response.status_code == 200, response.text[:300]
    graph = stack.fake.graphs[0]
    names = [graph[nid]["inputs"]["image"] for nid in ("21", "22", "23")]
    assert [int(INPUT_NAME_RE.match(name)["index"]) for name in names] == [0, 1, 2]
    # only the first reference sets the auto size, which is all the fake opens
    assert stack.fake.opened_inputs == names[:1]
    assert response.json()["size"] == "320x320"


def test_same_seed_and_prefix_per_request_but_distinct_files(stacks, tmp_path):
    """n=2 on an edit reuses the reference files; each prompt gets its own seed/prefix."""
    stack = stacks()
    client = make_client(stack)
    with open(_reference(tmp_path), "rb") as handle:
        response = client.images.edit(model=MODEL_ID, image=handle, prompt="two takes", n=2,
                                      extra_body={"seed": 100})
    assert len(response.data) == 2
    assert [stack.fake.seed(i) for i in (0, 1)] == [100, 101]
    prefixes = [stack.fake.node(i, "8")["inputs"]["filename_prefix"] for i in (0, 1)]
    assert prefixes[0] != prefixes[1]
    assert [p.rsplit("_", 1)[1] for p in prefixes] == ["0", "1"]
    names = [stack.fake.node(i, "21")["inputs"]["image"] for i in (0, 1)]
    assert len(set(names)) == 1  # the uploaded reference is written once per request
    assert stack.files(stack.input_dir) == []


# --------------------------------------------------------------------------
# task test 4: the application/json edit body
# --------------------------------------------------------------------------
def test_json_edit_with_data_url(stacks):
    stack = stacks()
    response = httpx.post(
        stack.raw_url + EDITS,
        json={"model": MODEL_ID, "prompt": "from a data url", "images": [{"image_url": _data_url()}]},
        timeout=30.0,
    )
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert body["size"] == "640x480"
    assert set(body["data"][0]) == {"b64_json"}
    graph = stack.fake.graphs[0]
    assert graph["21"]["class_type"] == "LoadImage"
    assert graph["4"]["inputs"]["images.image_1"] == ["21", 0]
    assert stack.files(stack.input_dir) == []


@pytest.mark.parametrize("subtype", ["png", "jpeg", "webp"])
def test_json_edit_accepts_all_three_data_formats(stacks, subtype):
    stack = stacks()
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (5, 5, 5)).save(buffer, subtype.upper())
    response = httpx.post(
        stack.raw_url + EDITS,
        json={"prompt": "fmt", "images": [{"image_url": _data_url((256, 256), subtype, buffer.getvalue())}]},
        timeout=30.0,
    )
    assert response.status_code == 200, response.text[:300]
    assert response.json()["size"] == "256x256"


def test_json_edit_reference_rules(stack, http):
    good = {"image_url": _data_url((64, 64))}
    base = {"prompt": "p"}
    expect_error(http.post(EDITS, json={**base}), 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": []}), 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": "not-a-list"}), 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [[]]}), 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [{"image_url": _data_url(), "extra": 1}]}),
                 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [good] * 17}), 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [{"image_url": _data_url(), "file_id": "file-a"}]}),
                 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [{"image_url": "data:image/gif;base64,AAAA"}]}),
                 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [{"image_url": "data:image/png;base64,!!!!"}]}),
                 400, "invalid_request_error", "images")
    expect_error(http.post(EDITS, json={**base, "images": [{"image_url": "data:application/pdf;base64,JVBERi0="}]}),
                 400, "invalid_request_error", "images")
    # and the ones that must keep working
    assert http.post(EDITS, json={**base, "images": [good]}).status_code == 200


def test_never_fetches_remote_urls(stack, http):
    """SSRF: an http(s) image_url is a hard 400, and no request leaves the process."""
    error = expect_error(
        http.post(EDITS, json={"prompt": "p", "images": [{"image_url": "https://example.com/a.png"}]}),
        400,
        "invalid_request_error",
        "images",
    )
    assert "only base64 data URLs are supported" in error["message"]
    for scheme in ("http://", "ftp://", "file:///etc/passwd", "gopher://x:1/"):
        expect_error(
            http.post(EDITS, json={"prompt": "p", "images": [{"image_url": f"{scheme}a.png"}]}),
            400,
            "invalid_request_error",
            "images",
        )
    assert stack.fake.submits == 0


# --------------------------------------------------------------------------
# mask / markup
# --------------------------------------------------------------------------
def test_mask_and_markup_are_refused_in_both_encodings(stack, tmp_path):
    ref = _reference(tmp_path, "m.png")
    with open(ref, "rb") as handle, open(ref, "rb") as mask:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={"prompt": "masked"},
            files={"image": ("ref.png", handle, "image/png"), "mask": ("mask.png", mask, "image/png")},
            timeout=30.0,
        )
    error = expect_error(response, 400, "invalid_request_error", "mask")
    assert "without inpainting" in error["message"]

    with open(ref, "rb") as handle, open(ref, "rb") as markup:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={"prompt": "marked"},
            files={"image[]": ("ref.png", handle, "image/png"), "markup": ("m.png", markup, "image/png")},
            timeout=30.0,
        )
    expect_error(response, 400, "invalid_request_error", "markup")

    expect_error(
        httpx.post(
            stack.raw_url + EDITS,
            json={"prompt": "p", "images": [{"image_url": _data_url()}], "mask": {"image_url": _data_url()}},
            timeout=30.0,
        ),
        400,
        "invalid_request_error",
        "mask",
    )
    assert stack.files(stack.input_dir) == []


# --------------------------------------------------------------------------
# multipart text fields
# --------------------------------------------------------------------------
def test_multipart_text_fields_are_coerced(stacks, tmp_path):
    stack = stacks()
    with open(_reference(tmp_path, "coerce.png", (512, 512)), "rb") as handle:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={
                "model": MODEL_ID,
                "prompt": "fields",
                "n": "2",
                "size": "512x512",
                "output_format": "jpeg",
                "output_compression": "60",
                "quality": "high",
                "background": "opaque",
                "seed": "7",
                "stream": "false",
                "partial_images": "0",
                "user": "someone",
            },
            files=[("image[]", ("ref.png", handle, "image/png"))],
            timeout=60.0,
        )
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert len(body["data"]) == 2 and body["output_format"] == "jpeg" and body["size"] == "512x512"
    assert [stack.fake.seed(i) for i in (0, 1)] == [7, 8]
    raw = base64.b64decode(body["data"][0]["b64_json"])
    assert Image.open(io.BytesIO(raw)).format == "JPEG"


@pytest.mark.parametrize(
    ("field", "value", "param"),
    [
        ("n", "two", "n"),
        ("n", "0", "n"),
        ("seed", "abc", "seed"),
        ("output_compression", "150", "output_compression"),
        ("partial_images", "9", "partial_images"),
        ("stream", "yes", "stream"),
        ("size", "big", "size"),
        ("background", "transparent", "background"),
        ("quality", "gold", "quality"),
        ("response_format", "url", "response_format"),
        ("model", "nope", None),
    ],
)
def test_bad_multipart_text_fields(stack, tmp_path, field, value, param):
    with open(_reference(tmp_path, "bad-field.png"), "rb") as handle:
        response = httpx.post(
            stack.raw_url + EDITS,
            data={"prompt": "p", field: value},
            files=[("image[]", ("ref.png", handle, "image/png"))],
            timeout=30.0,
        )
    if param is None:
        expect_error(response, 404, "invalid_request_error", "model", "model_not_found")
    else:
        expect_error(response, 400, "invalid_request_error", param)


# --------------------------------------------------------------------------
# uploads that are not images / too many / too big
# --------------------------------------------------------------------------
def test_uploads_must_be_images(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    gif = io.BytesIO()
    Image.new("P", (64, 64)).save(gif, "GIF")
    with pytest.raises(openai.BadRequestError) as excinfo:
        client.images.edit(model=MODEL_ID, image=io.BytesIO(gif.getvalue()), prompt="gif pretending to be png")
    assert excinfo.value.param == "image"
    assert "GIF" in excinfo.value.message

    text = write_file(tmp_path, "notes.txt", b"not an image at all")
    with pytest.raises(openai.BadRequestError) as excinfo, open(text, "rb") as handle:
        client.images.edit(model=MODEL_ID, image=handle, prompt="txt pretending to be png")
    assert excinfo.value.param == "image"
    assert stack.files(stack.input_dir) == []


def test_too_many_uploads(stacks, tmp_path):
    stack = stacks()
    client = make_client(stack)
    handles = []
    try:
        for index in range(17):
            path = write_file(tmp_path, f"many-{index}.png", png_bytes((64, 64), (index, 0, 0)))
            handles.append(open(path, "rb"))  # noqa: SIM115
        with pytest.raises(openai.BadRequestError) as excinfo:
            client.images.edit(model=MODEL_ID, image=handles, prompt="seventeen references")
        assert excinfo.value.param == "image"
        assert "16" in excinfo.value.message
    finally:
        for handle in handles:
            handle.close()


def test_data_url_over_20_mib_is_a_400_not_a_413(stacks):
    """The per-reference limit fires before the body limit, and names 'images'."""
    stack = stacks()
    huge = "data:image/png;base64," + "A" * (20_971_520 + 1)
    response = httpx.post(
        stack.raw_url + EDITS,
        json={"prompt": "huge", "images": [{"image_url": huge}]},
        timeout=120.0,
    )
    expect_error(response, 400, "invalid_request_error", "images")
    assert "20971520" in response.json()["error"]["message"]
    assert stack.files(stack.input_dir) == []


def test_upload_over_50_mb_is_refused(stacks):
    stack = stacks()
    client = make_client(stack)
    big = io.BytesIO(b"\0" * (50 * 1024 * 1024 + 1))
    with pytest.raises(openai.BadRequestError) as excinfo:
        client.images.edit(model=MODEL_ID, image=big, prompt="huge")
    assert excinfo.value.param == "image"
    assert "52428800" in excinfo.value.message  # 50 MiB, spelled out
    assert stack.fake.submits == 0


def test_missing_image_in_multipart(stack, http):
    expect_error(
        http.post(EDITS, data={"prompt": "no picture"}, files={"unused": ("x.txt", b"x", "text/plain")}),
        400,
        "invalid_request_error",
        "image",
    )
    expect_error(http.post(EDITS, data={"prompt": "no picture"}), 400, "invalid_request_error")


def test_text_plain_edit_body_is_rejected(stack, http):
    response = http.post(EDITS, content=b'{"prompt":"x","images":[]}', headers={"Content-Type": "text/plain"})
    expect_error(response, 400, "invalid_request_error", None)


def test_edit_prompt_rules(stack, http):
    good = {"image_url": _data_url((64, 64))}
    expect_error(
        http.post(EDITS, json={"prompt": "", "images": [good]}), 400, "invalid_request_error", "prompt"
    )
    error = expect_error(
        http.post(EDITS, json={"prompt": "y" * 32001, "images": [good]}), 400, "invalid_request_error", "prompt"
    )
    assert "32000" in error["message"]
    expect_error(http.post(EDITS, json={"images": [good]}), 400, "invalid_request_error", "prompt")


def test_edit_response_is_spec_shaped(stacks, tmp_path):
    """Same response contract as generations: no usage, no url, resolved echoes."""
    stack = stacks()
    client = make_client(stack, _strict_response_validation=True)
    with open(_reference(tmp_path), "rb") as handle:
        response = client.images.edit(model=MODEL_ID, image=handle, prompt="shape")
    assert response.usage is None
    assert response.quality == "high" and response.background == "opaque"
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
    # on the wire the SDK only fills in the optional Image fields as None
    assert set(response.model_dump()["data"][0]) == {"b64_json", "url", "revised_prompt"}
