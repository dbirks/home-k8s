"""Pure-function guards: path containment, message trimming, filename shape, graph edges."""

from __future__ import annotations

import pytest

from openai_images.comfy import _safe_output_path, trim
from openai_images.config import Config
from openai_images.errors import OpenAIError
from openai_images.graph import TURBO_SIGMAS, edit_graph, generation_graph, save_prefix
from openai_images.images import input_file_name
from openai_images.params import MAX_PROMPT_CHARS, parse_params

CFG = Config(model_aliases=("image",))


def test_output_path_must_stay_inside_the_shared_volume():
    base = "/comfy/output"
    assert _safe_output_path(base, "oai", "x.png").as_posix() == "/comfy/output/oai/x.png"
    assert _safe_output_path(base, "", "x.png").as_posix() == "/comfy/output/x.png"  # no prefix subfolder
    assert _safe_output_path(base, "oai/nested", "x.png").as_posix() == "/comfy/output/oai/nested/x.png"
    for subfolder, filename in [
        ("../../etc", "passwd"),
        ("oai/../../../etc", "passwd"),
        ("oai", "../secrets"),
        ("/etc", "passwd"),
        ("oai", "/etc/passwd"),
        ("oai", "sub/x.png"),
        ("oai", "..%2fx.png"[:-5] + "/x.png"),
        ("oai\\..\\..\\etc", "passwd"),
        (".", "x.png"),
        ("..", "x.png"),
        ("oai", ""),
        ("oai", "."),
    ]:
        assert _safe_output_path(base, subfolder, filename) is None, (subfolder, filename)


def test_trim_collapses_and_cuts():
    assert trim("a\n  b\t\tc") == "a b c"
    assert trim("x" * 50, 20) == "x" * 19 + "…"
    assert len(trim("y " * 500, 400)) == 400


def test_input_file_name_shape():
    name = input_file_name("req_0123456789abcdef0123456789abcdef", 3)
    assert name == "oai_0123456789abcdef0123456789abcdef_3.png"
    assert input_file_name("0123456789abcdef0123456789abcdef", 0).startswith("oai_")
    with pytest.raises(OpenAIError):
        input_file_name("req_not-a-hex-id", 0)


def test_save_prefix_is_the_subfolder_split_point():
    prefix = save_prefix("req_abc", 2)
    assert prefix == "oai/req_abc_2"
    subfolder, _, filename = prefix.rpartition("/")
    assert (subfolder, filename) == ("oai", "req_abc_2")


def test_edit_graph_wires_up_to_sixteen_references():
    graph = edit_graph(
        CFG,
        prompt="p",
        image_names=[f"oai_x_{i}.png" for i in range(16)],
        seed=5,
        prefix="oai/x_0",
    )
    assert [str(21 + i) for i in range(16)] == sorted((nid for nid, n in graph.items() if n["class_type"] == "LoadImage"), key=int)
    for i in range(16):
        assert graph["4"]["inputs"][f"images.image_{i + 1}"] == [str(21 + i), 0]
    assert graph["6"]["inputs"]["latent_image"] == ["4", 2]
    assert "5" not in graph
    assert graph["4"]["inputs"]["resolution"] == 1024
    with pytest.raises(ValueError):
        edit_graph(CFG, prompt="p", image_names=[], seed=1, prefix="oai/x_0")


def test_generation_graph_and_edit_graph_share_the_schedule():
    gen = generation_graph(CFG, prompt="p", width=512, height=512, seed=1, prefix="oai/x_0")
    edit = edit_graph(CFG, prompt="p", image_names=["a.png"], seed=1, prefix="oai/x_0")
    assert gen["12"]["inputs"]["sigmas"] == edit["12"]["inputs"]["sigmas"] == TURBO_SIGMAS
    assert edit["4"]["inputs"]["vae"] == ["3", 0] and "vae" not in gen["4"]["inputs"]
    assert set(gen) - set(edit) == {"5"}
    assert set(edit) - set(gen) == {"21"}


def test_node_ids_are_strings_everywhere():
    graph = generation_graph(CFG, prompt="p", width=512, height=512, seed=1, prefix="oai/x_0")
    for node_id, node in graph.items():
        assert isinstance(node_id, str) and node_id.isdigit()
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert isinstance(value[0], str) and isinstance(value[1], int), (node_id, value)


def test_params_parser_does_not_mutate_its_input():
    payload = {"prompt": "p", "size": "512x512", "n": 2}
    snapshot = dict(payload)
    params = parse_params(payload, CFG, kind="generation")
    assert payload == snapshot
    assert (params.width, params.height, params.n) == (512, 512, 2)
    assert params.background == "opaque" and params.quality == "high"


def test_prompt_length_boundary_is_inclusive():
    parse_params({"prompt": "x" * MAX_PROMPT_CHARS}, CFG, kind="generation")
    with pytest.raises(OpenAIError) as excinfo:
        parse_params({"prompt": "x" * (MAX_PROMPT_CHARS + 1)}, CFG, kind="generation")
    assert excinfo.value.param == "prompt"


def test_alias_model_is_accepted_by_the_parser():
    # an alias resolves to the canonical id; the response has no model field, so
    # what matters is that neither the graph nor the echo depends on the alias
    assert parse_params({"model": "image", "prompt": "p"}, CFG, kind="generation").model == CFG.model_id
    with pytest.raises(OpenAIError) as excinfo:
        parse_params({"model": "other", "prompt": "p"}, CFG, kind="generation")
    assert (excinfo.value.status, excinfo.value.code) == (404, "model_not_found")
