"""The env contract is a deployment interface; pin it."""

from __future__ import annotations

import pytest

from openai_images.config import Config

DOCUMENTED_DEFAULTS = {
    "COMFY_URL": "http://127.0.0.1:8188",
    "LISTEN_HOST": "0.0.0.0",
    "LISTEN_PORT": "8000",
    "MODEL_ID": "qwen-image-2.1-turbo",
    "MODEL_ALIASES": "",
    "UNET_FILE": "qwen_image_2.1_turbo_nvfp4_BdB_SR.safetensors",
    "CLIP_FILE": "qwen3vl_8b_turbo_nvfp4.safetensors",
    "VAE_FILE": "qwen_image_2.1_vae_bf16.safetensors",
    "COMFY_INPUT_DIR": "/comfy/input",
    "COMFY_OUTPUT_DIR": "/comfy/output",
    "REQUEST_TIMEOUT_S": "300",
    "MAX_PIXELS": "4194304",
    "MIN_EDGE": "256",
    "MAX_EDGE": "2560",
    "API_KEY": "",
}


def test_defaults_are_the_documented_ones(monkeypatch):
    for name in DOCUMENTED_DEFAULTS:
        monkeypatch.delenv(name, raising=False)
    cfg = Config.from_env()
    assert cfg.comfy_url == "http://127.0.0.1:8188"
    assert (cfg.listen_host, cfg.listen_port) == ("0.0.0.0", 8000)
    assert cfg.model_id == "qwen-image-2.1-turbo" and cfg.model_aliases == ()
    assert cfg.unet_file.endswith("BdB_SR.safetensors")
    assert cfg.clip_file == "qwen3vl_8b_turbo_nvfp4.safetensors"
    assert cfg.vae_file == "qwen_image_2.1_vae_bf16.safetensors"
    assert (cfg.input_dir, cfg.output_dir) == ("/comfy/input", "/comfy/output")
    assert cfg.request_timeout_s == 300.0
    assert (cfg.max_pixels, cfg.min_edge, cfg.max_edge) == (4194304, 256, 2560)
    assert cfg.api_key == ""


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("COMFY_URL", "http://comfy.default.svc.cluster.local:8188/")
    monkeypatch.setenv("MODEL_ID", "collective-image")
    monkeypatch.setenv("MODEL_ALIASES", " qwen-image-2.1-turbo , ,image,")
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "45")
    monkeypatch.setenv("MAX_PIXELS", "2073600")
    monkeypatch.setenv("MIN_EDGE", "512")
    monkeypatch.setenv("MAX_EDGE", "1920")
    monkeypatch.setenv("API_KEY", "  s3cret  ")
    monkeypatch.setenv("LISTEN_PORT", "8080")
    cfg = Config.from_env()
    assert cfg.comfy_url == "http://comfy.default.svc.cluster.local:8188"  # no trailing slash
    assert cfg.model_id == "collective-image"
    assert cfg.model_aliases == ("qwen-image-2.1-turbo", "image")
    assert cfg.known_models == ("collective-image", "qwen-image-2.1-turbo", "image")
    assert cfg.request_timeout_s == 45.0
    assert (cfg.max_pixels, cfg.min_edge, cfg.max_edge) == (2073600, 512, 1920)
    assert cfg.listen_port == 8080
    assert cfg.api_key == "  s3cret  "  # verbatim: whitespace in a secret is the operator's choice


def test_broken_numbers_are_loud(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "soon")
    with pytest.raises(RuntimeError, match="REQUEST_TIMEOUT_S"):
        Config.from_env()
    monkeypatch.delenv("REQUEST_TIMEOUT_S")
    monkeypatch.setenv("MAX_PIXELS", "")  # empty means "use the default"
    monkeypatch.setenv("MIN_EDGE", "wide")
    with pytest.raises(RuntimeError, match="MIN_EDGE"):
        Config.from_env()


def test_max_pixels_and_edges_drive_the_size_rule(stacks, monkeypatch):
    """A tighter deployment must reject sizes the old one accepted."""
    import httpx
    from conftest import MODEL_ID

    stack = stacks(max_pixels=1_048_576, min_edge=512, max_edge=1024)
    ok = httpx.post(stack.raw_url + "/v1/images/generations", json={"model": MODEL_ID, "prompt": "p", "size": "1024x1024"}, timeout=30.0)
    assert ok.status_code == 200
    for size in ("256x256", "2048x512", "1024x1040"):
        response = httpx.post(stack.raw_url + "/v1/images/generations", json={"model": MODEL_ID, "prompt": "p", "size": size}, timeout=30.0)
        assert response.status_code == 400, size
        assert response.json()["error"]["param"] == "size"
        assert "1048576" in response.json()["error"]["message"] or "512" in response.json()["error"]["message"]
