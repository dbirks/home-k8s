"""Pure builders for the ComfyUI API-format prompt graphs.

Both graphs are the author's stock Qwen-Image-2.1-Turbo workflow (8 steps, the
turbo sigma schedule, euler, cfg-less BasicGuider), parameterised only by
prompt / latent size / seed / save prefix. Node ids are strings, links are
``[node_id, output_index]`` pairs, exactly as ``POST /prompt`` expects.
"""

from __future__ import annotations

from typing import Any

from .config import Config

# 8-step turbo schedule; the last sigma is 0.0 so the sampler stops exactly there.
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0"
SAMPLER_NAME = "euler"
CONDITIONING_RESOLUTION = 1024
UNET_NODE = "1"
CLIP_NODE = "2"
VAE_NODE = "3"
TEXT_NODE = "4"
LATENT_NODE = "5"
SAMPLE_NODE = "6"
DECODE_NODE = "7"
SAVE_NODE = "8"
NOISE_NODE = "9"
GUIDER_NODE = "10"
SAMPLER_SELECT_NODE = "11"
SIGMAS_NODE = "12"
FIRST_REFERENCE_NODE = 21

NODE_CLASSES = {
    UNET_NODE: "UNETLoader",
    CLIP_NODE: "CLIPLoader",
    VAE_NODE: "VAELoader",
    TEXT_NODE: "TextEncodeQwenImage21",
    LATENT_NODE: "EmptyLatentImage",
    SAMPLE_NODE: "SamplerCustomAdvanced",
    DECODE_NODE: "VAEDecode",
    SAVE_NODE: "SaveImage",
    NOISE_NODE: "RandomNoise",
    GUIDER_NODE: "BasicGuider",
    SAMPLER_SELECT_NODE: "KSamplerSelect",
    SIGMAS_NODE: "ManualSigmas",
}


def save_prefix(request_id: str, index: int) -> str:
    """SaveImage filename_prefix; ComfyUI splits on '/' into subfolder/name."""
    return f"oai/{request_id}_{index}"


def _loaders(cfg: Config) -> dict[str, dict[str, Any]]:
    return {
        UNET_NODE: {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": cfg.unet_file, "weight_dtype": "default"},
        },
        CLIP_NODE: {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": cfg.clip_file, "type": "qwen_image", "device": "default"},
        },
        VAE_NODE: {"class_type": "VAELoader", "inputs": {"vae_name": cfg.vae_file}},
    }


def _backbone(
    cfg: Config,
    *,
    prompt: str,
    seed: int,
    prefix: str,
    latent_link: list,
    conditioning: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    graph: dict[str, dict[str, Any]] = _loaders(cfg)
    graph[TEXT_NODE] = {"class_type": "TextEncodeQwenImage21", "inputs": conditioning}
    graph[NOISE_NODE] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    graph[GUIDER_NODE] = {
        "class_type": "BasicGuider",
        "inputs": {"model": [UNET_NODE, 0], "conditioning": [TEXT_NODE, 0]},
    }
    graph[SAMPLER_SELECT_NODE] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": SAMPLER_NAME}}
    graph[SIGMAS_NODE] = {"class_type": "ManualSigmas", "inputs": {"sigmas": TURBO_SIGMAS}}
    graph[SAMPLE_NODE] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": [NOISE_NODE, 0],
            "guider": [GUIDER_NODE, 0],
            "sampler": [SAMPLER_SELECT_NODE, 0],
            "sigmas": [SIGMAS_NODE, 0],
            "latent_image": latent_link,
        },
    }
    graph[DECODE_NODE] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": [SAMPLE_NODE, 0], "vae": [VAE_NODE, 0]},
    }
    graph[SAVE_NODE] = {"class_type": "SaveImage", "inputs": {"images": [DECODE_NODE, 0], "filename_prefix": prefix}}
    return graph


def generation_graph(
    cfg: Config,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    prefix: str,
) -> dict[str, dict[str, Any]]:
    """Text->image: EmptyLatentImage drives the output size."""
    graph = _backbone(
        cfg,
        prompt=prompt,
        seed=seed,
        prefix=prefix,
        latent_link=[LATENT_NODE, 0],
        conditioning={
            "clip": [CLIP_NODE, 0],
            "prompt": prompt,
            "negative_prompt": "",
            "resolution": CONDITIONING_RESOLUTION,
        },
    )
    graph[LATENT_NODE] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    return graph


def edit_graph(
    cfg: Config,
    *,
    prompt: str,
    image_names: list[str],
    seed: int,
    prefix: str,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Reference-image edit: N LoadImage nodes feed the Qwen encoder.

    ``width``/``height`` given -> keep the EmptyLatentImage at that size.
    ``width``/``height`` None (size "auto") -> take latent output 2 of the text
    encoder, i.e. the size the model derives from the first reference image.
    """
    if not image_names:
        raise ValueError("edit_graph needs at least one input image")
    conditioning: dict[str, Any] = {
        "clip": [CLIP_NODE, 0],
        "prompt": prompt,
        "negative_prompt": "",
        "resolution": CONDITIONING_RESOLUTION,
        "vae": [VAE_NODE, 0],
    }
    graph = _backbone(
        cfg,
        prompt=prompt,
        seed=seed,
        prefix=prefix,
        latent_link=[LATENT_NODE, 0] if width else [TEXT_NODE, 2],
        conditioning=conditioning,
    )
    for offset, name in enumerate(image_names):
        node_id = str(FIRST_REFERENCE_NODE + offset)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[TEXT_NODE]["inputs"][f"images.image_{offset + 1}"] = [node_id, 0]
    if width and height:
        graph[LATENT_NODE] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
    return graph
