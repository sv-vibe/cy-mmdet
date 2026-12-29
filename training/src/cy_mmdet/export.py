"""Export a checkpoint for cy-mmdet-trt: an ONNX graph and a description of its preprocessing."""

import hashlib
import json
from pathlib import Path
from typing import Any

from cy_mmdet.errors import InputError
from cy_mmdet.predict import load_checkpoint_config

ONNX_NAME = "end2end.onnx"
DESCRIPTION_NAME = "model.json"


def deploy_config_path(name: str) -> Path:
    """Accept a local file or a name from the detection configs shipped with MMDeploy."""
    local = Path(name)
    if local.is_file():
        return local
    import mmdeploy

    shipped = Path(mmdeploy.__file__).parent / "configs" / "mmdet" / "detection" / name
    if not shipped.is_file():
        raise InputError(f"No such MMDeploy detection config: {name}")
    return shipped


def describe(config: Any, deploy: Any, classes: list[str]) -> dict[str, Any]:
    """Record what the runtime must reproduce, and reject a pipeline that it cannot."""
    steps = [step for step in config.test_pipeline if step.type != "LoadAnnotations"]
    kinds = [step.type.removeprefix("mmdet.") for step in steps]
    if kinds not in (
        ["LoadImageFromFile", "Resize", "PackDetInputs"],
        ["LoadImageFromFile", "Resize", "Pad", "PackDetInputs"],
    ):
        raise InputError(f"Unsupported test pipeline: {kinds}")
    resize, pad = steps[1], steps[2] if "Pad" in kinds else None
    if not resize.get("keep_ratio") or isinstance(resize.scale, int | float):
        raise InputError("The test pipeline must resize to a (width, height) scale and keep the ratio")
    size = list(pad.size) if pad else None
    pixel = pad.get("pad_val", 0) if pad else 0
    pixel = pixel.get("img", 0) if isinstance(pixel, dict) else pixel
    shapes = deploy.backend_config.model_inputs[0].input_shapes.input
    fixed = shapes.min_shape == shapes.max_shape
    if fixed and size != [shapes.max_shape[3], shapes.max_shape[2]]:
        raise InputError(
            f"The deploy config fixes the input at {shapes.max_shape[2:]}, but the model pads to {size}; "
            "use a dynamic deploy config"
        )
    processor = config.model.data_preprocessor
    return {
        "format": 1,
        "classes": classes,
        "scale": list(resize.scale),
        "pad_size": size,
        "pad_pixel": list(pixel) if isinstance(pixel, list | tuple) else [pixel] * 3,
        "pad_divisor": processor.get("pad_size_divisor", 1),
        "mean": list(processor.get("mean") or [0, 0, 0]),
        "std": list(processor.get("std") or [1, 1, 1]),
        "rgb": bool(processor.get("bgr_to_rgb", False)),
        "shapes": {name: list(shapes[f"{name}_shape"]) for name in ("min", "opt", "max")},
    }


def export(checkpoint: Path, deploy_config: str, image: Path, output: Path, device: str) -> Path:
    from mmdeploy.apis import torch2onnx
    from mmdet.utils import register_all_modules
    from mmengine.config import Config

    register_all_modules()
    if not device.startswith("cuda"):
        raise InputError("The TensorRT graph can only be traced on a CUDA device")
    config, classes = load_checkpoint_config(checkpoint)
    deploy = Config.fromfile(deploy_config_path(deploy_config))
    if deploy.backend_config.type != "tensorrt":
        raise InputError("The deploy config must target TensorRT")
    description = describe(config, deploy, classes)
    output.mkdir(parents=True, exist_ok=False)
    torch2onnx(str(image), str(output), ONNX_NAME, deploy, config, str(checkpoint), device)
    graph = output / ONNX_NAME
    description["onnx_sha256"] = hashlib.sha256(graph.read_bytes()).hexdigest()
    (output / DESCRIPTION_NAME).write_text(json.dumps(description, indent=2), encoding="utf-8")
    return graph
