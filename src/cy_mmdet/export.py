"""Export a trained checkpoint to ONNX and a TensorRT engine through MMDeploy."""

import shutil
from pathlib import Path

from cy_mmdet.predict import load_checkpoint_config

ONNX_NAME = "end2end.onnx"
ENGINE_NAME = "end2end.engine"


def deploy_config_path(name: str) -> Path:
    """Accept a local file or a name from the detection configs shipped with MMDeploy."""
    local = Path(name)
    if local.is_file():
        return local
    import mmdeploy

    shipped = Path(mmdeploy.__file__).parent / "configs" / "mmdet" / "detection" / name
    if not shipped.is_file():
        raise ValueError(f"No such MMDeploy detection config: {name}")
    return shipped


def export(checkpoint: Path, deploy_config: str, image: Path, output: Path, device: str) -> Path:
    from mmdeploy.apis import torch2onnx
    from mmdeploy.apis.tensorrt import onnx2tensorrt
    from mmdeploy.backend.tensorrt.init_plugins import get_ops_path
    from mmdet.utils import register_all_modules
    from mmengine.config import Config

    register_all_modules()
    if not device.startswith("cuda"):
        raise ValueError("TensorRT export needs a CUDA device")
    if not Path(get_ops_path()).is_file():
        raise RuntimeError("The MMDeploy TensorRT plugin is missing; install cy-mmdet[deploy]")
    config, _ = load_checkpoint_config(checkpoint)
    deploy = Config.fromfile(deploy_config_path(deploy_config))
    if deploy.backend_config.type != "tensorrt":
        raise ValueError("The deploy config must target TensorRT")
    output.mkdir(parents=True, exist_ok=False)
    # Prediction with the engine needs the same deploy settings, flattened beside it.
    deploy.dump(output / "deploy.py")
    shutil.copyfile(image, output / f"sample{image.suffix}")
    torch2onnx(str(image), str(output), ONNX_NAME, deploy, config, str(checkpoint), device)
    onnx2tensorrt(str(output), ENGINE_NAME, 0, deploy, str(output / ONNX_NAME), device)
    engine = output / ENGINE_NAME
    if not engine.is_file():
        raise RuntimeError("MMDeploy did not write a TensorRT engine; see the messages above")
    return engine
