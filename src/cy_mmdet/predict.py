"""Write predictions in the CSV format that cy-metrics reads."""

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cy_mmdet.dataset import read_ground_truth, split_images

COLUMNS = ["image_name", "instance_label", "confidence", "bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]


def load_checkpoint_config(checkpoint: Path) -> tuple[Any, list[str]]:
    """Read the config and class names that training stored in the checkpoint."""
    from mmengine.config import Config
    from mmengine.runner.checkpoint import _load_checkpoint

    meta = _load_checkpoint(str(checkpoint), map_location="cpu")["meta"]
    return Config.fromstring(meta["cfg"], ".py"), list(meta["dataset_meta"]["classes"])


def _torch_detector(config: Any, checkpoint: Path, device: str) -> Callable[[str], Any]:
    from mmdet.apis import inference_detector, init_detector

    model = init_detector(config, str(checkpoint), device=device)
    return lambda image: inference_detector(model, image)


def _engine_detector(config: Any, engine: Path, device: str) -> Callable[[str], Any]:
    import torch
    from mmdeploy.apis.utils import build_task_processor
    from mmdeploy.utils import get_input_shape
    from mmengine.config import Config

    deploy = Config.fromfile(engine.parent / "deploy.py")
    processor = build_task_processor(config, deploy, device)
    model = processor.build_backend_model([str(engine)], processor.update_data_preprocessor)
    shape = get_input_shape(deploy)

    def detect(image: str) -> Any:
        inputs, _ = processor.create_input(image, shape)
        with torch.no_grad():
            return model.test_step(inputs)[0]

    return detect


def predict(
    checkpoint: Path,
    ground_truth: Path,
    output: Path,
    splits: list[str],
    device: str,
    engine: Path | None,
    options: dict[str, Any] | None,
) -> int:
    from mmdet.utils import register_all_modules

    register_all_modules()
    images = split_images(read_ground_truth(ground_truth), splits)
    config, classes = load_checkpoint_config(checkpoint)
    if options:
        config.merge_from_dict(options)
    detect = (
        _torch_detector(config, checkpoint, device)
        if engine is None
        else _engine_detector(config, engine, device)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    count = 0
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for name, path in images.itertuples(index=False):
            found = detect(path).pred_instances.cpu()
            for label, score, box in zip(
                found.labels.tolist(), found.scores.tolist(), found.bboxes.tolist(), strict=True
            ):
                writer.writerow([name, classes[label], score, *box])
                count += 1
    pending.replace(output)
    return count
