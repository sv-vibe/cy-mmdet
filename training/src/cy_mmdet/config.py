"""Bind an upstream MMDetection config to one dataset."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cy_mmdet.errors import InputError

COCO_CLASSES = 80


def _nodes(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _nodes(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _nodes(item)


def config_path(name: str) -> Path:
    """Accept a local file or a path inside the configs shipped with MMDetection."""
    local = Path(name)
    if local.is_file():
        return local
    import mmdet

    shipped = Path(mmdet.__file__).parent / ".mim" / "configs" / name
    if not shipped.is_file():
        raise InputError(f"No such MMDetection config: {name}")
    return shipped


def bind_dataset(config: Any, train: Path, val: Path, classes: list[str]) -> None:
    """Point every dataset at the converted files and size every head for the classes."""
    model = config.model
    if any(key in node for node in _nodes(model) for key in ("mask_head", "semantic_head", "panoptic_head")):
        raise InputError("Only box detectors are supported; this config predicts masks")
    heads = [node for node in _nodes(model) if node.get("num_classes") == COCO_CLASSES]
    if not heads:
        raise InputError(f"The config has no head with the {COCO_CLASSES} COCO classes to replace")
    for head in heads:
        head["num_classes"] = len(classes)

    def bind(loader: Any, annotations: Path) -> None:
        datasets = [node for node in _nodes(loader) if node.get("type") == "CocoDataset"]
        if not datasets:
            raise InputError("The config must use CocoDataset")
        for dataset in datasets:
            dataset.update(
                ann_file=str(annotations),
                data_root="",
                # Relative names start at the annotation file; absolute names ignore the prefix.
                data_prefix={"img": str(annotations.resolve().parent)},
                metainfo={"classes": tuple(classes)},
            )

    bind(config.train_dataloader, train)
    # CY scores the test split itself, so the MMDetection test loop never sees it.
    for loader in ("val_dataloader", "test_dataloader"):
        bind(config[loader], val)
        for node in _nodes(config[loader]):
            if node.get("type") == "CocoDataset":
                node["test_mode"] = True
    for evaluator in ("val_evaluator", "test_evaluator"):
        config[evaluator] = {"type": "CocoMetric", "ann_file": str(val), "metric": "bbox"}
