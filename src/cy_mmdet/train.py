"""Train an MMDetection model on a CY ground truth table."""

from pathlib import Path
from typing import Any

from cy_mmdet.config import bind_dataset, config_path
from cy_mmdet.dataset import class_names, read_ground_truth, write_coco


def train(
    config: str, ground_truth: Path, work_dir: Path, weights: str | None, options: dict[str, Any] | None
) -> None:
    from mmdet.utils import register_all_modules
    from mmengine.config import Config
    from mmengine.runner import Runner

    register_all_modules()
    if work_dir.exists() and any(work_dir.iterdir()):
        raise ValueError(f"The work directory is not empty: {work_dir}")
    frame = read_ground_truth(ground_truth)
    classes = class_names(frame[frame["split"] == "train"])
    unseen = sorted(set(class_names(frame[frame["split"] == "val"])) - set(classes))
    if not classes or unseen:
        raise ValueError(f"The train split must contain every class; missing: {unseen or 'all'}")
    loaded = Config.fromfile(config_path(config))
    files = [write_coco(frame, split, classes, work_dir / f"{split}.json") for split in ("train", "val")]
    bind_dataset(loaded, *files, classes)
    loaded.work_dir = str(work_dir)
    if weights is not None:
        loaded.load_from = weights
    loaded.default_hooks.checkpoint.update(save_best="coco/bbox_mAP", rule="greater")
    if options:
        loaded.merge_from_dict(options)
    Runner.from_cfg(loaded).train()
