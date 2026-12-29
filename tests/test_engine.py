"""Real training, TensorRT export and engine prediction; needs a CUDA GPU and cy-mmdet[deploy]."""

import csv
from pathlib import Path

import numpy as np
import pytest

from cy_mmdet.cli import main

pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")
if (
    not torch.cuda.is_available()
    or "sm_{}{}".format(*torch.cuda.get_device_capability()) not in torch.cuda.get_arch_list()
):
    pytest.skip("this torch build does not support the installed GPU", allow_module_level=True)

STATIC = "detection_tensorrt_static-640x640.py"
DYNAMIC = "detection_tensorrt_dynamic-320x320-1344x1344.py"
# One batch per epoch. Two-stage exports suppress proposals differently, which only a converged
# model hides.
EPOCHS = 300
CASES = {
    "rtmdet/rtmdet_tiny_8xb32-300e_coco.py": STATIC,
    "retinanet/retinanet_r50_fpn_1x_coco.py": DYNAMIC,
    "faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py": DYNAMIC,
    "dino/dino-4scale_r50_8xb2-12e_coco.py": DYNAMIC,
}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return sorted(csv.DictReader(stream), key=lambda row: -float(row["confidence"]))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    size = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None)
    area = [np.prod(box[2:] - box[:2]) for box in (a, b)]
    return float(np.prod(size) / (sum(area) - np.prod(size)))


@pytest.mark.parametrize("config", CASES)
def test_engine_matches_the_checkpoint(config: str, ground_truth: Path, tmp_path: Path) -> None:
    work = tmp_path / "run"
    options = [
        "model.backbone.init_cfg=None",
        f"train_cfg.max_epochs={EPOCHS}",
        f"train_cfg.val_interval={EPOCHS}",
        f"default_hooks.checkpoint.interval={EPOCHS}",
        "train_dataloader.batch_size=4",
        "param_scheduler=None",
        "custom_hooks=[]",
        "optim_wrapper.optimizer.type=AdamW",
        "optim_wrapper.optimizer.lr=0.0002",
        "optim_wrapper.optimizer.weight_decay=0.05",
        "optim_wrapper.optimizer._delete_=True",
    ]
    for loader in ("train", "val"):
        options += [f"{loader}_dataloader.num_workers=0", f"{loader}_dataloader.persistent_workers=False"]
    truth = ["--ground-truth", str(ground_truth)]
    main(["train", config, *truth, "--work-dir", str(work), "--cfg-options", *options])
    checkpoint = str(work / f"epoch_{EPOCHS}.pth")
    image = str(tmp_path / "images" / "val0.png")
    engine = tmp_path / "engine"
    main(["export", checkpoint, "--deploy-config", CASES[config], "--image", image, "--output", str(engine)])
    reference = ["predict", checkpoint, *truth, "--output", str(tmp_path / "torch.csv")]
    if config.startswith("rtmdet"):
        # The exported head suppresses overlaps before boxes are clipped to the image.
        reference += ["--cfg-options", "model.bbox_head.bbox_coder.clip_border=False"]
    main(reference)
    main(
        ["predict", checkpoint, *truth, "--output", str(tmp_path / "trt.csv")]
        + ["--engine", str(engine / "end2end.engine")]
    )

    expected, actual = _rows(tmp_path / "torch.csv"), _rows(tmp_path / "trt.csv")
    confident = [row for row in expected if float(row["confidence"]) >= 0.5]
    assert confident, "the toy training found nothing, so the comparison would be empty"
    boxes = ["bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]
    matched = 0
    for row in confident:
        box = np.array([float(row[key]) for key in boxes])
        matched += any(
            other["image_name"] == row["image_name"]
            and other["instance_label"] == row["instance_label"]
            and abs(float(other["confidence"]) - float(row["confidence"])) < 0.02
            and _iou(box, np.array([float(other[key]) for key in boxes])) > 0.95
            for other in actual
        )
    print(f"{config}: matched {matched} of {len(confident)}")
    assert matched >= 0.95 * len(confident)
