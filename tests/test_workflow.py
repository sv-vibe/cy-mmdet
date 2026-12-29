"""Real CPU training and prediction; one epoch proves the wiring, not the accuracy."""

import csv
from pathlib import Path

import pytest

from cy_mmdet.cli import main

SETTINGS = {
    "faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py": [],
    "retinanet/retinanet_r50_fpn_1x_coco.py": [],
    "rtmdet/rtmdet_tiny_8xb32-300e_coco.py": ["train_dataloader.batch_size=2"],
}


@pytest.mark.parametrize("config", SETTINGS)
def test_checkpoint_predicts_in_the_cy_format(config: str, ground_truth: Path, tmp_path: Path) -> None:
    work = tmp_path / "run"
    options = ["model.backbone.init_cfg=None", "train_cfg.max_epochs=1", "train_cfg.val_interval=1"]
    for loader in ("train", "val"):
        options += [f"{loader}_dataloader.num_workers=0", f"{loader}_dataloader.persistent_workers=False"]
    main(
        ["train", config, "--ground-truth", str(ground_truth), "--work-dir", str(work), "--cfg-options"]
        + options
        + SETTINGS[config]
    )
    output = tmp_path / "predict.csv"
    common = ["--ground-truth", str(ground_truth), "--output", str(output), "--device", "cpu"]
    main(["predict", str(work / "epoch_1.pth"), *common])
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["image_name"] for row in rows} <= {f"{s}{n}.png" for s in ("val", "test") for n in range(3)}
    assert {row["instance_label"] for row in rows} <= {"car", "person"}
    assert all(0 <= float(row["confidence"]) <= 1 for row in rows)


def test_training_refuses_a_used_directory(ground_truth: Path, tmp_path: Path) -> None:
    config = "retinanet/retinanet_r50_fpn_1x_coco.py"
    with pytest.raises(SystemExit):
        main(["train", config, "--ground-truth", str(ground_truth), "--work-dir", str(tmp_path)])
