"""Real CPU training and prediction; one epoch proves the wiring, not the accuracy."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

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


FAST = [
    "model.backbone.init_cfg=None",
    "train_dataloader.batch_size=2",
    "train_dataloader.num_workers=0",
    "train_dataloader.persistent_workers=False",
    "val_dataloader.num_workers=0",
    "val_dataloader.persistent_workers=False",
]
RTMDET = "rtmdet/rtmdet_tiny_8xb32-300e_coco.py"


def test_interrupted_run_resumes(ground_truth: Path, tmp_path: Path) -> None:
    arguments = ["train", RTMDET, "--ground-truth", str(ground_truth), "--work-dir", str(tmp_path / "run")]
    main(
        [*arguments, "--cfg-options", *FAST, "train_cfg.max_epochs=1", "default_hooks.checkpoint.interval=1"]
    )
    main(
        [*arguments, "--resume", "--cfg-options", *FAST]
        + ["train_cfg.max_epochs=2", "default_hooks.checkpoint.interval=1"]
    )
    last = torch.load(tmp_path / "run" / "epoch_2.pth", map_location="cpu", weights_only=False)
    assert last["meta"]["epoch"] == 2
    assert last["meta"]["iter"] == 4


def test_two_processes_train_together(ground_truth: Path, tmp_path: Path) -> None:
    worker = str(Path(__file__).with_name("cpu_worker.py"))
    config = "retinanet/retinanet_r50_fpn_1x_coco.py"
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", worker]
    command += ["train", config, "--ground-truth", str(ground_truth), "--work-dir", str(tmp_path / "run")]
    command += ["--cfg-options", *FAST, "train_cfg.max_epochs=1", "env_cfg.dist_cfg.backend=gloo"]
    # MMEngine otherwise wraps the model for one GPU per rank.
    command += ["model_wrapper_cfg.type=MMDistributedDataParallel", "model_wrapper_cfg.device_ids=None"]
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    checkpoint = torch.load(tmp_path / "run" / "epoch_1.pth", map_location="cpu", weights_only=False)
    # Two ranks share four images in batches of two, so the epoch has one step.
    assert checkpoint["meta"]["iter"] == 1
