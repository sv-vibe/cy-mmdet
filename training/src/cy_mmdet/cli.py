"""Command line entry point."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from detection_dataset_contract import ContractError

from cy_mmdet.errors import InputError


def _parser() -> argparse.ArgumentParser:
    from mmengine.config import DictAction

    parser = argparse.ArgumentParser(prog="cy-mmdet", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train on a ground truth CSV")
    train.add_argument("config", help="MMDetection config: a file or a shipped path")
    train.add_argument("--ground-truth", type=Path, required=True)
    train.add_argument("--work-dir", type=Path, required=True)
    train.add_argument("--weights", help="initial weights: a file or URL")
    train.add_argument("--amp", action="store_true", help="train in mixed precision")
    train.add_argument("--resume", action="store_true", help="continue the run in --work-dir")

    predict = commands.add_parser("predict", help="write predictions for cy-metrics")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("--ground-truth", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--splits", nargs="+", default=["val", "test"])
    predict.add_argument("--device", default="cuda:0")

    export = commands.add_parser("export", help="write the ONNX model for cy-mmdet-trt")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--deploy-config", required=True, help="MMDeploy config: a file or a shipped name")
    export.add_argument("--image", type=Path, required=True, help="sample image for tracing")
    export.add_argument("--output", type=Path, required=True, help="new directory")
    export.add_argument("--device", default="cuda:0")

    for command in (train, predict):
        command.add_argument("--cfg-options", nargs="+", action=DictAction, metavar="KEY=VALUE")
    return parser


def _disable_vendor_requests() -> None:
    """Keep optional packages, which MMDetection imports when present, from contacting vendors."""
    for name in ("NO_ALBUMENTATIONS_UPDATE", "ORT_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ.setdefault(name, "1")
    # MMDetection would import the OneDL cloud client for OneDL datasets, which this package never uses.
    sys.modules.setdefault("onedl", None)  # type: ignore[arg-type]


def main(argv: Sequence[str] | None = None) -> None:
    _disable_vendor_requests()
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            from cy_mmdet.train import train

            train(
                args.config,
                args.ground_truth,
                args.work_dir,
                args.weights,
                args.cfg_options,
                amp=args.amp,
                resume=args.resume,
            )
        elif args.command == "predict":
            from cy_mmdet.predict import predict

            count = predict(
                args.checkpoint,
                args.ground_truth,
                args.output,
                args.splits,
                args.device,
                args.cfg_options,
            )
            print(f"Wrote {count} predictions to {args.output}")
        else:
            from cy_mmdet.export import export

            engine = export(args.checkpoint, args.deploy_config, args.image, args.output, args.device)
            print(f"Wrote {engine}")
    except (OSError, InputError, ContractError) as error:
        parser.error(str(error))
