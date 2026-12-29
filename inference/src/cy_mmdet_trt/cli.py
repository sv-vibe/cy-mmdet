"""Build TensorRT engines from cy-mmdet exports and run them."""

import argparse
import csv
from collections.abc import Iterator, Sequence
from pathlib import Path

COLUMNS = ["image_name", "instance_label", "confidence", "bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]


def _images(table: Path, splits: Sequence[str]) -> Iterator[tuple[str, Path]]:
    """List each image of the selected splits of a CY ground truth CSV once."""
    with table.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] in splits]
    missing = set(splits) - {row["split"] for row in rows}
    if missing:
        raise ValueError(f"Ground truth has no images in split: {', '.join(sorted(missing))}")
    yield from {row["image_name"]: table.parent / row["image_path"] for row in rows}.items()


def predict(engine: Path, table: Path, output: Path, splits: Sequence[str], device: int) -> int:
    """Write the prediction CSV that cy-metrics reads."""
    import cv2

    from cy_mmdet_trt.detector import Detector

    detector, count = Detector(engine, device), 0
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for name, path in _images(table, splits):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None:
                raise ValueError(f"Cannot read the image: {path}")
            for label, score, box in zip(*detector(image), strict=True):
                writer.writerow([name, label, float(score), *map(float, box)])
                count += 1
    pending.replace(output)
    return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cy-mmdet-trt", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build an engine for this GPU")
    build.add_argument("export", type=Path, help="directory written by cy-mmdet export")
    build.add_argument("--output", type=Path, required=True, help="new directory")
    build.add_argument("--fp16", action="store_true")
    build.add_argument("--workspace-gib", type=float, default=2)
    run = commands.add_parser("predict", help="write predictions for cy-metrics")
    run.add_argument("engine", type=Path, help="directory written by cy-mmdet-trt build")
    run.add_argument("--ground-truth", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--splits", nargs="+", default=["val", "test"])
    run.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            from cy_mmdet_trt.engine import build as build_engine

            path = build_engine(args.export, args.output, fp16=args.fp16, workspace_gib=args.workspace_gib)
            print(f"Wrote {path}")
        else:
            count = predict(args.engine, args.ground_truth, args.output, args.splits, args.device)
            print(f"Wrote {count} predictions to {args.output}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
