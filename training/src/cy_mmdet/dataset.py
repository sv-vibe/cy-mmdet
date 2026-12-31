"""Convert the CY ground truth CSV to the COCO files that MMDetection reads."""

import json
import os
from pathlib import Path

import pandas as pd
from detection_dataset_contract import read_published_csv
from PIL import Image

from cy_mmdet.errors import InputError

BOX = ["bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]


def read_ground_truth(path: Path) -> pd.DataFrame:
    """Read a validated table with numeric boxes and absolute image paths."""
    root = path.resolve().parent
    dataset = read_published_csv(path.read_bytes(), resolve_path=lambda name: (root / name).resolve())
    frame = dataset.execution_frame()
    frame["image_path"] = [str((root / name).resolve()) for name in frame["image_path"]]
    return frame


def class_names(frame: pd.DataFrame) -> list[str]:
    """Order classes by name, so the same table always gives the same class indices."""
    labels = frame["instance_label"]
    return sorted({str(label) for label in labels[_labelled(frame)]})


def _labelled(frame: pd.DataFrame) -> pd.Series:
    labels = frame["instance_label"]
    return labels.notna() & (labels.astype(str) != "")


def split_images(frame: pd.DataFrame, splits: list[str]) -> pd.DataFrame:
    """List each image of the selected splits once."""
    missing = sorted(set(splits) - set(frame["split"]))
    if missing:
        raise InputError(f"Ground truth has no images in split: {', '.join(missing)}")
    return frame[frame["split"].isin(splits)].drop_duplicates("image_name")[["image_name", "image_path"]]


def write_coco(frame: pd.DataFrame, split: str, classes: list[str], output: Path) -> Path:
    """Write one split, keeping images without objects as negatives."""
    index = {name: position for position, name in enumerate(classes)}
    images, annotations = [], []
    rows = {name: group for name, group in frame[_labelled(frame)].groupby("image_name", sort=False)}
    for image_id, image in enumerate(split_images(frame, [split]).itertuples(index=False), start=1):
        with Image.open(image.image_path) as opened:
            width, height = opened.size
            # MMDetection decodes with the EXIF rotation applied, which would shift every box.
            if opened.getexif().get(0x0112, 1) != 1:
                raise InputError(f"Image has an EXIF rotation; save it upright first: {image.image_path}")
        images.append({"id": image_id, "file_name": image.image_path, "width": width, "height": height})
        if image.image_name not in rows:
            continue
        for label, *box in rows[image.image_name][["instance_label", *BOX]].itertuples(index=False):
            left, top, right, bottom = map(float, box)
            size = [right - left, bottom - top]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": index[str(label)],
                    "bbox": [left, top, *size],
                    "area": size[0] * size[1],
                    "iscrowd": 0,
                }
            )
    categories = [{"id": position, "name": name} for name, position in index.items()]
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"images": images, "annotations": annotations, "categories": categories}
    # Every distributed rank writes the same file, so replace it in one step.
    pending = output.with_name(f"{output.name}.{os.getpid()}")
    pending.write_text(json.dumps(payload), encoding="utf-8")
    pending.replace(output)
    return output
