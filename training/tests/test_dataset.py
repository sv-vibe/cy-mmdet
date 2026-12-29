import json
from pathlib import Path

import pytest
from PIL import Image

from cy_mmdet.dataset import class_names, read_ground_truth, split_images, write_coco


def test_split_converts_to_coco_and_keeps_empty_images(ground_truth: Path, tmp_path: Path) -> None:
    frame = read_ground_truth(ground_truth)
    classes = class_names(frame)
    assert classes == ["car", "person"]
    coco = json.loads(write_coco(frame, "train", classes, tmp_path / "out" / "train.json").read_text())
    assert len(coco["images"]) == 4
    assert len(coco["annotations"]) == 6
    assert {item["image_id"] for item in coco["annotations"]} == {1, 2, 3}
    assert all(item["bbox"][2:] == [45.0, 50.0] for item in coco["annotations"])
    assert coco["images"][0]["width"] == 128
    assert coco["categories"] == [{"id": 0, "name": "car"}, {"id": 1, "name": "person"}]


def test_missing_split_is_rejected(ground_truth: Path) -> None:
    frame = read_ground_truth(ground_truth)
    with pytest.raises(ValueError, match="no images in split: holdout"):
        split_images(frame, ["val", "holdout"])


def test_rotated_image_is_rejected(ground_truth: Path, tmp_path: Path) -> None:
    path = tmp_path / "images" / "train0.png"
    with Image.open(path) as image:
        exif = image.getexif()
        exif[0x0112] = 6
        image.save(path, exif=exif)
    with pytest.raises(ValueError, match="EXIF rotation"):
        write_coco(read_ground_truth(ground_truth), "train", ["car", "person"], tmp_path / "train.json")


def test_relative_image_names_start_at_the_annotation_file(ground_truth: Path, tmp_path: Path) -> None:
    from mmdet.registry import DATASETS
    from mmdet.utils import register_all_modules
    from mmengine.config import Config

    from cy_mmdet.config import bind_dataset, config_path

    register_all_modules()
    absolute = write_coco(read_ground_truth(ground_truth), "train", ["car", "person"], tmp_path / "a.json")
    records = json.loads(absolute.read_text())
    for image in records["images"]:
        image["file_name"] = str(Path(image["file_name"]).relative_to(tmp_path))
    relative = tmp_path / "r.json"
    relative.write_text(json.dumps(records))
    paths = []
    for file in (absolute, relative):
        config = Config.fromfile(config_path("retinanet/retinanet_r50_fpn_1x_coco.py"))
        bind_dataset(config, file, file, ["car", "person"])
        dataset = DATASETS.build(config.train_dataloader.dataset)
        paths.append([dataset.get_data_info(index)["img_path"] for index in range(len(dataset))])
    assert paths[0] == paths[1]
    assert all(Path(path).is_file() for path in paths[1])
