import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HEADER = "image_name,image_path,instance_label,bbox_x_tl,bbox_y_tl,bbox_x_br,bbox_y_br,split".split(",")


@pytest.fixture
def ground_truth(tmp_path: Path) -> Path:
    """Ten images of flat rectangles in two classes; the last image of each split is empty."""
    random = np.random.default_rng(0)
    rows = []
    for split, count in (("train", 4), ("val", 3), ("test", 3)):
        for number in range(count):
            name = f"{split}{number}.png"
            pixels = np.full((96, 128, 3), 40, dtype=np.uint8)
            objects = [] if number == count - 1 else [("car", (220, 60, 60)), ("person", (60, 60, 220))]
            for column, (label, color) in enumerate(objects):
                left, top = 4 + 62 * column + int(random.integers(0, 10)), int(random.integers(4, 30))
                pixels[top : top + 50, left : left + 45] = color
                rows.append([name, f"images/{name}", label, left, top, left + 45, top + 50, split])
            if not objects:
                rows.append([name, f"images/{name}", "", "", "", "", "", split])
            (tmp_path / "images").mkdir(exist_ok=True)
            Image.fromarray(pixels).save(tmp_path / "images" / name)
    path = tmp_path / "ground_truth.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([HEADER, *rows])
    return path
