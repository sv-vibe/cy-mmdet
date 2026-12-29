"""Detect objects in images with a built engine."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from cy_mmdet_trt.engine import Engine
from cy_mmdet_trt.model import ENGINE_NAME, Model


class Detections(NamedTuple):
    """Parallel arrays. Boxes are left, top, right, bottom in original image pixels."""

    labels: list[str]
    scores: NDArray[np.float32]
    boxes: NDArray[np.float32]


class Detector:
    def __init__(self, directory: str | Path, device: int = 0) -> None:
        self.model = Model.load(Path(directory))
        self.engine = Engine(Path(directory) / ENGINE_NAME, device)

    def __call__(self, image: NDArray[np.uint8]) -> Detections:
        """Accept an 8-bit BGR image, as cv2.imread returns it."""
        batch, (x, y) = self.model.preprocess(image)
        result = self.engine(batch)
        found, labels = result["dets"][0], result["labels"][0]
        height, width = image.shape[:2]
        boxes = found[:, :4] / np.float32([x, y, x, y])
        boxes = np.clip(boxes, 0, np.float32([width, height, width, height]))
        # The engine fills unused slots with empty boxes or the label -1.
        real = (labels >= 0) & (found[:, 4] > 0) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        names = [self.model.classes[int(index)] for index in labels[real]]
        return Detections(names, found[real, 4], boxes[real])
