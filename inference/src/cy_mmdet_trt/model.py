"""The exported model description and the image preprocessing that it defines."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

ONNX_NAME = "end2end.onnx"
ENGINE_NAME = "model.engine"
DESCRIPTION_NAME = "model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Model:
    classes: list[str]
    scale: list[int]
    pad_size: list[int] | None
    pad_pixel: list[float]
    pad_divisor: int
    mean: list[float]
    std: list[float]
    rgb: bool
    shapes: dict[str, list[int]]

    @classmethod
    def load(cls, directory: Path) -> "Model":
        record = json.loads((directory / DESCRIPTION_NAME).read_text(encoding="utf-8"))
        if record.get("format") != 1:
            raise ValueError(f"Unsupported model description in {directory}")
        return cls(**{name: record[name] for name in cls.__dataclass_fields__})

    def preprocess(self, image: NDArray[np.uint8]) -> tuple[NDArray[np.float32], tuple[float, float]]:
        """Return the NCHW input and the (x, y) factors from original to input pixels."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected an 8-bit BGR image of shape (height, width, 3)")
        height, width = image.shape[:2]
        factor = min(max(self.scale) / max(height, width), min(self.scale) / min(height, width))
        size = int(width * factor + 0.5), int(height * factor + 0.5)
        resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        if self.pad_size is not None:
            canvas = np.empty((self.pad_size[1], self.pad_size[0], 3), np.uint8)
            canvas[:] = self.pad_pixel
            canvas[: size[1], : size[0]] = resized
            resized = canvas
        pixels = resized[:, :, ::-1] if self.rgb else resized
        normalized = (pixels.astype(np.float32) - np.float32(self.mean)) / np.float32(self.std)
        rows, columns = (-(-n // self.pad_divisor) * self.pad_divisor for n in resized.shape[:2])
        batch = np.zeros((1, 3, rows, columns), np.float32)
        batch[0, :, : resized.shape[0], : resized.shape[1]] = normalized.transpose(2, 0, 1)
        return batch, (size[0] / width, size[1] / height)
