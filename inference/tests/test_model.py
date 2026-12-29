import json
from pathlib import Path

import numpy as np
import pytest
from cy_mmdet_trt.model import DESCRIPTION_NAME, Model

RECORD = {
    "format": 1,
    "classes": ["car", "person"],
    "scale": [640, 640],
    "pad_size": [640, 640],
    "pad_pixel": [114, 114, 114],
    "pad_divisor": 1,
    "mean": [0, 0, 0],
    "std": [1, 1, 1],
    "rgb": False,
    "shapes": {name: [1, 3, 640, 640] for name in ("min", "opt", "max")},
}


def _model(directory: Path, **changes: object) -> Model:
    (directory / DESCRIPTION_NAME).write_text(json.dumps(RECORD | changes))
    return Model.load(directory)


def test_fixed_size_keeps_the_ratio_and_pads(tmp_path: Path) -> None:
    batch, factors = _model(tmp_path).preprocess(np.full((100, 200, 3), 50, np.uint8))
    assert batch.shape == (1, 3, 640, 640)
    assert factors == (3.2, 3.2)
    assert (batch[0, :, :320] == 50).all()
    assert (batch[0, :, 320:] == 114).all()


def test_dynamic_size_normalizes_and_pads_to_the_divisor(tmp_path: Path) -> None:
    model = _model(
        tmp_path, scale=[1333, 800], pad_size=None, pad_divisor=32, mean=[10, 20, 30], std=[2, 2, 2], rgb=True
    )
    image = np.zeros((480, 640, 3), np.uint8)
    image[:] = (30, 20, 14)
    batch, factors = model.preprocess(image)
    assert batch.shape == (1, 3, 800, 1088)
    assert batch[0, :, 0, 0].tolist() == [2, 0, 0]
    assert (batch[0, :, :, 1067:] == 0).all()
    assert factors == (1067 / 640, 800 / 480)


def test_unknown_format_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported model description"):
        _model(tmp_path, format=2)


def test_float_image_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="8-bit BGR"):
        _model(tmp_path).preprocess(np.zeros((4, 4, 3), np.float32))
