"""Replace the compiled MMCV extension, so one wheel works with every torch release.

Differentiable operators are in ``mmcv.ops.portable``. An operator without a port fails when it is
called, not when ``mmcv.ops`` is imported.
"""

from collections.abc import Callable
from typing import Any, NoReturn

import torch
from torch import Tensor
from torchvision.ops import box_iou
from torchvision.ops import nms as torchvision_nms


def _extended(boxes: Tensor, offset: int) -> Tensor:
    """Count the last pixel of a box, as the legacy offset of 1 does."""
    return boxes if offset == 0 else boxes + boxes.new_tensor([0, 0, offset, offset])


def nms(boxes: Tensor, scores: Tensor, iou_threshold: float, offset: int) -> Tensor:
    return torchvision_nms(_extended(boxes, offset), scores.to(boxes.dtype), iou_threshold)


def softnms(
    boxes: Tensor,
    scores: Tensor,
    dets: Tensor,
    iou_threshold: float,
    sigma: float,
    min_score: float,
    method: int,
    offset: int,
) -> Tensor:
    """Fill ``dets`` in place and return the kept indices. Methods: 0 naive, 1 linear, 2 gaussian."""
    areas, scores = _extended(boxes, offset), scores.clone()
    remaining = torch.arange(len(boxes))
    kept: list[int] = []
    while len(remaining):
        best = int(scores[remaining].argmax())
        index = int(remaining[best])
        dets[len(kept), :4], dets[len(kept), 4] = boxes[index], scores[index]
        kept.append(index)
        remaining = torch.cat([remaining[:best], remaining[best + 1 :]])
        overlap = box_iou(areas[index : index + 1], areas[remaining])[0]
        if method == 2:
            decay = torch.exp(-(overlap**2) / sigma)
        else:
            reduced = 1 - overlap if method == 1 else torch.zeros_like(overlap)
            decay = torch.where(overlap >= iou_threshold, reduced, torch.ones_like(overlap))
        scores[remaining] *= decay
        remaining = remaining[scores[remaining] >= min_score]
    return torch.tensor(kept, dtype=torch.long)


def nms_match(dets: Tensor, iou_threshold: float) -> list[list[int]]:
    """Group each kept box with the boxes that it suppresses."""
    order = dets[:, 4].argsort(descending=True)
    overlaps = box_iou(dets[:, :4], dets[:, :4])
    groups = []
    while len(order):
        head, rest = order[0], order[1:]
        matched = overlaps[head, rest] >= iou_threshold
        groups.append([int(head), *rest[matched].tolist()])
        order = rest[~matched]
    return groups


def __getattr__(name: str) -> Callable[..., NoReturn]:
    if name.startswith("__"):
        raise AttributeError(name)

    def unsupported(*_args: Any, **_kwargs: Any) -> NoReturn:
        raise NotImplementedError(f"cy-mmcv has no port of the compiled MMCV operator {name!r}")

    return unsupported
