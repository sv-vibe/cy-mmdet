"""Differentiable MMCV operators built from torch and torchvision."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.modules.utils import _pair
from torchvision import ops


class Portable:
    """Call a port directly, but trace the original autograd class during an ONNX export.

    Exporters attach their symbolic functions to that class, which they find as ``__self__``.
    """

    def __init__(self, function: type[torch.autograd.Function], port: Callable[..., Tensor]) -> None:
        function.forward = staticmethod(lambda _ctx, *args, **kwargs: port(*args, **kwargs))
        self.__self__ = function
        self.port = port

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        if torch.onnx.is_in_onnx_export():
            return self.__self__.apply(*args, **kwargs)
        return self.port(*args, **kwargs)


def roi_align(
    input: Tensor,
    rois: Tensor,
    output_size: Any,
    spatial_scale: float = 1.0,
    sampling_ratio: int = 0,
    pool_mode: str = "avg",
    aligned: bool = True,
) -> Tensor:
    if pool_mode != "avg":
        raise NotImplementedError("cy-mmcv supports RoIAlign with average pooling only")
    rois = rois.to(input.dtype)
    return ops.roi_align(input, rois, _pair(output_size), spatial_scale, sampling_ratio or -1, aligned)


def deform_conv2d(
    input: Tensor,
    offset: Tensor,
    weight: Tensor,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
    deform_groups: int = 1,
    bias: bool = False,
    im2col_step: int = 32,
) -> Tensor:
    """Take the group counts from the tensor shapes, as torchvision does."""
    if bias:
        raise ValueError("DeformConv2d does not support bias")
    return ops.deform_conv2d(input, offset, weight, None, _pair(stride), _pair(padding), _pair(dilation))


def modulated_deform_conv2d(
    input: Tensor,
    offset: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: Any = 1,
    padding: Any = 0,
    dilation: Any = 1,
    groups: int = 1,
    deform_groups: int = 1,
) -> Tensor:
    if bias is not None and not bias.numel():
        bias = None
    sizes = (_pair(stride), _pair(padding), _pair(dilation))
    return ops.deform_conv2d(input, offset, weight, bias, *sizes, mask)


def multi_scale_deformable_attn(
    value: Tensor,
    spatial_shapes: Tensor,
    level_start_index: Tensor,
    sampling_locations: Tensor,
    attention_weights: Tensor,
    im2col_step: int,
) -> Tensor:
    from .multi_scale_deform_attn import multi_scale_deformable_attn_pytorch

    return multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)


def sigmoid_focal_loss(
    input: Tensor,
    target: Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
    weight: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Treat the class index equal to the number of classes as background."""
    classes = input.size(1)
    labels = F.one_hot(target, classes + 1)[:, :classes].to(input.dtype)
    loss = ops.sigmoid_focal_loss(input, labels, alpha, gamma)
    if weight is not None and weight.numel():
        loss = loss * F.pad(weight, (0, 1), value=1.0)[target][:, None]
    if reduction == "mean":
        return loss.sum() / input.size(0)
    return loss.sum() if reduction == "sum" else loss


def masked_conv2d(
    features: Tensor, mask: Tensor, weight: Tensor, bias: Tensor | None, padding: Any, stride: Any = 1
) -> Tensor:
    return F.conv2d(features, weight, bias, _pair(stride), _pair(padding)) * (mask > 0)[:, None]


def carafe(features: Tensor, masks: Tensor, kernel_size: int, group_size: int, scale_factor: int) -> Tensor:
    batch, channels, height, width = features.shape
    patches = F.unfold(features, kernel_size, padding=kernel_size // 2)
    patches = patches.reshape(batch, channels * kernel_size**2, height, width)
    patches = F.interpolate(patches, scale_factor=scale_factor, mode="nearest")
    size = patches.shape[-2:]
    patches = patches.reshape(batch, group_size, -1, kernel_size**2, *size)
    weights = masks.reshape(batch, group_size, 1, kernel_size**2, *size)
    return (patches * weights).sum(3).reshape(batch, channels, *size)
