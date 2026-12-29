"""Compare single layers in TensorRT with torch; a wrong plugin gives no error, only wrong values."""

from pathlib import Path

import pytest

pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")
functional = torch.nn.functional
if (
    not torch.cuda.is_available()
    or "sm_{}{}".format(*torch.cuda.get_device_capability()) not in torch.cuda.get_arch_list()
):
    pytest.skip("this torch build does not support the installed GPU", allow_module_level=True)

SHAPE = [1, 64, 40, 52]


class GroupNorm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.GroupNorm(32, 64)
        torch.nn.init.normal_(self.norm.weight, 1, 0.3)

    def forward(self, x):
        return self.norm(x)


class GridSample(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("grid", torch.rand(1, 20, 30, 2) * 2.2 - 1.1)

    def forward(self, x):
        return functional.grid_sample(x, self.grid, align_corners=False)


class Attention(torch.nn.Module):
    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)[:, :300].reshape(1, 300, 4, 16).transpose(1, 2)
        mask = torch.ones(300, 300, device=x.device).tril() > 0
        return functional.scaled_dot_product_attention(tokens, tokens * 0.5, tokens, attn_mask=mask)


@pytest.mark.parametrize("layer", [GroupNorm, GridSample, Attention])
def test_layer_matches_torch(layer: type, tmp_path: Path) -> None:
    import mmdeploy.pytorch  # noqa: F401
    from mmdeploy.backend.tensorrt import TRTWrapper, from_onnx
    from mmdeploy.core import RewriterContext
    from mmengine.config import Config

    torch.manual_seed(0)
    model, x = layer().cuda().eval(), torch.randn(SHAPE).cuda()
    onnx_path = str(tmp_path / "layer.onnx")
    config = Config(
        {"backend_config": {"type": "tensorrt"}, "onnx_config": {"type": "onnx", "opset_version": 11}}
    )
    with RewriterContext(config, "tensorrt", opset=11), torch.no_grad():
        names = {"input_names": ["input"], "output_names": ["out"]}
        torch.onnx.export(model, x, onnx_path, opset_version=11, dynamo=False, **names)
    shapes = {"input": {"min_shape": SHAPE, "opt_shape": SHAPE, "max_shape": SHAPE}}
    from_onnx(onnx_path, str(tmp_path / "layer"), shapes, max_workspace_size=1 << 30)
    actual = TRTWrapper(str(tmp_path / "layer.engine"), ["out"])({"input": x})["out"]
    torch.testing.assert_close(actual, model(x), atol=2e-3, rtol=1e-3)
