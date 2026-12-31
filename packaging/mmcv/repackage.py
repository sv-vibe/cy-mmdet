"""Turn the unpacked onedl-mmcv sdist into the sources of the pure Python cy-mmcv wheel."""

import shutil
import sys
from pathlib import Path

PORTS = {
    "roi_align": ("roi_align", "RoIAlignFunction"),
    "deform_conv": ("deform_conv2d", "DeformConv2dFunction"),
    "modulated_deform_conv": ("modulated_deform_conv2d", "ModulatedDeformConv2dFunction"),
    "focal_loss": ("sigmoid_focal_loss", "SigmoidFocalLossFunction"),
    "masked_conv": ("masked_conv2d", "MaskedConv2dFunction"),
}
# StyleGAN operators whose NVIDIA licenses do not allow redistribution, with their import lines.
NVIDIA_LICENSED = {
    "bias_act": "from .bias_act import bias_act\n",
    "conv2d_gradfix": "from .conv2d_gradfix import conv2d, conv_transpose2d\n",
    "filtered_lrelu": "from .filtered_lrelu import filtered_lrelu\n",
    "fused_bias_leakyrelu": "from .fused_bias_leakyrelu import FusedBiasLeakyReLU, fused_bias_leakyrelu\n",
    "upfirdn2d": "from .upfirdn2d import filter2d, upfirdn2d, upsample2d\n",
}
NOTICE = "# Modified by cy-mmdet (https://github.com/sv-vibe/cy-mmdet) from onedl-mmcv 2.3.6.\n"


def replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != count:
        raise SystemExit(f"{path}: expected {count} of {old!r}, found {text.count(old)}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def remove_nvidia_licensed(operators: Path) -> None:
    exports = operators / "__init__.py"
    for module, line in NVIDIA_LICENSED.items():
        (operators / f"{module}.py").unlink()
        replace(exports, line, "")
        for name in line.strip().split(" import ")[1].split(", "):
            replace(exports, f"'{name}',", "")
    for path in operators.glob("*.py"):
        if "NVIDIA CORPORATION" in path.read_text(encoding="utf-8").upper():
            raise SystemExit(f"{path} has an NVIDIA license")


def main(source: Path) -> None:
    here, package = Path(__file__).parent, source / "mmcv"
    original = {path: path.read_text(encoding="utf-8") for path in package.rglob("*.py")}
    shutil.copy(here / "_ext.py", package / "_ext.py")
    shutil.copy(here / "portable.py", package / "ops" / "portable.py")
    for module, (name, function) in PORTS.items():
        path = package / "ops" / f"{module}.py"
        port = f"Portable({function}, portable.{name})"
        replace(path, f"\n{name} = {function}.apply\n", f"\n{name} = {port}\n")
        replace(
            path,
            "from ..utils import ext_loader\n",
            "from . import portable\nfrom .portable import Portable\nfrom ..utils import ext_loader\n",
        )
    carafe = package / "ops" / "carafe.py"
    replace(
        carafe, "\ncarafe = CARAFEFunction.apply\n", "\ncarafe = Portable(CARAFEFunction, portable.carafe)\n"
    )
    replace(
        carafe,
        "\ncarafe_naive = CARAFENaiveFunction.apply\n",
        "\ncarafe_naive = Portable(CARAFENaiveFunction, portable.carafe)\n",
    )
    replace(
        carafe,
        "from ..utils import ext_loader\n",
        "from . import portable\nfrom .portable import Portable\nfrom ..utils import ext_loader\n",
    )
    attention = package / "ops" / "multi_scale_deform_attn.py"
    replace(
        attention,
        "from ..utils import ext_loader\n",
        "from . import portable\nfrom .portable import Portable\nfrom ..utils import ext_loader\n",
    )
    replace(attention, "MultiScaleDeformableAttnFunction.apply(", "multi_scale_deformable_attn(")
    text = attention.read_text(encoding="utf-8")
    marker = "\ndef multi_scale_deformable_attn_pytorch("
    port = "Portable(\n    MultiScaleDeformableAttnFunction, portable.multi_scale_deformable_attn)\n\n"
    attention.write_text(
        text.replace(marker, f"\nmulti_scale_deformable_attn = {port}{marker}", 1), encoding="utf-8"
    )
    replace(package / "version.py", "version('onedl-mmcv')", "version('cy-mmcv')")
    remove_nvidia_licensed(package / "ops")
    for path, text in original.items():
        if path.exists() and path.read_text(encoding="utf-8") != text:
            path.write_text(NOTICE + path.read_text(encoding="utf-8"), encoding="utf-8")
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(here / name, source / name)
    (source / "LICENSES.md").unlink()  # Lists only the removed operators.
    # Metadata of the sdist, which names onedl-mmcv.
    (source / "PKG-INFO").unlink()
    shutil.rmtree(source / "onedl_mmcv.egg-info")
    shutil.rmtree(package / "ops" / "csrc")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
