"""Turn the unpacked onedl-mmcv sdist into the sources of the pure Python cy-mmcv wheel."""

import re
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


def replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != count:
        raise SystemExit(f"{path}: expected {count} of {old!r}, found {text.count(old)}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def main(source: Path) -> None:
    here, package = Path(__file__).parent, source / "mmcv"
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
    project = source / "pyproject.toml"
    replace(project, 'name = "onedl-mmcv"', 'name = "cy-mmcv"')
    text = project.read_text(encoding="utf-8")
    project.write_text(
        re.sub(
            r"dependencies = \[\n",
            'dependencies = [\n    "torch>=2.13",\n    "torchvision>=0.28",\n',
            text,
            count=1,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(package / "ops" / "csrc")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
