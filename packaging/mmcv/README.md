# cy-mmcv

MMCV 2.3.6 without compiled operators, so one wheel works with every torch release from 2.13. It is a dependency of [`cy-mmdet`](https://github.com/sv-vibe/cy-mmdet).

**Unofficial build. Not affiliated with OpenMMLab, OneDL or NVIDIA.** Report problems to [cy-mmdet](https://github.com/sv-vibe/cy-mmdet/issues), not to those projects.

The sources come from [`onedl-mmcv` 2.3.6](https://pypi.org/project/onedl-mmcv/2.3.6/), a fork of [OpenMMLab MMCV](https://github.com/open-mmlab/mmcv). The import package is still `mmcv`, so do not install `mmcv`, `mmcv-lite` or `onedl-mmcv` beside it.

## Changes

- torchvision and PyTorch code replaces the compiled operators that box detectors use. Other compiled operators raise `NotImplementedError` when called.
- The StyleGAN operators under NVIDIA licenses are removed: `bias_act`, `conv2d_gradfix` (`conv2d`, `conv_transpose2d`), `filtered_lrelu`, `fused_bias_leakyrelu` (`FusedBiasLeakyReLU`) and `upfirdn2d` (`filter2d`, `upsample2d`). Importing them from `mmcv.ops` fails.
- Every changed file has a notice at the top.

The license is Apache 2.0. `mmcv/ops/line_nms.py` uses the BSD 3-Clause license and `mmcv/cnn/utils/flops_counter.py` the MIT license. Both files contain their license text.
