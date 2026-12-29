# cy-mmdeploy

MMDeploy 1.5.1 with fixes for TensorRT 10 and current torch. It is a dependency of [`cy-mmdet`](https://github.com/sv-vibe/cy-mmdet), which uses it to export ONNX models.

**Unofficial build. Not affiliated with OpenMMLab, OneDL or NVIDIA.** Report problems to [cy-mmdet](https://github.com/sv-vibe/cy-mmdet/issues), not to those projects.

The sources come from commit `02fe698` of [`onedl-mmdeploy`](https://github.com/VBTI-development/onedl-mmdeploy), a fork of [OpenMMLab MMDeploy](https://github.com/open-mmlab/mmdeploy). The import package is still `mmdeploy`, so do not install `mmdeploy` or `onedl-mmdeploy` beside it.

## Changes

- Normalization and attention export as standard ONNX operators, which TensorRT 10 supports itself.
- Boolean attention masks export correctly.
- MMDeploy removes its rewrites after an export with PyTorch 2.7 or later.
- The wheel contains the MMDetection deploy configs in `mmdeploy/configs`.
- Every changed file has a notice at the top.

The license is Apache 2.0. Three files derive from PyTorch, whose license is in `LICENSE-THIRD-PARTY`.
