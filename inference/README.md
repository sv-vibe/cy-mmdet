# cy-mmdet-trt

Build and run TensorRT engines from `cy-mmdet` exports. The package does not need MMDetection, MMCV or MMDeploy.

**Unofficial package, not affiliated with OpenMMLab, OneDL or NVIDIA.**

- Linux x86-64 with Python 3.12.
- An NVIDIA driver from version 450. The stack uses CUDA 11.8, torch 2.7.1 and TensorRT 10.13.0.
- A GPU from the GTX 10 to the RTX 40 series.

**This CUDA 11.8 build has not been tested on a GPU.** The same sources, built for CUDA 12.8 with the same torch and TensorRT versions, are tested on an RTX 5090.

```bash
uv venv --python 3.12 trt-env
VIRTUAL_ENV=trt-env uv pip install --torch-backend cu118 dist/cy_mmdet_trt-*.whl
```

The wheel comes from the Docker build in the [repository README](https://github.com/sv-vibe/cy-mmdet#install). `--torch-backend cu118` is required. PyPI serves torch 2.7.1 for CUDA 12, which needs a newer driver. TensorRT downloads about 2 GB from `pypi.nvidia.com`.

## Use

```bash
cy-mmdet-trt build export --output engine --fp16
cy-mmdet-trt predict engine --ground-truth ground_truth.csv --output predict.csv
```

```python
import cv2
from cy_mmdet_trt import Detector

detector = Detector("engine")
labels, scores, boxes = detector(cv2.imread("image.jpg"))
```

An engine runs only on the GPU model and TensorRT version that built it. Build it on the inference host. A detector processes one image at a time and is not safe to share between threads.

## Verification

Four models were trained on synthetic images, exported from torch 2.16 and compared on an RTX 5090 with the CUDA 12.8 build. A detection matches with the same class, a score within 0.02 and an IoU above 0.95.

| Model | FP32 | FP16 |
| --- | --- | --- |
| RetinaNet R50 | 8 of 8 | 7 of 8 |
| Faster R-CNN R50 | 8 of 8 | 8 of 8 |
| DINO R50 | 8 of 8 | 8 of 8 |
| RTMDet tiny | 29 of 32 | 29 of 32 |

The `cu118` extra of `cy-mmdet` was tested in the same way with a CUDA 12.8 build of torch 2.7.1. Prediction, export and engines ran in one environment. The counts include detections with a confidence of 0.3 or higher:

| Model | FP32 | FP16 |
| --- | --- | --- |
| RetinaNet R50 | 8 of 8 | 8 of 8 |
| Faster R-CNN R50 | 8 of 8 | 7 of 8 |
| DINO R50 | 8 of 8 | 8 of 8 |
| RTMDet tiny | 11 of 11 | 11 of 11 |

RTMDet engines remove overlapping boxes before clipping them to the image, so detections at the image border can differ from the checkpoint.

The package contains the TensorRT plugin of MMDeploy, which uses the Apache 2.0 license, with changes from [`packaging/patches`](https://github.com/sv-vibe/cy-mmdet/tree/main/packaging/patches). `LICENSE-THIRD-PARTY` lists the other projects it contains.
