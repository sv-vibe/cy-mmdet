# cy-mmdet-trt

Build and run TensorRT engines from `cy-mmdet` exports. The package does not need MMDetection, MMCV or MMDeploy.

- Linux x86-64 with Python 3.12.
- An NVIDIA driver from version 450. The stack uses CUDA 11.8, torch 2.7.1 and TensorRT 10.13.0.
- A GPU from the GTX 10 to the RTX 40 series.

**This CUDA 11.8 build has not been tested on a GPU.** The same sources, built for CUDA 12.8 with the same torch and TensorRT versions, are tested on an RTX 5090.

```bash
uv venv --python 3.12 trt-env
VIRTUAL_ENV=trt-env uv pip install --torch-backend cu118 cy-mmdet-trt
```

`--torch-backend cu118` is required. PyPI serves torch 2.7.1 for CUDA 12, which needs a newer driver. TensorRT downloads about 2 GB from `pypi.nvidia.com`.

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

The package contains the TensorRT plugin of MMDeploy, which uses the Apache 2.0 license.
