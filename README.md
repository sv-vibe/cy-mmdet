# cy-mmdet

MMDetection box detectors for [CY](https://github.com/sv-vibe/clearml-yolo) datasets. Training uses current PyTorch. Inference runs on hosts whose NVIDIA driver supports only CUDA 11.

**Unofficial packages, not affiliated with OpenMMLab, OneDL or NVIDIA.** Report problems here, not to those projects.

| Package | Purpose | Stack |
| --- | --- | --- |
| [`cy-mmdet`](training/README.md) | Train, predict, export to ONNX | torch 2.13 or later, installs beside `cy-training-pipelines`; torch 2.7.1 with the `cu118` extra |
| [`cy-mmdet-trt`](inference/README.md) | Build and run TensorRT engines | torch 2.7.1 and TensorRT 10.13.0 for CUDA 11.8, driver 450 or later |
| `cy-mmcv` | MMCV without compiled operators | any torch from 2.7 |
| `cy-mmdeploy` | MMDeploy with fixes for TensorRT 10 and current torch | any torch from 2.7 |

## Install

The packages are not on PyPI. Install them from a checkout with uv. This also needs Git and curl. `packaging/build.sh` first downloads and prepares `cy-mmcv` and `cy-mmdeploy`.

`cy-mmdet` has two extras that need different torch builds, so one environment can hold only one of them:

| Extra | Stack | Use |
| --- | --- | --- |
| `latest` | torch 2.13 or later, 2.16.0 in the lock | Training |
| `cu118` | torch 2.7.1, CUDA 11.8 and TensorRT 10.13.0, Python 3.12 | Conversion and tests of converted models on drivers from 450, such as 515.34 |

CUDA 11.8 is the last CUDA 11 release. torch 2.7.1 and TensorRT 10.13.0 are the last releases with builds for it. **The CUDA 11.8 build has not been tested on a GPU yet**, see [Verification](inference/README.md#verification).

```bash
./packaging/build.sh
export UV_PROJECT_ENVIRONMENT=.venv-cu118   # a separate environment for each extra
uv sync --project training --python 3.12 --locked --extra cu118
```

To train from CY, install the package into the CY environment instead: `uv pip install "./training[latest]"`.

The `cu118` extra also needs the TensorRT operators of MMDeploy. Build them once with Docker:

```bash
mkdir -p dist
docker run --rm -v "$PWD:/repository:ro" -v "$PWD/dist:/out" pytorch/manylinux2_28-builder:cuda11.8 \
  bash /repository/inference/build-wheel.sh
unzip -jo dist/cy_mmdet_trt-*.whl '*.so' -d inference/src/cy_mmdet_trt
```

## Use

Train with the `latest` extra. Copy the checkpoint to the host with the old driver, then convert and test it there with the `cu118` extra:

```bash
# latest
cy-mmdet train rtmdet/rtmdet_s_8xb32-300e_coco.py --ground-truth ground_truth.csv --work-dir runs/rtmdet

# cu118
cy-mmdet predict runs/rtmdet/best.pth --ground-truth ground_truth.csv --output checkpoint.csv
cy-mmdet export runs/rtmdet/best.pth --deploy-config detection_tensorrt_static-640x640.py --image sample.jpg --output export
cy-mmdet-trt build export --output engine --fp16
cy-mmdet-trt predict engine --ground-truth ground_truth.csv --output engine.csv
```

`cy-metrics` reads both CSV files with `model_label=NAME`. Compare the scores of the checkpoint and the engine before you use the engine.

Export also works with the `latest` extra. A host that only runs engines needs just the `cy-mmdet-trt` wheel from `dist/`.

`packaging/` builds `cy-mmcv` and `cy-mmdeploy` from the `onedl-*` forks, which use the Apache 2.0 license. It removes the MMCV operators under NVIDIA licenses and adds a notice to each changed file.
