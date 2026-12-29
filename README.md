# cy-mmdet

MMDetection box detectors for [CY](https://github.com/sv-vibe/clearml-yolo) datasets. Training uses current PyTorch. Inference runs on hosts whose NVIDIA driver supports only CUDA 11.

**Unofficial packages, not affiliated with OpenMMLab, OneDL or NVIDIA.** Report problems here, not to those projects.

| Package | Purpose | Stack |
| --- | --- | --- |
| [`cy-mmdet`](training/README.md) | Train, predict, export to ONNX | torch 2.13 or later, installs beside `cy-training-pipelines` |
| [`cy-mmdet-trt`](inference/README.md) | Build and run TensorRT engines | torch 2.7.1 and TensorRT 10.13.0 for CUDA 11.8, driver 450 or later |
| `cy-mmcv` | MMCV without compiled operators | any torch from 2.13 |
| `cy-mmdeploy` | MMDeploy with fixes for TensorRT 10 and current torch | any torch from 2.13 |

The training host writes an export directory. Copy it to the inference host and build the engine there:

```bash
# Training host
cy-mmdet train rtmdet/rtmdet_s_8xb32-300e_coco.py --ground-truth ground_truth.csv --work-dir runs/rtmdet
cy-mmdet export runs/rtmdet/best.pth --deploy-config detection_tensorrt_static-640x640.py --image sample.jpg --output export

# Inference host
cy-mmdet-trt build export --output engine --fp16
cy-mmdet-trt predict engine --ground-truth ground_truth.csv --output predict.csv
```

`cy-metrics` reads `predict.csv` with `model_label=NAME`. Compare the scores of the checkpoint and the engine before you use the engine.

`packaging/` builds `cy-mmcv` and `cy-mmdeploy` from the `onedl-*` forks, which use the Apache 2.0 license. It removes the MMCV operators under NVIDIA licenses and adds a notice to each changed file.
