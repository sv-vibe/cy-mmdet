# cy-mmdet

Train MMDetection box detectors, write predictions for [CY](https://github.com/sv-vibe/clearml-yolo) and build TensorRT engines on hosts whose NVIDIA driver supports only CUDA 11.

The package has an environment of its own. It shares no dependencies with `cy-training-pipelines`. The two tools exchange CSV files.

## Requirements

- Linux x86-64 with Python 3.12.
- An NVIDIA driver from version 450. The stack uses CUDA 11.8 with torch 2.7.1 and TensorRT 10.13.0.
- A GPU from the GTX 10 to the RTX 40 series. CUDA 11.8 does not support the RTX 50 series.

**CUDA 11 execution, including the RTX 2080 Ti, has not been tested.** Training and prediction are tested on the CPU.

## Install

```bash
uv venv --python 3.12 mmdet-env
VIRTUAL_ENV=mmdet-env uv pip install --torch-backend cu118 'cy-mmdet[deploy]'
```

`--torch-backend cu118` is required. PyPI serves torch 2.7.1 for CUDA 12, which needs a newer driver. The `deploy` extra downloads about 2 GB from `pypi.nvidia.com`. Leave it out if you do not need TensorRT.

## Use

The input is the CY [ground truth CSV](https://github.com/sv-vibe/clearml-yolo/blob/master/docs/formats/ground-truth.md). Training uses its `train` and `val` splits.

```bash
cy-mmdet train rtmdet/rtmdet_s_8xb32-300e_coco.py --ground-truth ground_truth.csv --work-dir runs/rtmdet \
  --cfg-options train_dataloader.batch_size=8
cy-mmdet predict runs/rtmdet/best_coco_bbox_mAP_epoch_280.pth --ground-truth ground_truth.csv --output predict.csv
```

Score the predictions in the CY environment:

```bash
cy-metrics predictions=predict.csv ground_truth=ground_truth.csv model_label=rtmdet-s 'splits=[val,test]' \
  clearml.project_name=my-project clearml.task_name=rtmdet-s
```

Build a TensorRT engine and predict with it:

```bash
cy-mmdet export best.pth --deploy-config detection_tensorrt-fp16_static-640x640.py --image sample.jpg --output engine
cy-mmdet predict best.pth --engine engine/end2end.engine --ground-truth ground_truth.csv --output predict_trt.csv
```

An engine runs only on the GPU model and TensorRT version that built it. Compare the `cy-metrics` results of both CSV files before you use an engine.

## Limits

- Only box detectors on `CocoDataset` configs. Configs that predict masks are rejected.
- The learning rates in MMDetection configs assume the batch size in the config name. Adjust `optim_wrapper.optimizer.lr` when you change it.
- Images with an EXIF rotation are rejected, because MMDetection rotates them and the boxes would no longer match.
- Checkpoints are Python pickles. Load only checkpoints you trust.

## Wheels

`wheels/` builds two packages for Python 3.12, CUDA 11.8 and torch 2.7.1. Both install under their usual module names.

| Package | Source |
| --- | --- |
| `cy-mmcv-cu118` | MMCV 2.2.0 from PyPI, with a new package name and the `onedl-mmengine` dependency |
| `cy-mmdeploy-cu118` | `onedl-mmdeploy` 1.5.1 with its TensorRT plugin and detection configs |

Both projects use the Apache 2.0 license.
