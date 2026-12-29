# cy-mmdet

Train MMDetection box detectors on [CY](https://github.com/sv-vibe/clearml-yolo) datasets with current PyTorch. The package installs into the environment of `cy-training-pipelines` without changing its versions.

**Unofficial package, not affiliated with OpenMMLab, OneDL or NVIDIA.**

```bash
uv pip install cy-mmdet
```

## Use

The input is the CY [ground truth CSV](https://github.com/sv-vibe/clearml-yolo/blob/master/docs/formats/ground-truth.md). Training uses its `train` and `val` splits.

```bash
cy-mmdet train rtmdet/rtmdet_s_8xb32-300e_coco.py --ground-truth ground_truth.csv --work-dir runs/rtmdet \
  --cfg-options train_dataloader.batch_size=8
cy-mmdet predict runs/rtmdet/best.pth --ground-truth ground_truth.csv --output predict.csv
cy-mmdet export runs/rtmdet/best.pth --deploy-config detection_tensorrt_static-640x640.py --image sample.jpg --output export
```

Add `--amp` for mixed precision and `--resume` to continue an interrupted run. Avoid `--amp` with two-stage models such as Faster R-CNN and Cascade R-CNN: MMDetection computes box areas in FP16, which overflows for boxes larger than about 256×256 pixels, so those boxes train on the wrong feature level. Start `cy-mmdet` with `torchrun` for several GPUs:

```bash
torchrun --nproc-per-node 2 -m cy_mmdet train rtmdet/rtmdet_s_8xb32-300e_coco.py --ground-truth ground_truth.csv --work-dir runs/rtmdet
```

`export` needs a CUDA GPU. It writes the input of `cy-mmdet-trt`.

## Limits

- Only box detectors on `CocoDataset` configs. Configs that predict masks are rejected.
- `cy-mmcv` replaces the compiled MMCV operators with torchvision. Operators that box detectors rarely use raise `NotImplementedError`, for example RoIPool and rotated NMS. The StyleGAN operators under NVIDIA licenses, such as `upfirdn2d`, are removed.
- The learning rates in MMDetection configs assume the batch size in the config name. Adjust `optim_wrapper.optimizer.lr` when you change it.
- Export supports test pipelines with one ratio-preserving resize and optional padding. A fixed input size needs a model that pads to that size, such as RTMDet.
- Images with an EXIF rotation are rejected, because the boxes would no longer match.
- Checkpoints are Python pickles. Load only checkpoints you trust.
