"""Build TensorRT engines and run them on torch tensors."""

import ctypes
import json
import shutil
from functools import cache
from pathlib import Path
from typing import Any

from cy_mmdet_trt.model import DESCRIPTION_NAME, ENGINE_NAME, ONNX_NAME, Model, sha256


@cache
def runtime() -> Any:
    """Import TensorRT with the custom operators. Torch goes first: it loads the CUDA libraries."""
    import torch  # noqa: F401 - loads the shared CUDA libraries

    # isort: split
    import tensorrt

    ctypes.CDLL(str(Path(__file__).with_name("libmmdeploy_tensorrt_ops.so")))
    return tensorrt


def build(export: Path, output: Path, *, fp16: bool = False, workspace_gib: float = 2) -> Path:
    """Build an engine for the current GPU in a new directory."""
    trt, model = runtime(), Model.load(export)
    description = json.loads((export / DESCRIPTION_NAME).read_text(encoding="utf-8"))
    if sha256(export / ONNX_NAME) != description["onnx_sha256"]:
        raise ValueError("The ONNX file does not match its description")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse((export / ONNX_NAME).read_bytes()):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse the model:\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * (1 << 30)))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if model.shapes["min"] != model.shapes["max"]:
        profile = builder.create_optimization_profile()
        profile.set_shape("input", model.shapes["min"], model.shapes["opt"], model.shapes["max"])
        config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT could not build the engine; see the messages above")
    output.mkdir(parents=True, exist_ok=False)
    engine = output / ENGINE_NAME
    engine.write_bytes(bytes(serialized))
    shutil.copyfile(export / DESCRIPTION_NAME, output / DESCRIPTION_NAME)
    return engine


class Engine:
    """Run one engine on one GPU. An instance is not safe to share between threads."""

    def __init__(self, path: Path, device: int = 0) -> None:
        import torch

        trt = runtime()
        self.device = torch.device("cuda", device)
        torch.cuda.set_device(self.device)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError("TensorRT could not load the engine; build it again on this GPU")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(self.device)
        types = {trt.DataType.FLOAT: torch.float32, trt.DataType.INT32: torch.int32}
        types[trt.DataType.INT64] = torch.int64
        self.outputs = {
            name: types[self.engine.get_tensor_dtype(name)]
            for name in map(self.engine.get_tensor_name, range(self.engine.num_io_tensors))
            if name != "input"
        }

    def __call__(self, batch: Any) -> dict[str, Any]:
        import torch

        if not self.context.set_input_shape("input", tuple(batch.shape)):
            raise ValueError(f"The engine does not accept an input of shape {tuple(batch.shape)}")
        with torch.cuda.stream(self.stream):
            source = torch.from_numpy(batch).to(self.device).contiguous()
            self.context.set_tensor_address("input", source.data_ptr())
            results = {}
            for name, dtype in self.outputs.items():
                shape = tuple(self.context.get_tensor_shape(name))
                results[name] = torch.empty(shape, dtype=dtype, device=self.device)
                self.context.set_tensor_address(name, results[name].data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed")
            self.stream.synchronize()
            return {name: value.cpu().numpy() for name, value in results.items()}
