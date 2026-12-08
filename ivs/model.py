import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from .common import MODELS, config, sha256, write_json

# Keep Windows DLL search handles open for the life of the process.
_dll_handles = []
library_dir = Path(sys.prefix) / "Lib" / "site-packages" / "tensorrt_libs"
if (library_dir / "nvinfer_10.dll").is_file():
    _dll_handles.append(os.add_dll_directory(str(library_dir)))
import tensorrt_bindings as trt


DETECT = MODELS / "yolo26n.engine"
SEG = MODELS / "yolo26n-seg.engine"
LOGGER = trt.Logger(trt.Logger.WARNING)
DTYPES = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}


def build():
    os.environ["YOLO_CONFIG_DIR"] = str(MODELS.parent.parent / ".runtime" / "ultralytics")
    from ultralytics import YOLO

    settings = config()
    size = settings["input_size"]
    tensor = torch.arange(4096, device="cuda", dtype=torch.float32).reshape(64, 64)
    product = (tensor @ tensor.T)[0, 0].item()
    if product != 85344:
        raise RuntimeError(f"CUDA matmul unexpected result: {product}")
    print(f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name()}, SM {torch.cuda.get_device_capability()}, matmul {product}")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    metadata = {"torch": torch.__version__, "cuda": torch.version.cuda, "tensorrt": trt.__version__,
                "device": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
                "cuda_matmul": product, "engines": {}}
    for engine_path, max_batch in ((DETECT, 4), (SEG, 1)):
        checkpoint = engine_path.with_suffix(".pt")
        onnx = engine_path.with_suffix(".onnx")
        if not engine_path.exists():
            YOLO(str(checkpoint)).export(
                format="onnx", imgsz=size, batch=max_batch, dynamic=max_batch > 1,
                simplify=False, opset=17, device="cpu", nms=False, max_det=settings["max_det"],
            )
            builder = trt.Builder(LOGGER)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, LOGGER)
            if not parser.parse(onnx.read_bytes()):
                raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            options = builder.create_builder_config()
            options.set_flag(trt.BuilderFlag.FP16)
            options.clear_flag(trt.BuilderFlag.TF32)
            options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            if max_batch > 1:
                profile = builder.create_optimization_profile()
                name = network.get_input(0).name
                profile.set_shape(name, (1, 3, size, size), (2, 3, size, size), (max_batch, 3, size, size))
                options.add_optimization_profile(profile)
            blob = builder.build_serialized_network(network, options)
            if blob is None:
                raise RuntimeError(f"FP16 build failed for {engine_path.name}")
            engine_path.write_bytes(bytes(blob))
        runner = Engine(engine_path, max_batch)
        image = np.zeros((size, size, 3), np.uint8)
        shapes = {}
        for batch in range(1, max_batch + 1):
            outputs = runner.forward([image] * batch)
            shapes[batch] = {name: list(value.shape) for name, value in outputs.items()}
            if any(value.shape[0] != batch for value in outputs.values()):
                raise RuntimeError(f"Unexpected output shape at batch {batch}: {shapes}")
        inspector = runner.engine.create_engine_inspector()
        inspector.execution_context = runner.context
        layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        engine_path.with_suffix(".layers.json").write_text(layers, encoding="utf-8")
        metadata["engines"][engine_path.name] = {
            "checkpoint_sha256": sha256(checkpoint), "engine_sha256": sha256(engine_path),
            "precision": "FP16 builder flag; FP32 I/O with per-layer formats in inspector",
            "output_shapes_by_batch": shapes,
        }
        print(f"{engine_path.name}: {shapes}", flush=True)
        del inspector, runner
    write_json(MODELS / "verification.json", metadata)


def letterbox(image, size):
    height, width = image.shape[:2]
    if (height, width) == (size, size):
        return image
    ratio = min(size / width, size / height)
    new_w, new_h = round(width * ratio), round(height * ratio)
    if (new_h, new_w) != (height, width):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    return cv2.copyMakeBorder(image, top, size-new_h-top, left, size-new_w-left, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def prepare_frame(frame, size):
    # Scale and convert YUV -> BGR once in libswscale, then add model padding.
    ratio = min(size / frame.width, size / frame.height)
    image = frame.to_ndarray(
        width=round(frame.width * ratio), height=round(frame.height * ratio),
        format="bgr24", interpolation="BILINEAR",
    )
    return letterbox(image, size)


class Engine:
    def __init__(self, path, max_batch):
        self.size = config()["input_size"]
        self.conf = config()["confidence"]
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Engine deserialization failed: {path}")
        self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        if self.context is None:
            raise RuntimeError(f"Execution context creation failed: {path}")
        self.stream = torch.cuda.Stream()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        (self.input_name,) = [name for name in names
                              if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
        self.output_names = [name for name in names if name != self.input_name]
        shape = (max_batch, 3, self.size, self.size)
        with torch.cuda.stream(self.stream):
            self.host = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
            self.raw = torch.empty(shape, dtype=torch.uint8, device="cuda")
            self.input = torch.empty(shape, dtype=self.dtype(self.input_name), device="cuda")
            needs = []
            for batch in range(1, max_batch + 1):
                self.set_shape(batch)
                needs.append(self.context.update_device_memory_size_for_shapes())
            self.activation_bytes = max(needs)
            self.activations = torch.empty(self.activation_bytes, dtype=torch.uint8, device="cuda")
            self.context.device_memory = self.activations.data_ptr()
            self.set_shape(max_batch)
            self.outputs = {}
            self.host_outputs = {}
            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                self.outputs[name] = torch.empty(shape, dtype=self.dtype(name), device="cuda")
                self.host_outputs[name] = torch.empty(shape, dtype=self.dtype(name), pin_memory=True)
                self.context.set_tensor_address(name, self.outputs[name].data_ptr())
            self.context.set_tensor_address(self.input_name, self.input.data_ptr())

    def dtype(self, name):
        return DTYPES[self.engine.get_tensor_dtype(name)]

    def set_shape(self, batch):
        if not self.context.set_input_shape(self.input_name, (batch, 3, self.size, self.size)):
            raise RuntimeError(f"TensorRT rejected batch {batch}")

    def forward(self, images):
        batch = len(images)
        host = self.host.numpy()
        for i, image in enumerate(images):
            host[i] = image[:, :, ::-1].transpose(2, 0, 1)
        self.set_shape(batch)
        if self.context.infer_shapes():
            raise RuntimeError("TensorRT shape inference found unspecified tensors")
        with torch.cuda.stream(self.stream):
            self.raw[:batch].copy_(self.host[:batch], non_blocking=True)
            self.input[:batch].copy_(self.raw[:batch], non_blocking=True).div_(255)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT enqueue failed")
            for name in self.output_names:
                self.host_outputs[name][:batch].copy_(self.outputs[name][:batch], non_blocking=True)
        self.stream.synchronize()
        return {name: self.host_outputs[name][:batch].numpy() for name in self.output_names}

    def detect(self, images):
        (output,) = self.forward(images).values()
        return [filter_boxes(item, self.conf) for item in output]

    def segment(self, image):
        outputs = self.forward([image])
        (pred,) = [value[0] for value in outputs.values() if value.ndim == 3]
        (proto,) = [value[0] for value in outputs.values() if value.ndim == 4]
        boxes = filter_boxes(pred, self.conf)
        if not len(boxes):
            return boxes, np.empty((0, self.size, self.size), dtype=bool)
        with torch.cuda.stream(self.stream):
            coefficients = torch.from_numpy(boxes[:, 6:].copy()).to(device="cuda", dtype=torch.float32)
            prototypes = torch.from_numpy(proto.copy()).to(device="cuda", dtype=torch.float32)
            _, height, width = prototypes.shape
            masks = (coefficients @ prototypes.flatten(1)).reshape(-1, height, width)
            limits = torch.from_numpy(boxes[:, :4].copy()).to("cuda")
            x1, y1, x2, y2 = (limits * limits.new_tensor(
                (width/self.size, height/self.size, width/self.size, height/self.size)
            )).unbind(1)
            x = torch.arange(width, device="cuda")[None, None, :]
            y = torch.arange(height, device="cuda")[None, :, None]
            masks *= ((x >= x1[:, None, None]) & (x < x2[:, None, None])
                      & (y >= y1[:, None, None]) & (y < y2[:, None, None]))
            masks = functional.interpolate(
                masks[:, None], (self.size, self.size), mode="bilinear", align_corners=False
            )[:, 0].gt_(0).bool()
            masks = masks.cpu().numpy()
        return boxes[:, :6], masks


def filter_boxes(predictions, confidence):
    boxes = predictions[predictions[:, 4] > confidence].astype(np.float32, copy=True)
    if boxes.shape[1] < 6 or not np.all(np.isfinite(boxes)):
        raise ValueError("Invalid YOLO26 end-to-end output")
    return boxes
