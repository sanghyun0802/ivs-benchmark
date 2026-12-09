import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from .common import MODELS, ROOT, RUNTIME, config, local_tool, sha256, write_json
from .model import Engine, build_engine, trt
from .video import letterbox, probe


CALIBRATION_VIDEOS = ("people-detection.mp4", "one-by-one-person-detection.mp4")
CALIBRATION_PACKAGES = ("onnxruntime==1.32.0", "flatbuffers==25.9.23")


def calibration_images(paths, size):
    for path in paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            count = stream.frames or int(probe(path, count=True)["streams"][0]["nb_read_frames"])
            selected = set(np.linspace(0, count - 1, min(count, 96), dtype=int))
            for index, frame in enumerate(container.decode(stream)):
                if index not in selected:
                    continue
                # Match the black 4:3 canvas used by the evaluation input.
                height = size * 3 // 4
                scale = min(size / frame.width, height / frame.height)
                width, content_height = round(frame.width * scale), round(frame.height * scale)
                bgr = frame.to_ndarray(width=width, height=content_height,
                                       format="bgr24", interpolation="BILINEAR")
                left, top = (size-width)//2, (height-content_height)//2
                padded = cv2.copyMakeBorder(bgr, top, height-content_height-top,
                                           left, size-width-left, cv2.BORDER_CONSTANT)
                image = letterbox(padded, size)
                rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
                yield path.name, index, rgb[None]


def quantize_for_tensorrt(source, destination, videos, size):
    dependency_path = RUNTIME / "quantization-ort-1.32.0"
    if not all((dependency_path / f"{name}.dist-info").exists() for name in
               ("onnxruntime-1.32.0", "flatbuffers-25.9.23")):
        subprocess.run([local_tool("uv"), "pip", "install", "--python", sys.executable, "--target",
                        str(dependency_path), "--no-deps", *CALIBRATION_PACKAGES], check=True)
    sys.path.insert(0, str(dependency_path))
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    base_model = onnx.load_model(source)
    (input_tensor,) = base_model.graph.input
    consumed = []
    frames = calibration_images(videos, size)

    class Reader(CalibrationDataReader):
        def get_next(self):
            batch = next(frames, None)
            if batch is None:
                return None
            name, index, tensor = batch
            consumed.append({"path": name, "source_frame": index})
            return {input_tensor.name: tensor}

    # Use an ASCII temporary directory for ONNX's native shape-inference I/O.
    with tempfile.TemporaryDirectory(prefix="ivs-int8-") as temporary:
        input_path = Path(temporary) / "input.onnx"
        output_path = Path(temporary) / "qdq.onnx"
        shutil.copyfile(source, input_path)
        quantize_static(
            str(input_path), str(output_path), Reader(), quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
            op_types_to_quantize=["Conv"], calibrate_method=CalibrationMethod.MinMax,
            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                           "CalibTensorRangeSymmetric": True, "QuantizeBias": False},
        )
        shutil.copyfile(output_path, destination)
    graph = onnx.load_model(destination)
    onnx.checker.check_model(graph)
    quantize_nodes = sum(node.op_type == "QuantizeLinear" for node in graph.graph.node)
    if len(consumed) < 128 or not quantize_nodes:
        raise RuntimeError("The explicit INT8 graph did not use the intended calibration data")
    return consumed, quantize_nodes


def build_variant(folder, variant):
    settings = config()
    size = settings["input_size"]
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    calibration = []
    consumed, quantize_nodes = [], 0
    if variant == "int8":
        weights = MODELS / "yolo26n.pt"
        calibration = [folder / name for name in CALIBRATION_VIDEOS]
        input_onnx = MODELS / "yolo26n.onnx"
        onnx = folder / "yolo26n-int8-qdq.onnx"
        consumed, quantize_nodes = quantize_for_tensorrt(input_onnx, onnx, calibration, size)
        precision = "Explicit symmetric INT8 Q/DQ on Conv, FP16 enabled for floating-point operations, TF32 disabled"
        model = "yolo26n-int8"
    else:
        weights = folder / "yolo26s.pt"
        os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".runtime" / "ultralytics")
        from ultralytics import YOLO

        onnx = Path(YOLO(str(weights)).export(format="onnx", imgsz=size, batch=4, dynamic=True,
            simplify=False, opset=17, device="cpu", nms=False, max_det=settings["max_det"]))
        precision = "FP16 enabled, TF32 disabled"
        model = "yolo26s-fp16"
    engine_path = folder / f"{model}.engine"
    build_engine(engine_path, onnx, size, 4)
    engine = Engine(engine_path, 4)
    image = np.zeros((size, size, 3), np.uint8)
    shapes = {}
    for batch in range(1, 5):
        outputs = engine.forward([image]*batch)
        if any(value.shape[0] != batch or not np.isfinite(value).all() for value in outputs.values()):
            raise ValueError(f"Invalid {model} engine output at batch {batch}")
        shapes[batch] = {key: list(value.shape) for key, value in outputs.items()}
    inspector = engine.engine.create_engine_inspector()
    inspector.execution_context = engine.context
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (folder / f"{model}.layers.json").write_text(layers, encoding="utf-8")
    int8_mentions = len(re.findall(r"\bint8\b", layers, re.IGNORECASE))
    if quantize_nodes and not int8_mentions:
        raise RuntimeError("Engine inspector does not show any INT8 tensor formats")
    result = {
        "engine_sha256": sha256(engine_path), "checkpoint_sha256": sha256(weights),
        "onnx_sha256": sha256(onnx), "precision": precision, "output_shapes_by_batch": shapes,
        "inspector_int8_format_mentions": int8_mentions,
    }
    if quantize_nodes:
        result.update(
            fp32_onnx_sha256=sha256(input_onnx), quantize_linear_nodes=quantize_nodes,
            calibration_packages=CALIBRATION_PACKAGES, calibration_method="symmetric MinMax",
            calibration_preprocess="4:3 black canvas, RGB 640 letterbox, float32 / 255",
            calibration_frames=consumed,
            calibration=[{"path": path.name, "sha256": sha256(path),
                          "source_url": f"https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/{path.name}"}
                         for path in calibration],
        )
    write_json(folder / f"{model}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("variant", choices=("int8", "small"))
    args = parser.parse_args()
    build_variant(args.folder, args.variant)
