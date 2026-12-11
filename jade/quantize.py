"""Post-training static INT8 quantization (QDQ, per-channel weights) with ONNX Runtime.

The head post-processing operators (distribution-focal decoding, sigmoid, concatenation and, for
NMS-free heads, top-k selection) stay in FP32 so that pixel-scale box coordinates and class
probabilities are not forced onto one shared 8-bit grid.
"""
from __future__ import annotations

import glob
import os
import random
from pathlib import Path

import cv2
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .detector import letterbox

HEAD_IDX = {"yolov8n": 22, "yolov8s": 22, "yolo11n": 23, "yolo11s": 23, "yolov10n": 23}
METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
           "entropy": CalibrationMethod.Entropy}


class KittiReader(CalibrationDataReader):
    def __init__(self, files, S, name):
        self.files, self.S, self.name, self.i = files, S, name, 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        im = cv2.imread(self.files[self.i]); self.i += 1
        lb, *_ = letterbox(im, self.S)
        return {self.name: cv2.dnn.blobFromImage(lb, 1 / 255.0, swapRB=True)}

    def rewind(self):
        self.i = 0


def head_exclusions(model_path, head_idx):
    g = onnx.load(str(model_path)).graph
    tag = f"/model.{head_idx}/"
    return [n.name for n in g.node if tag in n.name and n.op_type != "Conv"]


def calibration_files(kitti_root, n=64, seed=0):
    """Calibration images drawn from the KITTI training split (disjoint from evaluation)."""
    random.seed(seed)
    files = sorted(glob.glob(str(Path(kitti_root) / "images" / "train" / "*.png")))
    random.shuffle(files)
    return files[:n]


def quantize(model, size, calib_files, model_dir, method="minmax"):
    d = Path(model_dir)
    src, pre, dst = d / f"{model}_{size}_fp32.onnx", d / f"{model}_{size}_pre.onnx", d / f"{model}_{size}_int8.onnx"
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    name = onnx.load(str(pre)).graph.input[0].name
    excl = head_exclusions(pre, HEAD_IDX[model])
    quantize_static(str(pre), str(dst), KittiReader(calib_files, size, name), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=METHODS[method], nodes_to_exclude=excl,
                    extra_options={"CalibPercentile": 99.99} if method == "percentile" else {})
    os.remove(pre)
    return dst, len(excl)
