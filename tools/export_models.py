"""Export the public COCO-pretrained detectors to static ONNX graphs (FP32) at three input sizes.

Requires the optional Ultralytics dependency (AGPL-3.0): ``pip install -e ".[export]"``.
Weights are downloaded by Ultralytics on first use; nothing is redistributed by this repository.

    python tools/export_models.py --config configs/jade_v1.yaml --out models
"""
import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/jade_v1.yaml")
ap.add_argument("--out", default="models")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for m in cfg["models"]:
    for s in cfg["input_sizes"]:
        kw = dict(end2end=True) if m in (cfg.get("nms_free") or []) else {}   # YOLOv10: [1, 300, 6] output
        p = YOLO(f"{m}.pt").export(format="onnx", imgsz=s, opset=17, simplify=True, dynamic=False, **kw)
        shutil.move(p, out / f"{m}_{s}_fp32.onnx")
        print(f"{m} @ {s} -> {out / f'{m}_{s}_fp32.onnx'}")
