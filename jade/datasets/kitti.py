"""KITTI 2D object detection adapter (Ultralytics YOLO-format export).

Builds the JADE perception event set: annotated pedestrians of height >= 25 px in the validation
split, the ignore regions (cyclists, sitting persons and smaller pedestrians) and the hard-event
strata (small, occluded or truncated).
"""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np

from .. import paths

CLASSES = {0: "car", 1: "van", 2: "truck", 3: "pedestrian", 4: "person_sitting", 5: "cyclist",
           6: "tram", 7: "misc"}
PEDESTRIAN = 3
IGNORE = (4, 5)
MIN_H = 25.0     # minimum height of an evaluated pedestrian (px)
SMALL_H = 40.0   # 'small' threshold (KITTI 'easy' height)
OCCLUDED = 0.25  # box fraction covered by another annotated object that makes an event hard


def label_path(img_path) -> Path:
    p = Path(img_path)
    return p.parents[2] / "labels" / p.parent.name / f"{p.stem}.txt"


def load_labels(img_path):
    lab = label_path(img_path)
    h, w = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
    h, w = h * 2, w * 2
    rows = []
    if lab.exists():
        for line in lab.read_text().strip().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
            rows.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return rows, (h, w)


def build_index(split: str = "val", root=None, only_with_ped: bool = True):
    """Evaluation index: one dict per image with ground truth, ignore regions and event strata."""
    root = Path(root) if root else paths.KITTI
    items = []
    for f in sorted(glob.glob(str(root / "images" / split / "*.png"))):
        rows, (H, W) = load_labels(f)
        ped = np.array([r[1:] for r in rows if r[0] == PEDESTRIAN], dtype=np.float32).reshape(-1, 4)
        ign = np.array([r[1:] for r in rows if r[0] in IGNORE], dtype=np.float32).reshape(-1, 4)
        others = np.array([r[1:] for r in rows if r[0] != PEDESTRIAN], dtype=np.float32).reshape(-1, 4)
        hts = ped[:, 3] - ped[:, 1] if len(ped) else np.zeros(0)
        tiny = hts < MIN_H
        if tiny.any():  # too small to be evaluated: becomes an ignore region
            ign = np.concatenate([ign, ped[tiny]], 0); ped = ped[~tiny]; hts = hts[~tiny]
        if only_with_ped and len(ped) == 0:
            continue
        allb = np.concatenate([ped, others], 0)
        occ = np.zeros(len(ped))
        for i, b in enumerate(ped):  # occlusion proxy: largest coverage by another annotated object
            ix1 = np.maximum(b[0], allb[:, 0]); iy1 = np.maximum(b[1], allb[:, 1])
            ix2 = np.minimum(b[2], allb[:, 2]); iy2 = np.minimum(b[3], allb[:, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            inter[i] = 0
            occ[i] = inter.max() / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-9) if len(inter) else 0
        trunc = ((ped[:, 0] <= 2) | (ped[:, 2] >= W - 2) | (ped[:, 3] >= H - 2)) if len(ped) else np.zeros(0, bool)
        small = hts < SMALL_H
        hard = small | (occ >= OCCLUDED) | trunc
        items.append(dict(path=f, H=H, W=W, gt=ped, h=hts, occ=occ, trunc=trunc, small=small,
                          hard=hard, ign=ign, n_ped=len(ped), n_obj=len(rows)))
    return items
