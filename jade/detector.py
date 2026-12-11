"""ONNX Runtime detector with separately timed pre-processing, inference and decoding.

The timed path covers everything a deployed detector does between receiving a frame and emitting
final detections: letterboxing and normalisation, the network, box decoding and class-aware
non-maximum suppression (absent for NMS-free heads such as YOLOv10).
"""
import time

import cv2
import numpy as np
import onnxruntime as ort

PERSON = 0  # COCO class index of 'person'


def letterbox(img, S):
    h, w = img.shape[:2]
    r = min(S / h, S / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (S - nh) // 2, (S - nw) // 2
    out = np.full((S, S, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = im
    return out, r, left, top


def _nms_batched(boxes, scores, classes, conf, iou):
    """Class-aware NMS on x, y, w, h boxes (OpenCV when available, NumPy otherwise)."""
    fn = getattr(getattr(cv2, "dnn", None), "NMSBoxesBatched", None)
    if fn is not None:
        return np.array(fn(boxes.tolist(), scores.tolist(), classes.tolist(), conf, iou), dtype=np.int64).reshape(-1)
    keep = []
    for c in np.unique(classes):
        idx = np.flatnonzero(classes == c)
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while idx.size:
            i = idx[0]; keep.append(i)
            b = boxes[idx[1:]]
            x1 = np.maximum(boxes[i, 0], b[:, 0]); y1 = np.maximum(boxes[i, 1], b[:, 1])
            x2 = np.minimum(boxes[i, 0] + boxes[i, 2], b[:, 0] + b[:, 2])
            y2 = np.minimum(boxes[i, 1] + boxes[i, 3], b[:, 1] + b[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            u = boxes[i, 2] * boxes[i, 3] + b[:, 2] * b[:, 3] - inter
            idx = idx[1:][inter / np.maximum(u, 1e-9) <= iou]
    keep = np.array(keep, dtype=np.int64)
    return keep[np.argsort(-scores[keep], kind="stable")]


class Detector:
    """Single-image detector; ``end2end=True`` selects NMS-free heads with a [1, K, 6] output."""

    def __init__(self, path, S, threads=1, end2end=False):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.S, self.end2end = S, end2end

    def preprocess(self, img):
        lb, r, dx, dy = letterbox(img, self.S)
        x = cv2.dnn.blobFromImage(lb, 1 / 255.0, swapRB=True)  # NCHW float32 RGB
        return x, r, dx, dy

    def infer(self, x):
        return self.sess.run(None, {self.inp: x})[0]

    def decode(self, out, r, dx, dy, conf=0.25, iou=0.45, person_only=False):
        if self.end2end:  # [1, K, 6]: x1 y1 x2 y2 score cls
            d = out[0]
            m = d[:, 4] >= conf
            if person_only:
                m &= d[:, 5] == PERSON
            d = d[m]
            boxes, scores, cls = d[:, :4].copy(), d[:, 4].copy(), d[:, 5].astype(np.int32)
        else:  # [1, 4 + nc, N] raw head output, NMS required
            p = out[0]
            cs = p[4:]
            if person_only:
                sc = cs[PERSON]
                m = sc >= conf
                cls_all = np.zeros(m.sum(), np.int32)
                scores = sc[m]
            else:
                smax = cs.max(0)
                m = smax >= conf
                scores = smax[m]
                cls_all = cs[:, m].argmax(0).astype(np.int32)
            xywh = p[:4, m].T
            if len(scores):
                b = np.empty_like(xywh)
                b[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
                b[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
                b[:, 2] = xywh[:, 2]
                b[:, 3] = xywh[:, 3]
                keep = _nms_batched(b, scores, cls_all, conf, iou)[:300]
                b = b[keep]
                boxes = np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], 1)
                scores, cls = scores[keep], cls_all[keep]
            else:
                boxes = np.zeros((0, 4), np.float32); cls = cls_all
        if len(boxes):
            boxes[:, [0, 2]] -= dx
            boxes[:, [1, 3]] -= dy
            boxes /= r
        return boxes, scores, cls

    def __call__(self, img, conf=0.25):
        """Timed end-to-end call: detections, raw output and stage timings in seconds."""
        t0 = time.perf_counter()
        x, r, dx, dy = self.preprocess(img)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        det = self.decode(out, r, dx, dy, conf=conf)
        t3 = time.perf_counter()
        return det, (out, r, dx, dy), (t1 - t0, t2 - t1, t3 - t2)
