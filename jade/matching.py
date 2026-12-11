"""IoU-based event matching of detection outputs (greedy in descending confidence)."""
import numpy as np


def iou_matrix(a, b):
    """Pairwise IoU of boxes ``a`` (N, 4) and ``b`` (M, 4) given as x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match(det_boxes, det_scores, gt, ign, iou_thr=0.5):
    """Match detections to ground-truth events.

    Returns ``(gt_matched, gt_iou, gt_det_index, det_status)``; ``det_status`` is 1 for a true
    positive, 0 for a false positive and -1 for an ignored detection (a duplicate on an already
    matched object, or a detection on an ignore region).
    """
    order = np.argsort(-det_scores)
    gm = np.zeros(len(gt), bool); giou = np.zeros(len(gt)); gidx = -np.ones(len(gt), int)
    st = np.zeros(len(det_boxes), int)
    I = iou_matrix(det_boxes, gt); Ig = iou_matrix(det_boxes, ign)
    for d in order:
        if len(gt):
            cand = np.where(~gm)[0]
            if len(cand):
                j = cand[np.argmax(I[d, cand])]
                if I[d, j] >= iou_thr:
                    gm[j] = True; giou[j] = I[d, j]; gidx[j] = d; st[d] = 1
                    continue
        if (len(gt) and I[d].max() >= iou_thr) or (len(ign) and Ig[d].max() >= 0.5):
            st[d] = -1
        else:
            st[d] = 0
    return gm, giou, gidx, st
