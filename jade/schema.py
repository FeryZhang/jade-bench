"""JADE log format v1.0: field definitions and a validator for run directories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .logstore import LogStore

EVENT_FIELDS = {
    "img": "frame index within the run (cluster key for resampling)",
    "ped": "object index within the frame",
    "h": "ground-truth box height (px)",
    "occ": "largest fraction of the box covered by another annotated object",
    "trunc": "object truncated by the image border",
    "small": "object shorter than the small-object height (40 px)",
    "hard": "small, occluded (occ >= 0.25) or truncated",
    "correct": "matched by a detection with IoU >= 0.5 at the score threshold",
    "iou": "IoU of the matched detection (0 if unmatched)",
    "score": "confidence of the matched detection (0 if unmatched)",
    "gx1": "ground-truth box, left (px)", "gy1": "ground-truth box, top (px)",
    "gx2": "ground-truth box, right (px)", "gy2": "ground-truth box, bottom (px)",
    "dx1": "matched detection box, left (px; empty if unmatched)", "dy1": "matched detection box, top (px)",
    "dx2": "matched detection box, right (px)", "dy2": "matched detection box, bottom (px)",
    "lat_ms": "end-to-end latency of the frame that contains the event (ms)",
    "level": "execution level chosen by the policy (0 = most accurate)",
    "res": "network input size used for the frame (px)",
}
FRAME_FIELDS = {
    "img": "frame index within the run",
    "t_rel": "start of the frame relative to the start of the run (s)",
    "lat_ms": "end-to-end latency: pre-processing + inference + decoding/NMS (ms)",
    "pre_ms": "pre-processing time (ms)",
    "inf_ms": "network inference time (ms)",
    "post_ms": "decoding and NMS time (ms)",
    "cpu_share": "CPU time of the inference thread divided by wall time",
    "n_gt": "evaluated objects in the frame",
    "n_tp": "objects detected correctly",
    "n_fp": "false-positive person detections",
    "n_person": "person detections",
    "n_det": "detections of all classes",
    "level": "execution level",
    "res": "network input size (px)",
}
MINIMAL_EVENT_FIELDS = ("correct", "lat_ms")


def validate_run(run_dir) -> list:
    """Return the list of problems found (empty when the run directory conforms)."""
    run = Path(run_dir); logs = run / "logs"; problems = []
    for name in ("campaign.json", "index.json"):
        if not (run / name).exists():
            problems.append(f"missing {name}")
    store = LogStore(run)
    runs = store.runs()
    if not runs:
        return problems + [f"no frame logs in {logs}"]
    with_events = set(store.event_runs())
    n_img = len(json.loads((run / "index.json").read_text())["W"]) if (run / "index.json").exists() else None
    for k in runs:
        tag = "/".join(k)
        if k not in with_events:
            problems.append(f"{tag}: event log missing")
            continue
        fr, ev = store.frames(*k), store.events(*k)
        missing = [c for c in FRAME_FIELDS if c not in fr.columns] + [c for c in EVENT_FIELDS if c not in ev.columns]
        if missing:
            problems.append(f"{tag}: missing fields {missing}")
            continue
        if n_img is not None and len(fr) != n_img:
            problems.append(f"{tag}: {len(fr)} frames but the index lists {n_img}")
        if not (fr["lat_ms"] > 0).all():
            problems.append(f"{tag}: non-positive latency")
        g = ev.groupby("img")
        if not np.array_equal(g["correct"].sum().reindex(fr["img"], fill_value=0).to_numpy(), fr["n_tp"].to_numpy()):
            problems.append(f"{tag}: per-frame n_tp disagrees with the event log")
        if not np.array_equal(g.size().reindex(fr["img"], fill_value=0).to_numpy(), fr["n_gt"].to_numpy()):
            problems.append(f"{tag}: per-frame n_gt disagrees with the event log")
        if not np.allclose(ev["img"].map(fr.set_index("img")["lat_ms"]).to_numpy(), ev["lat_ms"].to_numpy()):
            problems.append(f"{tag}: event latency differs from its frame latency")
    return problems
