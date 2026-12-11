"""JAAD adapter: per-frame pedestrian boxes at 30 fps with occlusion and crossing labels.

``build_tracks`` parses the CVAT-style XML annotations of the official JAAD repository
(https://github.com/ykotseruba/JAAD); ``save_tracks`` / ``load_tracks`` keep them as three plain
tables (clips, pedestrians, boxes) that load in seconds.
"""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

OCC = {"none": 0, "part": 1, "full": 2}
CROSS = {"crossing": 1, "not-crossing": 0}


def parse_clip(path):
    r = ET.parse(path).getroot()
    task = r.find("meta/task")
    n = int(task.find("size").text)
    W = int(task.find("original_size/width").text); H = int(task.find("original_size/height").text)
    peds = []
    for tr in r.findall("track"):
        lab = tr.get("label")
        if lab not in ("pedestrian", "ped"):
            continue
        fr, bx, oc, cr, pid = [], [], [], [], None
        for b in tr.findall("box"):
            if b.get("outside") == "1":
                continue
            a = {x.get("name"): x.text for x in b.findall("attribute")}
            pid = a.get("id", pid)
            fr.append(int(b.get("frame")))
            bx.append([float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
            oc.append(OCC.get(a.get("occlusion", "none"), 0))
            cr.append(CROSS.get(a.get("cross"), -1))
        if len(fr) < 2:
            continue
        o = np.argsort(fr)
        peds.append(dict(id=pid, label=lab, frames=np.array(fr)[o], boxes=np.array(bx, np.float32)[o],
                         occ=np.array(oc, np.int8)[o], cross=np.array(cr, np.int8)[o]))
    return dict(vid=os.path.basename(path)[:-4], W=W, H=H, n=n, peds=peds)


def load_attributes(root):
    att = {}
    for f in sorted(glob.glob(str(Path(root) / "annotations_attributes" / "*.xml"))):
        for p in ET.parse(f).getroot().findall("pedestrian"):
            att[p.get("id")] = dict(crossing=int(p.get("crossing")), crossing_point=int(p.get("crossing_point")))
    return att


def build_tracks(root):
    root = Path(root)
    files = sorted(glob.glob(str(root / "annotations" / "*.xml")))
    if not files:
        raise FileNotFoundError(f"no JAAD annotations under {root / 'annotations'}")
    clips = [parse_clip(f) for f in files]
    att = load_attributes(root)
    for c in clips:
        for p in c["peds"]:
            p.update(att.get(p["id"], dict(crossing=-2, crossing_point=-1)))
    return clips


def save_tracks(clips, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(i, c["vid"], c["W"], c["H"], c["n"]) for i, c in enumerate(clips)],
                 columns=["clip", "vid", "W", "H", "n_frames"]).to_csv(out / "clips.csv", index=False)
    peds, parts = [], []
    for i, c in enumerate(clips):
        for j, p in enumerate(c["peds"]):
            peds.append((i, j, p["id"] or "", p["label"], p.get("crossing", -2), p.get("crossing_point", -1)))
            b = p["boxes"].astype(np.float64)
            parts.append(pd.DataFrame({"clip": i, "ped": j, "frame": p["frames"], "x1": b[:, 0], "y1": b[:, 1],
                                       "x2": b[:, 2], "y2": b[:, 3], "occ": p["occ"], "cross": p["cross"]}))
    pd.DataFrame(peds, columns=["clip", "ped", "id", "label", "crossing", "crossing_point"]).to_csv(
        out / "pedestrians.csv", index=False)
    pd.concat(parts, ignore_index=True).to_csv(out / "boxes.csv.gz", index=False)
    return out


def load_tracks(tracks_dir):
    d = Path(tracks_dir)
    if not (d / "boxes.csv.gz").exists():
        raise FileNotFoundError(f"{d} holds no JAAD track tables; run 'jade prepare-jaad' first")
    cl = pd.read_csv(d / "clips.csv")
    pe = pd.read_csv(d / "pedestrians.csv", keep_default_na=False, dtype={"id": str, "label": str})
    bx = pd.read_csv(d / "boxes.csv.gz")
    clips = [dict(vid=str(r.vid), W=int(r.W), H=int(r.H), n=int(r.n_frames), peds=[]) for r in cl.itertuples()]
    ci, pi = bx["clip"].to_numpy(), bx["ped"].to_numpy()
    start = np.flatnonzero(np.r_[True, (ci[1:] != ci[:-1]) | (pi[1:] != pi[:-1])])
    stop = np.r_[start[1:], len(bx)]
    F = bx["frame"].to_numpy(np.int64)
    B = bx[["x1", "y1", "x2", "y2"]].to_numpy(np.float64).astype(np.float32)
    O = bx["occ"].to_numpy(np.int8); X = bx["cross"].to_numpy(np.int8)
    info = {(int(r.clip), int(r.ped)): r for r in pe.itertuples()}
    for s, e in zip(start, stop):
        r = info[(int(ci[s]), int(pi[s]))]
        clips[int(ci[s])]["peds"].append(dict(id=r.id or None, label=r.label, frames=F[s:e], boxes=B[s:e],
                                               occ=O[s:e], cross=X[s:e], crossing=int(r.crossing),
                                               crossing_point=int(r.crossing_point)))
    return clips


def summary(clips) -> str:
    peds = [p for c in clips for p in c["peds"]]
    return (f"{len(clips)} clips, {sum(c['n'] for c in clips):,} frames, {len(peds):,} pedestrian tracks "
            f"({sum(p['label'] == 'pedestrian' for p in peds)} with behavioural labels, "
            f"{sum(p.get('crossing') == 1 for p in peds)} crossing)")
