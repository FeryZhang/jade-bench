"""Measurement harness of the JADE perception layer.

Each configuration processes the evaluation frames back to back under a controlled CPU-load
condition. Every frame is timed end to end (pre-processing, inference, decoding and NMS) and every
annotated object becomes one time-stamped event in the run's log (see docs/PROTOCOL.md).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import PROTOCOL_VERSION, __version__, paths
from .campaign import Campaign, load_config
from .controller import Controller
from .loads import pin_current_process
from .loads import start as start_load
from .loads import stop as stop_load
from .matching import match

EVENT_COLUMNS = ["img", "ped", "h", "occ", "trunc", "small", "hard", "correct", "iou", "score",
                 "gx1", "gy1", "gx2", "gy2", "dx1", "dy1", "dx2", "dy2", "lat_ms", "level", "res"]
FRAME_COLUMNS = ["img", "t_rel", "lat_ms", "pre_ms", "inf_ms", "post_ms", "cpu_share", "n_gt", "n_tp",
                 "n_fp", "n_person", "n_det", "level", "res"]


def make_detector(model, precision, size, model_dir, nms_free=()):
    from .detector import Detector
    path = Path(model_dir) / f"{model}_{size}_{precision}.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: export and quantize the models first (docs/REPRODUCING.md)")
    return Detector(path, size, threads=1, end2end=model in nms_free)


def run_pass(name, ladder, dets, costs, items, imgs, cond, load, logdir, want_ap, conf=0.25,
             d_ctrl=0.100, load_kw=None):
    """One measured run: one execution configuration, one input condition, one load condition."""
    ctrl = Controller(costs, D=d_ctrl) if len(ladder) > 1 else None
    ev, fr, ap_s, ap_t = [], [], [], []
    proc = start_load(load, **(load_kw or {}))
    t_pass = time.perf_counter()
    try:
        for k, (it, im) in enumerate(zip(items, imgs)):
            lvl = ctrl.level if ctrl else 0
            det = dets[lvl]
            c0 = time.thread_time(); w0 = time.perf_counter()
            (b, s, c), raw, (tp, ti, tq) = det(im, conf=conf)
            w1 = time.perf_counter(); c1 = time.thread_time()
            lat = w1 - w0
            if ctrl:
                ctrl.update(lat)
            # ---- scoring happens outside the timed region ----
            pm = c == 0
            gm, giou, gidx, st = match(b[pm], s[pm], it["gt"], it["ign"])
            ps = s[pm]
            s_ = ladder[lvl][2]
            for j in range(it["n_ped"]):
                ev.append((k, j, it["h"][j], it["occ"][j], bool(it["trunc"][j]), bool(it["small"][j]),
                           bool(it["hard"][j]), bool(gm[j]), float(giou[j]),
                           float(ps[gidx[j]]) if gidx[j] >= 0 else 0.0,
                           *[float(v) for v in it["gt"][j]],
                           *([float(v) for v in b[pm][gidx[j]]] if gidx[j] >= 0 else [np.nan] * 4),
                           lat * 1e3, lvl, s_))
            fr.append((k, w0 - t_pass, lat * 1e3, tp * 1e3, ti * 1e3, tq * 1e3, (c1 - c0) / max(lat, 1e-9),
                       it["n_ped"], int(gm.sum()), int((st == 0).sum()), int(pm.sum()), int(len(s)), lvl, s_))
            if want_ap:
                out, r, dx, dy = raw
                bb, ss, _ = det.decode(out, r, dx, dy, conf=0.01, person_only=True)
                _, _, _, st2 = match(bb, ss, it["gt"], it["ign"])
                keep = st2 >= 0
                ap_s.append(ss[keep]); ap_t.append(st2[keep])
    finally:
        stop_load(proc)
    tag = f"{cond}__{name}__{load}"
    pd.DataFrame(ev, columns=EVENT_COLUMNS).to_csv(logdir / f"events__{tag}.csv.gz", index=False)
    pd.DataFrame(fr, columns=FRAME_COLUMNS).to_csv(logdir / f"frames__{tag}.csv.gz", index=False)
    if want_ap:
        np.savez_compressed(logdir / f"ap__{tag}.npz", s=np.concatenate(ap_s), t=np.concatenate(ap_t),
                            n_gt=sum(i["n_ped"] for i in items))
    with open(logdir / "MANIFEST.txt", "a") as fh:
        fh.write(f"events__{tag}.csv.gz\n")


def run_campaign(config, out_dir, kitti_root=None, model_dir=None, limit=None, pack=False, log=print):
    """Measure every (input condition, configuration, load) of a campaign; resumable."""
    import cv2

    from .corruptions import apply as corrupt
    from .datasets.kitti import build_index

    cfg = load_config(config)
    camp = Campaign(cfg)
    out = Path(out_dir); logdir = out / "logs"; logdir.mkdir(parents=True, exist_ok=True)
    kroot = Path(kitti_root) if kitti_root else paths.KITTI
    mdir = Path(model_dir) if model_dir else paths.MODELS
    pin_current_process(cfg.get("pin_cpu"))
    split = (cfg.get("dataset") or {}).get("split", "val")
    items = build_index(split, root=kroot)
    if limit:
        items = items[:limit]
    if not items:
        raise FileNotFoundError(f"no evaluation images found under {kroot / 'images' / split}")
    (out / "index.json").write_text(json.dumps(dict(
        dataset="kitti", split=split, path=[str(Path(i["path"]).relative_to(kroot)) for i in items],
        W=[i["W"] for i in items], H=[i["H"] for i in items], n_ped=[i["n_ped"] for i in items])))
    (out / "campaign.json").write_text(json.dumps(dict(
        protocol=PROTOCOL_VERSION, jade=__version__, n_images=len(items),
        n_events=int(sum(i["n_ped"] for i in items)), config=cfg,
        ladders={k: [list(x) for x in v] for k, v in camp.ladders.items()}), indent=1))
    conf = float(cfg.get("confidence", 0.25))
    d_ctrl = float(cfg.get("controller_deadline_ms", 100)) / 1000.0
    load_kw = dict(cpu=cfg.get("pin_cpu"), **(cfg.get("bursty") or {}))
    log(f"campaign '{cfg.get('name', 'jade')}': {camp.n_runs()} runs over {len(items)} images -> {out}")
    with open(out / "run_log.txt", "a") as runlog:
        for cond, names, loads in camp.plan():
            imgs = None
            for name in names:
                todo = [l for l in loads if not (logdir / f"frames__{cond}__{name}__{l}.csv.gz").exists()]
                if not todo:
                    continue
                if imgs is None:
                    imgs = [corrupt(cv2.imread(i["path"]), cond, seed=k) for k, i in enumerate(items)]
                ladder = camp.ladders[name]
                dets = [make_detector(*lv, mdir, camp.nms_free) for lv in ladder]
                costs = []
                for d in dets:  # warm-up and idle cost profile for the controller
                    ts = []
                    for im in imgs[:8]:
                        t0 = time.perf_counter(); d(im); ts.append(time.perf_counter() - t0)
                    costs.append(float(np.median(ts[3:] if len(ts) > 3 else ts)))
                for load in todo:
                    t0 = time.time()
                    run_pass(name, ladder, dets, costs, items, imgs, cond, load, logdir,
                             (load == "idle") or len(ladder) > 1, conf=conf, d_ctrl=d_ctrl, load_kw=load_kw)
                    msg = f"{time.strftime('%H:%M:%S')} {cond}__{name}__{load} {time.time() - t0:.1f}s"
                    runlog.write(msg + "\n"); runlog.flush(); log(msg)
                del dets; gc.collect()
            imgs = None; gc.collect()
        runlog.write("DONE\n")
    if pack:
        from .logstore import pack as pack_logs
        pack_logs(out)
    return out
