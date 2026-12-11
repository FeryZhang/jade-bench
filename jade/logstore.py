"""Read access to the logs of a run directory, stored per run or packed.

The harness writes one file per run (``logs/{events,frames}__{cond}__{config}__{load}.csv.gz`` and
``logs/ap__....npz``). ``jade pack`` concatenates them into three files -- ``logs/events.csv.gz``,
``logs/frames.csv.gz`` and ``logs/ap.npz`` -- with leading ``cond``, ``cfg`` and ``load`` columns.
Packing copies the CSV text verbatim, so both layouts parse to identical numbers.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["cond", "cfg", "load"]
PACKED = {"events": "events.csv.gz", "frames": "frames.csv.gz", "ap": "ap.npz"}


def tag(cond, cfg, load) -> str:
    return f"{cond}__{cfg}__{load}"


def _key(name: str, kind: str):
    return tuple(name[len(kind) + 2:].split(".")[0].split("__"))


class LogStore:
    """Uniform access to the event, frame and AP logs of a run directory."""

    def __init__(self, run_dir):
        self.logs = Path(run_dir) / "logs"
        self.packed = (self.logs / PACKED["frames"]).exists()
        self._cache = {}

    def _table(self, kind):
        if kind not in self._cache:
            df = pd.read_csv(self.logs / PACKED[kind])
            self._cache[kind] = {tuple(k): g.drop(columns=KEY).reset_index(drop=True)
                                 for k, g in df.groupby(KEY, sort=False)}
        return self._cache[kind]

    def runs(self):
        """(condition, configuration, load) of every logged run, sorted."""
        keys = list(self._table("frames")) if self.packed else [_key(p.name, "frames") for p in self.logs.glob("frames__*.csv.gz")]
        return sorted(keys, key=lambda k: tag(*k))

    def event_runs(self):
        """Runs with an event log, in canonical write order (the pooling order of the replay)."""
        if self.packed:
            return list(self._table("events"))
        man = self.logs / "MANIFEST.txt"
        if man.exists():
            return [_key(s.strip(), "events") for s in man.read_text().splitlines() if s.strip()]
        return sorted((_key(p.name, "events") for p in self.logs.glob("events__*.csv.gz")), key=lambda k: tag(*k))

    def has(self, cond, cfg, load) -> bool:
        if self.packed:
            return (cond, cfg, load) in self._table("frames")
        return (self.logs / f"frames__{tag(cond, cfg, load)}.csv.gz").exists()

    def frames(self, cond, cfg, load) -> pd.DataFrame:
        if self.packed:
            return self._table("frames")[(cond, cfg, load)]
        return pd.read_csv(self.logs / f"frames__{tag(cond, cfg, load)}.csv.gz")

    def events(self, cond, cfg, load) -> pd.DataFrame:
        if self.packed:
            return self._table("events")[(cond, cfg, load)]
        return pd.read_csv(self.logs / f"events__{tag(cond, cfg, load)}.csv.gz")

    def ap(self, cond, cfg, load):
        """(scores, status, n_gt) of the low-threshold person detections, or None."""
        t = tag(cond, cfg, load)
        if self.packed:
            if "ap" not in self._cache:
                self._cache["ap"] = np.load(self.logs / PACKED["ap"])
            z = self._cache["ap"]
            return (z[f"{t}__s"], z[f"{t}__t"], int(z[f"{t}__n_gt"])) if f"{t}__s" in z.files else None
        p = self.logs / f"ap__{t}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        return z["s"], z["t"], int(z["n_gt"])


def load_events(run_dir, cond, cfg, load) -> pd.DataFrame:
    """Event log of one run, e.g. ``load_events("results/reference-x86-1core", "clean", "yolo11n-int8-640", "idle")``."""
    return LogStore(run_dir).events(cond, cfg, load)


def pack(run_dir, remove: bool = True) -> Path:
    """Concatenate per-run logs into ``events.csv.gz``, ``frames.csv.gz`` and ``ap.npz`` (text copied verbatim)."""
    store = LogStore(run_dir)
    logs = store.logs
    if store.packed:
        return logs
    order = store.event_runs()
    done = []
    for kind in ("events", "frames"):
        with open(logs / PACKED[kind], "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8", newline="") as out:
            header = None
            for k in order:
                src = logs / f"{kind}__{tag(*k)}.csv.gz"
                with gzip.open(src, "rt", encoding="utf-8", newline="") as fh:
                    h = fh.readline()
                    if header is None:
                        header = h
                        out.write("cond,cfg,load," + h)
                    elif h != header:
                        raise ValueError(f"{src.name}: columns differ from the other runs")
                    prefix = ",".join(k) + ","
                    for line in fh:
                        out.write(prefix + line)
                done.append(src)
    arrays = {}
    for k in order:
        src = logs / f"ap__{tag(*k)}.npz"
        if src.exists():
            z = np.load(src)
            for name in ("s", "t", "n_gt"):
                arrays[f"{tag(*k)}__{name}"] = z[name]
            done.append(src)
    np.savez_compressed(logs / PACKED["ap"], **arrays)
    if remove:
        for p in done + [logs / "MANIFEST.txt"]:
            p.unlink(missing_ok=True)
    return logs
