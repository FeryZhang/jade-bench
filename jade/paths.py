"""Default locations of a JADE workspace; every one can be overridden by an environment variable."""
from __future__ import annotations

import os
from pathlib import Path


def _env(var: str, default) -> Path:
    return Path(os.environ.get(var, str(default))).expanduser()


DATA = _env("JADE_DATA", "data")
KITTI = _env("JADE_KITTI", DATA / "kitti")
JAAD = _env("JADE_JAAD", DATA / "JAAD")
TRACKS = _env("JADE_TRACKS", DATA / "jaad_tracks")
MODELS = _env("JADE_MODELS", "models")
RUNS = _env("JADE_RUNS", "runs")
