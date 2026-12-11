"""Campaign configuration: the execution configurations, input conditions and loads to measure."""
from __future__ import annotations

import json
from pathlib import Path

import yaml


def load_config(config) -> dict:
    if isinstance(config, dict):
        return config
    with open(config) as fh:
        return yaml.safe_load(fh)


class Campaign:
    """Expands a campaign configuration into execution ladders and a measurement plan.

    A fixed configuration is the one-level ladder ``[(model, precision, input_size)]``; an adaptive
    configuration lists its levels from the most accurate to the cheapest.
    """

    def __init__(self, config):
        cfg = load_config(config)
        self.cfg = cfg
        self.fixed = {f"{m}-{p}-{s}": [(m, p, int(s))] for m in cfg["models"]
                      for p in cfg["precisions"] for s in cfg["input_sizes"]}
        self.adaptive = {k: [(m, p, int(s)) for m, p, s in v] for k, v in (cfg.get("adaptive") or {}).items()}
        self.ladders = {**self.fixed, **self.adaptive}
        self.nms_free = set(cfg.get("nms_free") or [])

    @classmethod
    def from_run(cls, run_dir):
        return cls(json.loads((Path(run_dir) / "campaign.json").read_text())["config"])

    def plan(self):
        """List of (input condition, configuration names, load conditions)."""
        out = []
        for step in self.cfg["campaign"]:
            sel = step.get("configs", "all")
            if sel == "all":
                names = list(self.ladders)
            else:
                sizes = sel.get("fixed_sizes")
                names = [n for n, lad in self.fixed.items() if sizes is None or lad[0][2] in sizes]
                names += list(sel.get("adaptive") or [])
            out.append((step["condition"], names, list(step["loads"])))
        return out

    def n_runs(self) -> int:
        return sum(len(n) * len(loads) for _, n, loads in self.plan())
