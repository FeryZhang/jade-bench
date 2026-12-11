"""Deadline-aware ladder controller used by the adaptive execution policies."""


class Controller:
    """Contention-aware latency prediction with hysteresis.

    ``costs`` are the idle per-frame latencies of the ladder levels, from the most accurate (level
    0) to the cheapest. After every frame the controller steps down one level when the measured
    latency exceeds ``down * D``; it steps back up when the latency predicted for the next more
    accurate level stays below ``up * D`` for ``patience`` consecutive frames.
    """

    def __init__(self, costs, D=0.100, down=0.9, up=0.75, patience=5):
        self.costs, self.D, self.down, self.up, self.pat = costs, D, down, up, patience
        self.level, self.ok, self.ew = 0, 0, None

    def update(self, lat):
        self.ew = lat if self.ew is None else 0.5 * self.ew + 0.5 * lat
        if lat > self.down * self.D and self.level < len(self.costs) - 1:
            self.level += 1; self.ok = 0; self.ew = self.ew * self.costs[self.level] / self.costs[self.level - 1]
            return
        if self.level > 0:
            pred = self.ew * self.costs[self.level - 1] / self.costs[self.level]
            self.ok = self.ok + 1 if pred < self.up * self.D else 0
            if self.ok >= self.pat:
                self.level -= 1; self.ok = 0; self.ew = pred
