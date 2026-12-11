"""Joint accuracy-deadline metrics (JADE protocol v1.0).

An *event* is one unit of required perception output, e.g. one annotated pedestrian in one frame
or one reference conflict of a warning task. Each event carries a binary quality verdict
(``correct``) and a response time (``latency``; milliseconds by convention). Against a deadline
``D`` every event falls into exactly one of four outcomes::

    CT  correct and timely    P = TCR = 1 - E - L + O
    CL  correct but late      P = L - O
    WT  wrong but timely      P = E - O
    WL  wrong and late        P = O

with error rate ``E = P(wrong)``, timeout rate ``L = P(latency > D)`` and overlap
``O = P(wrong and late)``. The coupling of the two failure modes is summarised by the overlap
ratio ``J = O / (E + L - O)``, the lift ``lambda = O / (E * L)`` (1 under independence) and the
independence gap ``TCR - (1 - E)(1 - L) = O - E * L``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OUTCOMES = ("CT", "CL", "WT", "WL")
OUTCOME_NAMES = {"CT": "correct & timely", "CL": "correct but late",
                 "WT": "wrong but timely", "WL": "wrong & late"}
_NAN = float("nan")
_TRUE = {"true", "1", "1.0", "t", "yes", "y"}


def _as_bool(x) -> np.ndarray:
    a = np.asarray(x).ravel()
    if a.dtype.kind in "OUST":
        return np.array([str(v).strip().lower() in _TRUE for v in a], dtype=bool)
    return a.astype(bool)


def _events(correct, latency):
    c = _as_bool(correct)
    lat = np.asarray(latency, dtype=float).ravel()
    if c.shape != lat.shape:
        raise ValueError(f"'correct' has {c.size} entries but 'latency' has {lat.size}")
    if c.size == 0:
        raise ValueError("the event log is empty")
    if not np.isfinite(lat).all():
        raise ValueError("every event needs a finite latency")
    return c, lat


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else _NAN


@dataclass(frozen=True)
class Decomposition:
    """Four-outcome decomposition of one event log at one deadline.

    ``E``, ``L`` and ``O`` are the primitive rates; every other metric derives from them.
    """

    n: int
    deadline: float
    E: float
    L: float
    O: float

    @property
    def TCR(self) -> float:
        """Timely-correct rate P(correct and latency <= D) = 1 - E - L + O."""
        return 1 - self.E - self.L + self.O

    @property
    def CT(self) -> float:
        return self.TCR

    @property
    def CL(self) -> float:
        return self.L - self.O

    @property
    def WT(self) -> float:
        return self.E - self.O

    @property
    def WL(self) -> float:
        return self.O

    @property
    def J(self) -> float:
        """Overlap ratio: the share of failed events that fail on both dimensions."""
        return _ratio(self.O, self.E + self.L - self.O)

    @property
    def lift(self) -> float:
        """Coupling lift O / (E L): 1 under independence, > 1 when failures co-occur."""
        return _ratio(self.O, self.E * self.L)

    @property
    def independent_tcr(self) -> float:
        """TCR implied by a separately reported recall and deadline-hit rate."""
        return (1 - self.E) * (1 - self.L)

    @property
    def gap(self) -> float:
        """Independence gap TCR - (1 - E)(1 - L), equal to O - E L."""
        return self.TCR - (1 - self.E) * (1 - self.L)

    @property
    def p_late_given_wrong(self) -> float:
        return _ratio(self.O, self.E)

    @property
    def p_late_given_correct(self) -> float:
        return _ratio(self.L - self.O, 1 - self.E)

    def as_dict(self) -> dict:
        return dict(n=self.n, D=self.deadline, E=self.E, L=self.L, O=self.O, TCR=self.TCR,
                    CT=self.CT, CL=self.CL, WT=self.WT, WL=self.WL, J=self.J, lift=self.lift,
                    gap=self.gap, indep=self.independent_tcr, pLW=self.p_late_given_wrong,
                    pLC=self.p_late_given_correct)

    def __str__(self) -> str:
        return format_decomposition(self)


def decompose(correct, latency, deadline: float = 100.0) -> Decomposition:
    """Decompose an event log into the four JADE outcomes at ``deadline``."""
    c, lat = _events(correct, latency)
    wrong, late = ~c, lat > deadline
    return Decomposition(n=int(c.size), deadline=float(deadline), E=float(wrong.mean()),
                         L=float(late.mean()), O=float((wrong & late).mean()))


def outcomes(correct, latency, deadline: float = 100.0) -> np.ndarray:
    """Per-event outcome labels: 'CT', 'CL', 'WT' or 'WL'."""
    c, lat = _events(correct, latency)
    late = lat > deadline
    return np.where(c, np.where(late, "CL", "CT"), np.where(late, "WL", "WT"))


def deadline_sweep(correct, latency, deadlines=None) -> pd.DataFrame:
    """E, L, O, TCR and lift on a grid of deadlines (default 10-400 in steps of 5), O(n log n)."""
    c, lat = _events(correct, latency)
    D = np.arange(10, 401, 5.0) if deadlines is None else np.asarray(deadlines, dtype=float)
    wrong = ~c
    n = lat.size
    lat_all, lat_wrong = np.sort(lat), np.sort(lat[wrong])
    L = 1 - np.searchsorted(lat_all, D, side="right") / n
    O = (lat_wrong.size - np.searchsorted(lat_wrong, D, side="right")) / n
    E = float(wrong.mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(E * L > 0, O / (E * L), np.nan)
    return pd.DataFrame({"D": D, "E": E, "L": L, "O": O, "TCR": 1 - E - L + O, "lift": lift})


def bootstrap(correct, latency, deadline: float = 100.0, cluster=None, n_boot: int = 1000,
              level: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Percentile-bootstrap confidence intervals of the JADE metrics.

    Events of one frame share that frame's latency, so pass the frame index as ``cluster``: whole
    clusters are then resampled with replacement. Returns a frame indexed by metric with the
    columns ``estimate``, ``lo`` and ``hi``.
    """
    c, lat = _events(correct, latency)
    wrong, late = ~c, lat > deadline
    if cluster is None:
        key = np.arange(c.size)
    else:
        key = np.unique(np.asarray(cluster).ravel(), return_inverse=True)[1].ravel()
        if key.size != c.size:
            raise ValueError("'cluster' needs one entry per event")
    k = int(key.max()) + 1
    n = np.bincount(key, minlength=k).astype(float)
    nw = np.bincount(key, weights=wrong.astype(float), minlength=k)
    nl = np.bincount(key, weights=late.astype(float), minlength=k)
    no = np.bincount(key, weights=(wrong & late).astype(float), minlength=k)
    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_boot, 4_000_000 // k))
    parts = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, k, size=(min(chunk, n_boot - start), k))
        tot = n[idx].sum(1)
        parts.append(np.stack([nw[idx].sum(1) / tot, nl[idx].sum(1) / tot, no[idx].sum(1) / tot], 1))
    E, L, O = np.concatenate(parts).T
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = {"E": E, "L": L, "O": O, "CT": 1 - E - L + O, "CL": L - O, "WT": E - O, "WL": O,
                "TCR": 1 - E - L + O, "J": O / (E + L - O), "lift": O / (E * L), "gap": O - E * L}
    point = decompose(c, lat, deadline).as_dict()
    a = (1 - level) / 2
    rows = []
    for name, v in boot.items():
        v = v[np.isfinite(v)]
        lo, hi = np.quantile(v, [a, 1 - a]) if v.size else (_NAN, _NAN)
        rows.append((name, point[name], float(lo), float(hi)))
    return pd.DataFrame(rows, columns=["metric", "estimate", "lo", "hi"]).set_index("metric")


def average_precision(scores, status, n_gt: int) -> float:
    """101-point interpolated average precision of matched detections.

    ``status`` is 1 for a true positive and 0 for a false positive; detections on ignore regions
    are removed beforehand. Detections with equal scores keep their stored order (stable sort, as in
    the COCO evaluation), so the result is identical on every platform and NumPy version.
    """
    s = np.asarray(scores).ravel()
    t = np.asarray(status).ravel()[np.argsort(-s, kind="stable")]
    tp, fp = np.cumsum(t == 1), np.cumsum(t == 0)
    rec = tp / max(int(n_gt), 1)
    prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.searchsorted(mrec, np.linspace(0, 1, 101), side="left")
    return float(mpre[np.clip(idx, 0, len(mpre) - 1)].mean())


def format_decomposition(d: Decomposition, ci: pd.DataFrame | None = None, unit: str = "ms") -> str:
    """Human-readable report of a decomposition, optionally with bootstrap intervals."""
    def v(x):
        return "   n/a" if not np.isfinite(x) else f"{x:6.3f}"

    def c(name):
        if ci is None or name not in ci.index or not np.isfinite(ci.loc[name, "lo"]):
            return ""
        return f"   [{ci.loc[name, 'lo']:.3f}, {ci.loc[name, 'hi']:.3f}]"

    rule = "  " + "-" * 56
    return "\n".join([
        f"JADE decomposition | {d.n:,} events | deadline D = {d.deadline:g} {unit}", rule,
        f"  correct & timely   CT  {v(d.CT)}{c('CT')}   <- TCR",
        f"  correct but late   CL  {v(d.CL)}{c('CL')}",
        f"  wrong but timely   WT  {v(d.WT)}{c('WT')}",
        f"  wrong & late       WL  {v(d.WL)}{c('WL')}", rule,
        f"  error rate         E   {v(d.E)}{c('E')}",
        f"  timeout rate       L   {v(d.L)}{c('L')}",
        f"  overlap ratio      J   {v(d.J)}{c('J')}",
        f"  coupling lift      λ   {v(d.lift)}{c('lift')}   (1 = independent)",
        f"  independence gap   Δ   {d.gap:+6.3f}{c('gap')}"])
