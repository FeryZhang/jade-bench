import doctest

import numpy as np
import pytest

import jade
from jade.metrics import average_precision, bootstrap, deadline_sweep, decompose, outcomes


def test_package_docstring_example():
    assert doctest.testmod(jade).failed == 0


def test_four_outcomes_partition_the_log():
    rng = np.random.default_rng(0)
    c = rng.random(2000) < 0.6
    lat = rng.gamma(4.0, 25.0, 2000)
    d = decompose(c, lat, 100)
    assert d.CT + d.CL + d.WT + d.WL == pytest.approx(1.0)
    labels = outcomes(c, lat, 100)
    for k in jade.OUTCOMES:
        assert (labels == k).mean() == pytest.approx(getattr(d, k))
    assert d.TCR == pytest.approx(np.mean(c & (lat <= 100)))


def test_independent_failures_have_unit_lift_and_zero_gap():
    rng = np.random.default_rng(1)
    n = 200_000
    c = rng.random(n) < 0.55
    lat = np.where(rng.random(n) < 0.3, 150.0, 50.0)
    d = decompose(c, lat, 100)
    assert d.lift == pytest.approx(1.0, abs=0.03)
    assert d.gap == pytest.approx(0.0, abs=0.005)
    assert d.TCR == pytest.approx(d.independent_tcr, abs=0.005)


def test_fully_coupled_failures():
    d = decompose([1, 1, 1, 0, 0], [10, 20, 30, 200, 300], 100)
    assert (d.E, d.L, d.O) == pytest.approx((0.4, 0.4, 0.4))
    assert d.J == pytest.approx(1.0)
    assert d.lift == pytest.approx(1 / 0.4)
    assert d.gap == pytest.approx(0.4 - 0.16)
    assert d.p_late_given_wrong == pytest.approx(1.0) and d.p_late_given_correct == 0


def test_disjoint_failures():
    d = decompose([0, 1, 1, 1], [10, 200, 10, 10], 100)
    assert d.O == 0 and d.lift == 0 and d.J == 0
    assert d.TCR == pytest.approx(1 - d.E - d.L)


def test_lift_is_undefined_without_timeouts():
    d = decompose([1, 0, 1], [1, 2, 3], 100)
    assert d.L == 0 and np.isnan(d.lift)
    assert d.TCR == pytest.approx(2 / 3)


def test_deadline_sweep_matches_pointwise_decomposition():
    rng = np.random.default_rng(2)
    c = rng.random(500) < 0.5
    lat = rng.uniform(5, 300, 500)
    grid = np.arange(10, 401, 5.0)
    sw = deadline_sweep(c, lat, grid)
    for D, row in zip(grid[::7], sw.iloc[::7].itertuples()):
        d = decompose(c, lat, D)
        assert (row.L, row.O, row.TCR) == pytest.approx((d.L, d.O, d.TCR))
    assert np.all(np.diff(sw.TCR) >= -1e-12)
    assert sw.TCR.iloc[-1] == pytest.approx(c.mean())


def test_cluster_bootstrap():
    rng = np.random.default_rng(3)
    frames = np.repeat(np.arange(300), 3)
    lat = np.repeat(rng.choice([50.0, 150.0], 300, p=[0.6, 0.4]), 3)
    c = rng.random(900) < 0.6
    ci = bootstrap(c, lat, 100, cluster=frames, n_boot=500, seed=0)
    d = decompose(c, lat, 100)
    for k in ("E", "L", "TCR", "lift"):
        assert ci.loc[k, "lo"] <= getattr(d, k) <= ci.loc[k, "hi"]
    iid = bootstrap(c, lat, 100, n_boot=500, seed=0)
    assert ci.loc["L", "hi"] - ci.loc["L", "lo"] > iid.loc["L", "hi"] - iid.loc["L", "lo"]


def test_average_precision():
    assert average_precision([0.9, 0.8], [1, 1], 2) == pytest.approx(1.0)
    assert average_precision([0.9, 0.8], [1, 1], 4) == pytest.approx(51 / 101)
    assert average_precision([0.9, 0.8], [0, 1], 1) == pytest.approx(0.5)


def test_input_validation_and_string_booleans():
    assert decompose(["True", "False", "true"], [10, 20, 200], 100).E == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        decompose([1, 0], [10.0], 100)
    with pytest.raises(ValueError):
        decompose([1], [np.nan], 100)
    with pytest.raises(ValueError):
        decompose([], [], 100)


def test_human_readable_report():
    text = str(decompose([1, 0, 1, 1], [40, 120, 130, 60], 100))
    assert "TCR" in text and "0.500" in text
