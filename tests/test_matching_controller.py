import numpy as np
import pytest

from jade.controller import Controller
from jade.matching import iou_matrix, match


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], float)
    iou = iou_matrix(a, b)[0]
    assert iou[0] == pytest.approx(1.0, abs=1e-6)
    assert iou[1] == 0
    assert iou[2] == pytest.approx(50 / 150, abs=1e-6)


def test_greedy_matching_with_duplicates_and_ignore_regions():
    gt = np.array([[0, 0, 10, 20]], float)
    ign = np.array([[100, 100, 120, 140]], float)
    det = np.array([[0, 0, 10, 20], [1, 0, 11, 20], [100, 100, 120, 140], [50, 50, 60, 70]], float)
    gm, giou, gidx, st = match(det, np.array([0.6, 0.9, 0.8, 0.7]), gt, ign)
    assert gm.tolist() == [True] and gidx[0] == 1
    assert st.tolist() == [-1, 1, -1, 0]


def test_iou_threshold():
    gt = np.array([[0, 0, 10, 10]], float)
    gm, _, _, st = match(np.array([[6, 0, 16, 10]], float), np.array([0.9]), gt, np.zeros((0, 4)))
    assert not gm[0] and st[0] == 0


def test_controller_steps_down_and_recovers():
    ctl = Controller([0.06, 0.03, 0.01], D=0.1)
    ctl.update(0.095)
    assert ctl.level == 1
    for _ in range(4):
        ctl.update(0.02)
        assert ctl.level == 1
    ctl.update(0.02)
    assert ctl.level == 0


def test_controller_stays_at_the_cheapest_level():
    ctl = Controller([0.06, 0.03], D=0.1)
    for _ in range(5):
        ctl.update(0.2)
    assert ctl.level == 1
