"""Quick checks that need neither the closure nor the reference (pytest, ~10 s)."""
import numpy as np
import pytest

from pinnbench import micro, stats


@pytest.mark.parametrize("vf", [0.30, 0.50])
def test_fft_conductivity_against_rayleigh(vf):
    k, _ = micro.conductivity(vf, 128)
    lo, hi = micro.hashin_shtrikman(vf)
    assert lo <= k <= hi
    # sharp interface: first-order convergence, 0.8 % at N = 128 and vf = 0.5
    assert abs(k / micro.rayleigh(vf) - 1) < 1e-2


def test_cliffs_delta():
    U, p, d = stats.mann_whitney([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
    assert U == 0 and d == -1


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])


def test_history_helpers():
    h = [[3, 1.0], [30, 0.1], [300, 0.01]]
    assert stats.budget_to(h, 0.5) == 30
    assert stats.budget_to(h, 1e-3) is None
    assert np.isnan(stats.best_at(h, 1))
    assert stats.best_at(h, 100) == 0.1
