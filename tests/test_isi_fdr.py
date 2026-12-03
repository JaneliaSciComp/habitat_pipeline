"""Mock-data tests for analysis/unit_stability/isi_fdr.py (Vincent & Economo 2024, Eq. 9)."""

import numpy as np
import pytest

from analysis.unit_stability import isi_fdr as fz


def _violation_rate(x, f_t, tau_e, n):
    """Forward model, Eq. 9 divided by f_t."""
    f_fp, f_tp = x * f_t, (1 - x) * f_t
    frac = 1.0 if np.isinf(n) else (n - 1) / n
    f_v = f_fp * 2 * tau_e * f_tp + 0.5 * frac * f_fp * 2 * tau_e * f_fp
    return f_v / f_t


@pytest.mark.parametrize("n", [1, 2, 5, np.inf])
@pytest.mark.parametrize("x", [0.0, 0.05, 0.2, 0.45])
def test_inverts_the_forward_model(n, x):
    f_t, tau_e = 6.0, 0.00225
    isi_v = _violation_rate(x, f_t, tau_e, n)
    assert fz.fdr_homogeneous(isi_v, f_t, tau_e, n) == pytest.approx(x, abs=1e-9)


def test_n1_is_hill_and_caps():
    f_t, tau_e = 4.0, 0.002
    # beyond the largest possible ISI_v for N = 1 (x = 0.5): capped at 0.5, and at 1 for N = inf
    big = 10 * _violation_rate(0.5, f_t, tau_e, 1)
    assert fz.fdr_homogeneous(big, f_t, tau_e, 1) == 0.5
    assert fz.fdr_homogeneous(10 * _violation_rate(1.0, f_t, tau_e, np.inf), f_t, tau_e, np.inf) == 1.0


def test_table2_average_and_paper_example():
    # Paper, Results: ISI_v 0.5 % is ~5 % FDR at 20 Hz and ~50 % at 3 Hz (tau 2.5 ms)
    out = fz.fdr_table2([0.005 * 20 * 3600, 0.005 * 3 * 3600], [20 * 3600, 3 * 3600], [3600, 3600])
    assert out["fdr_n1"][0] == pytest.approx(0.05, abs=0.01)
    assert out["fdr"][1] > 0.4
    assert np.allclose(out["fdr"], (out["fdr_n1"] + out["fdr_ninf"]) / 2)


def test_simulated_contamination_is_recovered():
    rng = np.random.default_rng(0)
    T, rate, x = 7200.0, 6.0, 0.15
    tp = np.cumsum(rng.exponential(1 / rate, int(rate * T * 1.2)) + 0.0025)
    tp = tp[tp < T]
    fp = rng.uniform(0, T, int(len(tp) * x / (1 - x)))          # one Poisson contaminant, no refractoriness
    st = np.sort(np.concatenate([tp, fp]))
    n_viol = int(np.sum(np.diff(st) < 0.0025))
    est = fz.fdr_table2(n_viol, len(st), T)
    assert est["fdr_n1"] == pytest.approx(x, abs=0.03)


def test_summary():
    s = fz.summarise(np.r_[np.zeros(50), np.full(50, 0.4), np.nan])
    assert s["n"] == 100 and s["mean"] == pytest.approx(0.2) and s["median"] == pytest.approx(0.2)
