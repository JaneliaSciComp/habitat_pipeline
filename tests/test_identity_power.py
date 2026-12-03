"""Mock-data tests for analysis/identity_power/identity_power.py."""

import warnings

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score

from analysis.identity_power import identity_power as ip


def _cells(rng, n_ev=60, n_cells=8, effect=0.0):
    y = np.r_[np.zeros(n_ev // 2), np.ones(n_ev - n_ev // 2)].astype(int)
    rng.shuffle(y)
    X = rng.poisson(5.0, (n_ev, n_cells, 6)).astype(float)
    X[:, :, 2:] += effect * y[:, None, None]
    return X, y


def test_vectorised_lda_matches_sklearn_on_true_labels():
    rng = np.random.default_rng(0)
    X, y = _cells(rng, effect=2.0)
    Xs = ip._standardise(X)
    folds = ip.folds_for(y)
    ours = ip.lda_balanced_accuracy(Xs, y[None], folds)[0]
    for c in range(X.shape[1]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = cross_val_score(LinearDiscriminantAnalysis(), Xs[:, c], y, cv=folds,
                                  scoring="balanced_accuracy").mean()
        assert ours[c] == pytest.approx(ref, abs=1e-6)


def test_masked_lda_matches_sklearn_with_each_rows_own_folds():
    rng = np.random.default_rng(5)
    X, y = _cells(rng, n_ev=47, effect=1.5)
    Xs = ip._standardise(X)
    Y = np.array([y, rng.permutation(y), rng.permutation(y)])
    fids = ip.fold_ids(Y)
    for metric in ("accuracy", "balanced_accuracy"):
        ours = ip.lda_cv_scores(Xs, Y, fids, metric)
        for p in range(len(Y)):
            folds = ip.folds_for(Y[p])                    # what sklearn sees for this label vector
            for c in range(X.shape[1]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ref = cross_val_score(LinearDiscriminantAnalysis(), Xs[:, c], Y[p], cv=folds,
                                          scoring=metric).mean()
                assert ours[p, c] == pytest.approx(ref, abs=1e-6)


def test_permutation_p_is_calibrated_and_detects_signal():
    rng = np.random.default_rng(1)
    X, y = _cells(rng, n_cells=60, effect=0.0)
    p0 = ip.cell_test(X, y, n_perm=200, n_refine=200)["p"]
    assert 0.35 < p0.mean() < 0.65
    assert np.mean(p0 < 0.05) < 0.15
    X1, y1 = _cells(rng, n_cells=10, effect=3.0)
    p1 = ip.cell_test(X1, y1, n_perm=200, n_refine=2000)["p"]
    assert np.all(p1 < 0.01)


def test_bh():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.6])
    assert ip.bh(p, 0.05).tolist() == [True, True, False, False, False]
    assert not ip.bh(np.full(10, 0.5)).any()


def test_window_rates_and_sliding():
    edges = np.round(np.arange(-3, 4.0001, 0.05), 10)
    counts = np.ones((2, 3, len(edges) - 1))
    r = ip.window_rates(counts, edges, -1.0, 2.0, 0.5)
    assert r.shape == (2, 3, 6) and np.allclose(r, 20.0)            # 1 spike per 50 ms = 20 Hz
    c, s = ip.sliding_rates(counts, edges, 0.25)
    assert np.allclose(s, 20.0) and np.isclose(c[0], -3 + 0.125)


def test_coding_direction_separates_after_onset_only():
    rng = np.random.default_rng(2)
    n_ev, n_cells, n_t = 80, 40, 30
    y = np.repeat([0, 1], n_ev // 2)
    traj = rng.normal(5, 1, (n_ev, n_cells, n_t))
    tuning = rng.normal(0, 1, n_cells)
    traj[:, :, 15:] += 0.8 * np.outer(2 * y - 1, tuning)[:, :, None]   # identity signal after "onset"
    resp = traj[:, :, 15:25].mean(2)
    proj = ip.coding_direction_projection(resp, traj, y, n_repeats=3)
    sep = ip.separation(proj, y)
    assert sep[20] > 3 and abs(sep[:10].mean()) < 1
    null = ip.projection_null(resp, traj, y, n_shuffles=20, n_repeats=1)
    assert np.abs(null[:, 20]).max() < sep[20]


def test_no_leakage_under_shuffled_labels():
    rng = np.random.default_rng(3)
    traj = rng.normal(5, 1, (60, 50, 10))
    y = np.repeat([0, 1], 30)
    resp = traj.mean(2)
    sep = ip.separation(ip.coding_direction_projection(resp, traj, y, n_repeats=5), y)
    null = ip.projection_null(resp, traj, y, n_shuffles=40, n_repeats=1)
    z = (sep - null.mean(0)) / null.std(0)
    assert np.abs(z).max() < 3.5          # true labels on noise look like shuffled labels
    assert sep.mean() < 2 * null.std(0).mean()   # held-out projection is not biased upward


def test_subsample_and_cp():
    rng = np.random.default_rng(4)
    y = np.repeat(["a", "b"], [30, 20])
    idx = ip.subsample(y, {"a": 10, "b": 5}, rng)
    assert (y[idx] == "a").sum() == 10 and (y[idx] == "b").sum() == 5
    assert ip.clopper_pearson_upper(0, 389) == pytest.approx(0.0094, abs=0.0005)
