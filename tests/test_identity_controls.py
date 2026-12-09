"""
Tests for analysis/identity_controls/ (partner-identity decoding controls).

Pure-array style, like tests/test_decode_partner_distance.py: the core takes
spike-time arrays, event times and label vectors, so the synthetic sessions
here are plain numpy. Covers

* equivalence with what is published: `event_features` reproduces
  `_lda_decoding._prepare_lda_features` exactly, and the vectorised LDA agrees
  with sklearn's `LinearDiscriminantAnalysis` (also on the published fold
  scheme, rebuilt here by hand);
* recovery of a planted identity signal under every null;
* the **drift guardrail** — the reason the module exists: cells with no
  identity tuning but a slow rate drift, and partners confounded with time.
  Shuffled folds + a free label shuffle call that identity coding; contiguous
  folds + a block label shuffle do not;
* guardrails against swapping a label, an event order or a cell axis;
* the block shuffle reporting when it has no freedom to reject;
* the wrapper, as far as it can be exercised without the data share.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis.identity_controls import identity_controls as ic
from analysis.identity_controls import run_identity_controls as ric
from tests.test_social_spatial_fields import _StubSync, _video_tracking


# ---------------------------------------------------------------------------
# Synthetic sessions
# ---------------------------------------------------------------------------

def _poisson_train(rate_hz, t_end, rng):
    return np.sort(rng.uniform(0.0, t_end, rng.poisson(rate_hz * t_end)))


def _planted_session(seed=0, n_events=100, n_cells=20, t_end=6000.0,
                     extra_hz=8.0, p_a=0.55):
    """Half the cells (the first half) fire more for class A after onset.

    Labels are independent of time, so every null in the module is valid here
    and every one of them should detect the effect.
    """
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(30.0, t_end - 30.0, n_events))
    labels = np.where(rng.random(n_events) < p_a, 'ratA', 'ratB')
    spikes = []
    for c in range(n_cells):
        train = _poisson_train(rng.uniform(3.0, 8.0), t_end, rng)
        if c < n_cells // 2:
            extra = [te + rng.uniform(0.0, 2.0, rng.poisson(extra_hz * 2.0))
                     for te in t[labels == 'ratA']]
            train = np.sort(np.concatenate([train] + extra))
        spikes.append(train)
    return spikes, t, labels


def _drift_session(seed=0, n_events=120, n_cells=30, t_end=7200.0):
    """No identity tuning at all; slow monotonic rate drift; partners confounded with time.

    Class A is met mostly early (P = 0.9 at the start, 0.1 at the end) and each
    cell's rate changes by +-40-80 % across the session.
    """
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(30.0, t_end - 30.0, n_events))
    labels = np.where(rng.random(n_events) < 0.9 - 0.8 * (t / t_end), 'ratA', 'ratB')
    spikes = []
    for _ in range(n_cells):
        base = rng.uniform(4.0, 12.0)
        slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 0.8)
        r_max = base * (1.0 + abs(slope))
        cand = np.sort(rng.uniform(0.0, t_end, rng.poisson(r_max * t_end)))
        rate = base * (1.0 + slope * (2.0 * cand / t_end - 1.0))
        spikes.append(cand[rng.random(cand.size) < rate / r_max])
    return spikes, t, labels


def _shuffled_stratified_folds(labels, n_splits=5, seed=1):
    """Shuffled, class-stratified fold ids - the published scheme, built by hand.

    Lives in the tests on purpose: the module itself offers only
    time-contiguous folds.
    """
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=int)
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        folds[idx] = np.arange(idx.size) % n_splits
    return folds


# ---------------------------------------------------------------------------
# 1. Features
# ---------------------------------------------------------------------------

class TestEventFeatures:
    @pytest.mark.parametrize('time_window, bin_size', [((-1.0, 2.0), 0.5),
                                                       ((-0.5, 1.0), 0.1)])
    def test_matches_published_features(self, time_window, bin_size):
        """The features ARE the published ones (same edges, inclusion, scaling)."""
        from analysis.event_decoding._lda_decoding import _prepare_lda_features

        rng = np.random.default_rng(0)
        spikes = [_poisson_train(r, 4000.0, rng) for r in (0.3, 2.0, 8.0, 25.0)]
        events = np.sort(rng.uniform(10.0, 3990.0, 112))
        X = ic.event_features(spikes, events, time_window, bin_size)
        for i, train in enumerate(spikes):
            ref = _prepare_lda_features(train, events, time_window, bin_size)
            assert X[:, i, :].shape == ref.shape
            assert np.allclose(X[:, i, :], ref)

    def test_rates_are_hz_and_axes_are_events_cells_bins(self):
        # 10 Hz regular train, offset so no spike sits on a bin edge.
        train = np.arange(0.05, 100.0, 0.1)
        silent = np.array([])
        events = np.array([10.0, 20.0, 30.0, 40.0])
        X = ic.event_features([train, silent, train], events, standardize=False)
        assert X.shape == (4, 3, 6)
        assert np.allclose(X[:, 0, :], 10.0)
        assert np.allclose(X[:, 1, :], 0.0)

    def test_unsorted_spikes_are_sorted_first(self):
        rng = np.random.default_rng(1)
        train = _poisson_train(5.0, 500.0, rng)
        events = np.sort(rng.uniform(5.0, 495.0, 30))
        a = ic.event_features([train], events, standardize=False)
        b = ic.event_features([rng.permutation(train)], events, standardize=False)
        assert np.array_equal(a, b)

    def test_standardize_is_zscore_with_zero_variance_mapped_to_zero(self):
        rng = np.random.default_rng(2)
        feats = rng.normal(5.0, 2.0, (40, 3, 4))
        feats[:, 1, 2] = 0.1                    # constant, inexact mean
        Z = ic.standardize_features(feats)
        assert np.all(Z[:, 1, 2] == 0.0)
        keep = np.ones((3, 4), dtype=bool)
        keep[1, 2] = False
        assert np.allclose(Z.mean(axis=0)[keep], 0.0)
        assert np.allclose(Z.std(axis=0)[keep], 1.0)

    def test_baseline_removes_an_additive_per_event_offset_exactly(self):
        """An offset that is constant over an event vanishes; without the
        baseline it is still there."""
        rng = np.random.default_rng(3)
        events = 20.0 + 10.0 * np.arange(25)             # windows never overlap
        base = _poisson_train(6.0, 300.0, rng)
        offsets_hz = 2.0 * rng.integers(1, 6, size=events.size)   # 2..10 Hz, per event
        extra = []
        for te, r in zip(events, offsets_hz):
            # regular train over [te-2, te+2): exactly r Hz in every 0.5 s bin
            # and in the 1 s baseline window.
            extra.append(te - 2.0 + (np.arange(int(4 * r)) + 0.5) / r)
        shifted = np.sort(np.concatenate([base] + extra))

        kw = dict(baseline_window=(-2.0, -1.0), standardize=False)
        assert np.allclose(ic.event_features([shifted], events, **kw),
                           ic.event_features([base], events, **kw))
        raw_diff = (ic.event_features([shifted], events, standardize=False)
                    - ic.event_features([base], events, standardize=False))
        assert np.allclose(raw_diff, offsets_hz[:, None, None])


# ---------------------------------------------------------------------------
# 2. Folds
# ---------------------------------------------------------------------------

class TestTimeBlockFolds:
    def test_folds_are_contiguous_in_time_and_near_equal(self):
        rng = np.random.default_rng(0)
        t = rng.uniform(0.0, 5000.0, 113)                 # unsorted on purpose
        folds = ic.time_block_folds(t, 5)
        in_time_order = folds[np.argsort(t)]
        assert np.all(np.diff(in_time_order) >= 0)        # never goes back to an earlier fold
        sizes = np.bincount(folds)
        assert sizes.size == 5 and sizes.max() - sizes.min() <= 1
        # every test fold is one unbroken stretch of time
        for f in range(5):
            others = t[folds != f]
            lo, hi = t[folds == f].min(), t[folds == f].max()
            assert not np.any((others > lo) & (others < hi))

    def test_returned_in_original_event_order(self):
        rng = np.random.default_rng(1)
        t = rng.uniform(0.0, 100.0, 40)
        order = rng.permutation(40)
        assert np.array_equal(ic.time_block_folds(t[order], 4),
                              ic.time_block_folds(t, 4)[order])

    def test_rejects_too_few_events(self):
        with pytest.raises(ValueError):
            ic.time_block_folds(np.arange(3.0), 5)
        with pytest.raises(ValueError):
            ic.time_block_folds(np.arange(10.0), 1)


# ---------------------------------------------------------------------------
# 3-5. Vectorised LDA
# ---------------------------------------------------------------------------

def _gaussian_classes(rng, n, n_units, p, priors, shift=5.0):
    """Correlated Gaussian features with class-specific means, per unit."""
    k = len(priors)
    means = rng.normal(0.0, 0.8, (n_units, k, p))
    mix = rng.normal(0.0, 1.0, (n_units, p, p))

    def draw(n_draw):
        y = rng.choice(k, size=n_draw, p=priors)
        noise = np.einsum('nup,upq->nuq', rng.normal(0.0, 1.0, (n_draw, n_units, p)), mix)
        return noise + means[:, y].transpose(1, 0, 2) + shift, y

    return draw


class TestVectorisedLDA:
    @pytest.mark.parametrize('priors', [[0.65, 0.35], [0.5, 0.3, 0.2]])
    def test_agrees_with_sklearn_lda(self, priors):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        rng = np.random.default_rng(0)
        draw = _gaussian_classes(rng, 120, n_units=3, p=6, priors=priors)
        X_train, y_train = draw(120)
        X_test, _ = draw(2000)
        pred = ic._lda_fit_predict(X_train, y_train, X_test, len(priors))
        assert pred.shape == (3, 2000)
        for u in range(3):
            ref = LinearDiscriminantAnalysis().fit(X_train[:, u], y_train).predict(X_test[:, u])
            assert np.mean(pred[u] == ref) >= 0.99

    def test_absent_training_class_is_never_predicted(self):
        rng = np.random.default_rng(1)
        X_train = rng.normal(0.0, 1.0, (40, 2, 4))
        y_train = rng.integers(0, 2, 40)                   # class 2 never seen
        X_test = rng.normal(0.0, 3.0, (200, 2, 4))
        pred = ic._lda_fit_predict(X_train, y_train, X_test, n_classes=3)
        assert set(np.unique(pred)) <= {0, 1}

    def test_oof_predictions_match_sklearn_on_the_published_fold_scheme(self):
        """Same features + same folds => same per-event predictions as the
        published per-cell decode. Only the folds and the null differ."""
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        spikes, t, labels = _planted_session(seed=4, n_cells=6)
        X = ic.event_features(spikes, t)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        folds = np.empty(t.size, dtype=int)
        for f, (_, test) in enumerate(cv.split(X[:, 0], labels)):
            folds[test] = f
        pred = ic.lda_oof_predictions(X, labels, folds)
        classes = np.unique(labels)
        for c in range(X.shape[1]):
            ref = cross_val_predict(LinearDiscriminantAnalysis(), X[:, c], labels, cv=cv)
            assert np.mean(classes[pred[c]] == ref) >= 0.99

    def test_balanced_accuracy_is_mean_recall_pooled_over_events(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        pred = np.array([[0, 0, 0, 1, 1, 0],          # recalls 3/4 and 1/2
                         [0, 0, 0, 0, 0, 0]])         # majority guess
        assert np.allclose(ic.balanced_accuracy(pred, y, 2), [0.625, 0.5])

    def test_silent_cell_scores_chance_instead_of_failing(self):
        rng = np.random.default_rng(2)
        X = rng.normal(0.0, 1.0, (60, 2, 6))
        X[:, 1, :] = 0.0
        labels = np.where(rng.random(60) < 0.6, 'a', 'b')
        scores = ic.per_cell_scores(X, labels, ic.time_block_folds(np.arange(60.0), 5))
        assert scores[1] == pytest.approx(0.5)

    def test_non_finite_features_are_refused(self):
        X = np.zeros((20, 1, 3))
        X[3, 0, 1] = np.nan
        with pytest.raises(ValueError, match='non-finite'):
            ic.per_cell_scores(X, np.arange(20) % 2, np.arange(20) % 4)


# ---------------------------------------------------------------------------
# 6. Permutations
# ---------------------------------------------------------------------------

class TestLabelPermutations:
    def test_block_permutations_keep_every_blocks_class_counts(self):
        rng = np.random.default_rng(0)
        t = rng.uniform(0.0, 5400.0, 90)                  # unsorted
        labels = np.where(rng.random(90) < 0.4, 'ratA', 'ratB')
        perms = ic.block_label_permutations(labels, t, block_s=900.0, n_perm=200, seed=3)
        assert perms.shape == (200, 90)
        block = np.floor((t - t.min()) / 900.0).astype(int)
        for b in np.unique(block):
            observed = np.sum(labels[block == b] == 'ratA')
            assert np.all(np.sum(perms[:, block == b] == 'ratA', axis=1) == observed)
        assert np.any(perms != labels[None, :])           # and it does permute

    def test_one_huge_block_is_a_free_permutation(self):
        rng = np.random.default_rng(1)
        t = rng.uniform(0.0, 5400.0, 60)
        labels = np.where(t < 2700.0, 'ratA', 'ratB')     # fully time-confounded
        huge = ic.block_label_permutations(labels, t, block_s=1e12, n_perm=300, seed=7)
        free = ic.free_label_permutations(labels, 300, seed=7)
        assert np.array_equal(huge, free)
        # labels cross the two halves freely
        early_a = np.sum(free[:, t < 2700.0] == 'ratA', axis=1)
        assert early_a.min() < 20 and early_a.std() > 1.0
        assert np.all(np.sum(free == 'ratA', axis=1) == np.sum(labels == 'ratA'))

    def test_seed_is_threaded_through(self):
        labels = np.array(['a', 'b'] * 10)                # both classes in each block
        t = np.arange(20.0)
        a = ic.block_label_permutations(labels, t, 10.0, 50, seed=5)
        assert np.array_equal(a, ic.block_label_permutations(labels, t, 10.0, 50, seed=5))
        assert not np.array_equal(a, ic.block_label_permutations(labels, t, 10.0, 50, seed=6))

    def test_capacity_counts_distinct_relabellings(self):
        labels = np.array(['a', 'a', 'b', 'b', 'a', 'a', 'a'])
        t = np.array([0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0])
        cap = ic.block_permutation_capacity(labels, t, block_s=50.0)
        assert cap['n_blocks'] == 2 and cap['n_mixed_blocks'] == 1
        assert cap['n_events_in_mixed_blocks'] == 4
        assert cap['log10_n_distinct'] == pytest.approx(np.log10(6.0))   # C(4, 2)


class TestBlockShuffleWithoutFreedom:
    """HZ-STAT-018: a block shuffle whose blocks each hold one class cannot
    reject, and must say so rather than report p = 1 as a finding."""

    @staticmethod
    def _separated(seed=0):
        # A strong, genuine identity signal - but partner A only in the first
        # half-hour and partner B only in the second.
        spikes, t, _ = _planted_session(seed=seed, n_events=80, t_end=3600.0)
        labels = np.where(t < 1800.0, 'ratA', 'ratB')
        rng = np.random.default_rng(seed)
        spikes = [np.sort(np.concatenate(
            [train] + [te + rng.uniform(0.0, 2.0, 16) for te in t[labels == 'ratA']]))
            for train in spikes]
        return spikes, t, labels

    def test_degenerate_blocks_are_flagged_unresolvable(self):
        spikes, t, labels = self._separated()
        assert ic.block_permutation_capacity(labels, t, 900.0)['log10_n_distinct'] == 0.0
        X = ic.event_features(spikes, t)
        perms = ic.block_label_permutations(labels, t, 900.0, 99, seed=0)
        with pytest.warns(RuntimeWarning, match='Unresolvable'):
            res = ic.label_permutation_test(X, labels, ic.time_block_folds(t, 5), perms)
        assert res['resolvable'] is False
        assert res['n_perm_identical_to_observed'] == 99
        assert res['p_floor'] == 1.0 and res['p_population'] == 1.0

    def test_a_shuffle_with_freedom_does_not_raise_the_flag(self):
        spikes, t, labels = _planted_session(seed=0)
        X = ic.event_features(spikes, t)
        perms = ic.block_label_permutations(labels, t, 900.0, 99, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            res = ic.label_permutation_test(X, labels, ic.time_block_folds(t, 5), perms)
        assert res['resolvable'] is True
        assert res['p_floor'] == pytest.approx(1.0 / 100.0)


# ---------------------------------------------------------------------------
# 7. Label-permutation test
# ---------------------------------------------------------------------------

class TestLabelPermutationTest:
    @pytest.mark.parametrize('scheme', ['free', 'block'])
    def test_planted_identity_signal_is_detected(self, scheme):
        spikes, t, labels = _planted_session(seed=0)
        X = ic.event_features(spikes, t)
        perms = (ic.free_label_permutations(labels, 199, seed=0) if scheme == 'free'
                 else ic.block_label_permutations(labels, t, 900.0, 199, seed=0))
        res = ic.label_permutation_test(X, labels, ic.time_block_folds(t, 5), perms)
        assert res['observed_score'] > res['null_ci'][1] + 0.05
        assert res['p_population'] == pytest.approx(1.0 / 200.0)     # the floor, never 0
        assert res['effect'] == pytest.approx(res['observed_score'] - res['null_mean'])
        assert res['z'] > 5.0
        assert res['n_cells_above_null95'] >= 8                      # 10 planted cells
        assert res['p_n_cells_above'] <= 0.01

    def test_result_dict_shape(self):
        spikes, t, labels = _planted_session(seed=1, n_cells=8)
        X = ic.event_features(spikes, t)
        perms = ic.free_label_permutations(labels, 40, seed=0)
        res = ic.label_permutation_test(X, labels, ic.time_block_folds(t, 5), perms)
        for key in ('observed_per_cell', 'observed_score', 'null_scores', 'null_mean',
                    'null_sd', 'null_ci', 'effect', 'z', 'p_population', 'p_per_cell',
                    'null_per_cell', 'n_cells_above_null95', 'null_n_cells_above_null95',
                    'p_n_cells_above', 'n_perm', 'n_events', 'n_cells', 'class_counts'):
            assert key in res, key
        assert res['observed_per_cell'].shape == (8,)
        assert res['null_scores'].shape == (40,)
        assert res['null_per_cell'].shape == (40, 8)
        assert res['p_per_cell'].shape == (8,)
        assert res['null_n_cells_above_null95'].shape == (40,)
        assert np.allclose(res['null_scores'], res['null_per_cell'].mean(axis=1))
        assert res['observed_score'] == pytest.approx(res['observed_per_cell'].mean())
        assert res['class_counts'] == {'ratA': int(np.sum(labels == 'ratA')),
                                       'ratB': int(np.sum(labels == 'ratB'))}
        assert np.all(res['p_per_cell'] >= 1.0 / 41.0)               # add-one, never 0
        slim = ic.label_permutation_test(X, labels, ic.time_block_folds(t, 5), perms,
                                         keep_null_per_cell=False)
        assert 'null_per_cell' not in slim
        assert slim['p_population'] == res['p_population']

    def test_no_signal_is_not_rejected(self):
        rng = np.random.default_rng(5)
        spikes = [_poisson_train(6.0, 6000.0, rng) for _ in range(20)]
        t = np.sort(rng.uniform(30.0, 5970.0, 100))
        labels = np.where(rng.random(100) < 0.5, 'ratA', 'ratB')
        X = ic.event_features(spikes, t)
        res = ic.label_permutation_test(
            X, labels, ic.time_block_folds(t, 5),
            ic.block_label_permutations(labels, t, 900.0, 199, seed=0))
        assert res['p_population'] > 0.05
        assert abs(res['observed_score'] - 0.5) < 0.05

    def test_rejects_permutations_that_are_not_rearrangements(self):
        X = np.random.default_rng(0).normal(size=(20, 2, 3))
        labels = np.array(['a'] * 12 + ['b'] * 8)
        folds = np.arange(20) % 4
        with pytest.raises(ValueError, match='rearrangement'):
            ic.label_permutation_test(X, labels, folds, np.array([['a'] * 20]))
        with pytest.raises(ValueError, match='not in `labels`'):
            ic.label_permutation_test(X, labels, folds, np.array([['c'] * 20]))
        with pytest.raises(ValueError):
            ic.label_permutation_test(X, labels, folds, labels[None, :10])


# ---------------------------------------------------------------------------
# Domain guardrails
# ---------------------------------------------------------------------------

class TestDriftGuardrail:
    """The reason this module exists.

    Cells carry NO identity tuning, only a slow rate drift, and the two
    partners are met at different times. The published scheme (shuffled
    stratified folds + free label shuffle) reports identity coding; the
    controls (contiguous folds + block label shuffle) do not. If someone swaps
    the block shuffle for a free one, or the block index for something that
    does not follow time, the second half of this test fails.
    """

    def test_drift_is_called_identity_by_the_naive_scheme_and_not_by_the_controls(self):
        spikes, t, labels = _drift_session(seed=0)
        # the confound is really there: A early, B late
        assert np.mean(t[labels == 'ratA']) < np.mean(t[labels == 'ratB']) - 1500.0
        X = ic.event_features(spikes, t)

        naive = ic.label_permutation_test(
            X, labels, _shuffled_stratified_folds(labels, 5, seed=1),
            ic.free_label_permutations(labels, 199, seed=1))
        assert naive['observed_score'] > 0.58             # "decodes" the partner
        assert naive['effect'] > 0.08
        assert naive['p_population'] <= 0.01              # spuriously significant

        with warnings.catch_warnings():
            warnings.simplefilter('error')                # the block shuffle has freedom
            control = ic.label_permutation_test(
                X, labels, ic.time_block_folds(t, 5),
                ic.block_label_permutations(labels, t, 900.0, 199, seed=1))
        assert control['resolvable']
        assert control['p_population'] > 0.05             # does not reject
        assert abs(control['effect']) < 0.04
        # The null absorbed the drift: it sits well above chance, where the
        # free-shuffle null sat at chance.
        assert control['null_mean'] > 0.56
        assert abs(naive['null_mean'] - 0.5) < 0.02

    def test_contiguous_folds_alone_do_not_remove_the_confound(self):
        """Documents why the block shuffle is needed: with contiguous folds but
        a free shuffle, drift is still called identity."""
        spikes, t, labels = _drift_session(seed=0)
        X = ic.event_features(spikes, t)
        res = ic.label_permutation_test(
            X, labels, ic.time_block_folds(t, 5),
            ic.free_label_permutations(labels, 199, seed=1))
        assert res['p_population'] <= 0.01

    @pytest.mark.slow
    def test_false_positive_rates_under_drift(self):
        """First 40 of the 200 sessions behind the calibration quoted in the
        module's "Statistical notes" (seeds 1000-1199, 199 permutations, the
        permutation seed equal to the session seed).

        The block shuffle is not exact under drift: what drifts *within* a
        block is still attributed to identity, so its rejection rate sits a
        little above alpha (9.0 % of 200 at 900 s blocks). The bounds here are
        loose on purpose - they catch the control degrading towards the naive
        scheme, not a shift of a few percent.
        """
        seeds = range(1000, 1040)
        rejected = {'naive': 0, 'control': 0, 'control_baseline': 0}
        for seed in seeds:
            spikes, t, labels = _drift_session(seed=seed)
            X = ic.event_features(spikes, t)
            folds = ic.time_block_folds(t, 5)
            blocks = ic.block_label_permutations(labels, t, 900.0, 199, seed=seed)
            tests = {
                'naive': (X, _shuffled_stratified_folds(labels, 5, seed=1),
                          ic.free_label_permutations(labels, 199, seed=seed)),
                'control': (X, folds, blocks),
                'control_baseline': (
                    ic.event_features(spikes, t, baseline_window=(-2.0, -1.0)), folds, blocks),
            }
            for name, (feats, fold_ids, perms) in tests.items():
                res = ic.label_permutation_test(feats, labels, fold_ids, perms,
                                                keep_null_per_cell=False)
                rejected[name] += int(res['p_population'] < 0.05)
        assert rejected['naive'] >= 38, rejected
        assert rejected['control'] <= 8, rejected              # 20 %; nominal is 2 of 40
        assert rejected['control_baseline'] <= 6, rejected


class TestIdentityAndOrderGuardrails:
    def test_swapping_the_two_class_labels_changes_nothing(self):
        spikes, t, labels = _planted_session(seed=2, n_cells=10)
        X = ic.event_features(spikes, t)
        folds = ic.time_block_folds(t, 5)
        # 'ratA' sorts first before the swap and last after it, so the class
        # indices really are exchanged.
        swapped = np.where(labels == 'ratA', 'ratZ', 'ratA')
        assert np.array_equal(np.unique(swapped, return_inverse=True)[1],
                              1 - np.unique(labels, return_inverse=True)[1])
        assert np.allclose(ic.per_cell_scores(X, labels, folds),
                           ic.per_cell_scores(X, swapped, folds))

    def test_reordering_events_consistently_changes_nothing(self):
        spikes, t, labels = _planted_session(seed=3, n_cells=10)
        X = ic.event_features(spikes, t)
        folds = ic.time_block_folds(t, 5)
        perms = ic.block_label_permutations(labels, t, 900.0, 30, seed=0)
        ref = ic.label_permutation_test(X, labels, folds, perms)

        order = np.random.default_rng(0).permutation(t.size)
        X_o = ic.event_features(spikes, t[order])
        assert np.allclose(X_o, X[order])
        folds_o = ic.time_block_folds(t[order], 5)
        assert np.array_equal(folds_o, folds[order])
        res = ic.label_permutation_test(X_o, labels[order], folds_o, perms[:, order])
        assert np.allclose(res['observed_per_cell'], ref['observed_per_cell'])
        assert np.allclose(res['null_scores'], ref['null_scores'])
        assert res['p_population'] == ref['p_population']

    def test_misaligned_labels_lose_the_signal(self):
        """The other direction: labels attached to the wrong events must NOT
        decode. Catches a label vector that is silently re-sorted."""
        spikes, t, labels = _planted_session(seed=0)
        X = ic.event_features(spikes, t)
        folds = ic.time_block_folds(t, 5)
        aligned = ic.per_cell_scores(X, labels, folds).mean()
        rolled = ic.per_cell_scores(X, np.roll(labels, 17), folds).mean()
        assert aligned > 0.65 and abs(rolled - 0.5) < 0.05

    def test_scores_stay_attached_to_their_cells(self):
        """Cell axis guard: only the planted cells (first half) score high."""
        spikes, t, labels = _planted_session(seed=0)
        scores = ic.per_cell_scores(ic.event_features(spikes, t), labels,
                                    ic.time_block_folds(t, 5))
        planted, rest = scores[:10], scores[10:]
        assert planted.min() > rest.max()
        assert set(np.argsort(scores)[-10:]) == set(range(10))


# ---------------------------------------------------------------------------
# 8. Circular shift
# ---------------------------------------------------------------------------

class TestCircularShift:
    def test_every_shifted_window_stays_inside_t_range(self, monkeypatch):
        spikes, t, labels = _planted_session(seed=0, n_events=40, n_cells=4, t_end=3000.0)
        t_range = (20.0, 2990.0)
        seen = []
        original = ic._event_features_sorted

        def spy(spikes_sorted, event_times, *args, **kwargs):
            seen.append(np.array(event_times, dtype=float))
            return original(spikes_sorted, event_times, *args, **kwargs)

        monkeypatch.setattr(ic, '_event_features_sorted', spy)
        res = ic.circular_shift_test(spikes, t, labels, ic.time_block_folds(t, 5), t_range,
                                     n_perm=60, min_shift_s=60.0, seed=0,
                                     baseline_window=(-2.0, -1.0))
        assert len(seen) == 61                                   # observed + 60 shifts
        shifted = np.vstack(seen[1:])
        assert np.all(shifted - 2.0 >= t_range[0])               # baseline start
        assert np.all(shifted + 2.0 <= t_range[1])               # window end
        assert res['t_range_usable'] == (22.0, 2988.0)
        span = res['t_range_usable'][1] - res['t_range_usable'][0]
        assert np.all(res['offsets'] >= 60.0) and np.all(res['offsets'] <= span - 60.0)
        # a shift is rigid modulo the usable span: event spacing is preserved
        gaps = np.mod(shifted - shifted[:, :1], span)
        assert np.allclose(gaps, np.mod(t - t[0], span)[None, :])
        assert not np.allclose(shifted[0], t)

    def test_unstructured_data_is_not_rejected(self):
        rng = np.random.default_rng(6)
        spikes = [_poisson_train(6.0, 3000.0, rng) for _ in range(10)]
        t = np.sort(rng.uniform(30.0, 2970.0, 60))
        labels = np.where(rng.random(60) < 0.5, 'ratA', 'ratB')
        res = ic.circular_shift_test(spikes, t, labels, ic.time_block_folds(t, 5),
                                     (0.0, 3000.0), n_perm=99, seed=0)
        assert res['p_population'] >= 0.01
        assert res['null_per_cell'].shape == (99, 10)
        assert res['null_scores'].shape == (99,)

    def test_planted_signal_is_detected(self):
        spikes, t, labels = _planted_session(seed=0, n_events=80, n_cells=10)
        res = ic.circular_shift_test(spikes, t, labels, ic.time_block_folds(t, 5),
                                     (0.0, 6000.0), n_perm=99, seed=0)
        assert res['p_population'] == pytest.approx(0.01)
        assert res['observed_score'] > res['null_ci'][1]

    def test_input_validation(self):
        spikes, t, labels = _planted_session(seed=0, n_events=40, n_cells=2, t_end=3000.0)
        folds = ic.time_block_folds(t, 5)
        with pytest.raises(ValueError, match='outside'):
            ic.circular_shift_test(spikes, t, labels, folds, (t[3], 3000.0), n_perm=5)
        with pytest.raises(ValueError, match='too short'):
            ic.circular_shift_test(spikes, t, labels, folds, (0.0, 3000.0), n_perm=5,
                                   min_shift_s=2000.0)
        with pytest.raises(TypeError):
            ic.circular_shift_test(spikes, t, labels, folds, (0.0, 3000.0), n_perm=5,
                                   bin_size=0.5)


# ---------------------------------------------------------------------------
# 9. Matching
# ---------------------------------------------------------------------------

class TestMatchEvents:
    @staticmethod
    def _covariates(seed=0):
        rng = np.random.default_rng(seed)
        labels = np.array(['ratA'] * 60 + ['ratB'] * 40)
        cov = np.vstack([rng.normal([900.0, 500.0, 30.0], [250.0, 150.0, 12.0], (60, 3)),
                         rng.normal([1200.0, 620.0, 42.0], [250.0, 150.0, 12.0], (40, 3))])
        order = rng.permutation(100)
        return cov[order], labels[order]

    def test_matching_reduces_imbalance_and_respects_the_caliper(self):
        cov, labels = self._covariates()
        res = ic.match_events(cov, labels, caliper=1.0)
        assert res['n_pairs'] >= 15
        assert np.all(res['pair_distance'] <= 1.0)
        assert np.all(np.abs(res['smd_before']) > 0.5)
        # Balance improves on every covariate, but a caliper of 1 SD does not
        # make it vanish (the largest imbalance, 1.25 SD, is left near 0.56):
        # smd_after has to be read, not assumed.
        assert np.all(np.abs(res['smd_after']) < 0.6 * np.abs(res['smd_before']))
        # one event of each class per pair, each used once, index sorted
        assert np.all(labels[res['pairs'][:, 0]] == 'ratA')
        assert np.all(labels[res['pairs'][:, 1]] == 'ratB')
        assert res['index'].size == 2 * res['n_pairs'] == np.unique(res['index']).size
        assert np.all(np.diff(res['index']) > 0)
        # the reported distance is the z-scored Euclidean one
        z = (cov - cov.mean(axis=0)) / cov.std(axis=0)
        i, j = res['pairs'][0]
        assert res['pair_distance'][0] == pytest.approx(np.linalg.norm(z[i] - z[j]))

    def test_tighter_caliper_keeps_fewer_and_closer_pairs(self):
        cov, labels = self._covariates()
        loose = ic.match_events(cov, labels, caliper=2.0)
        tight = ic.match_events(cov, labels, caliper=0.5)
        assert tight['n_pairs'] < loose['n_pairs']
        assert np.all(tight['pair_distance'] <= 0.5)
        assert np.all(np.abs(tight['smd_after']) < np.abs(loose['smd_after']))

    def test_nan_covariates_are_excluded_and_result_is_deterministic(self):
        cov, labels = self._covariates()
        cov[[3, 10, 50], 1] = np.nan
        a = ic.match_events(cov, labels)
        b = ic.match_events(cov, labels)
        assert a['n_excluded_nan'] == 3
        assert not set(a['index']) & {3, 10, 50}
        assert np.array_equal(a['index'], b['index'])

    def test_needs_exactly_two_classes(self):
        with pytest.raises(ValueError, match='two classes'):
            ic.match_events(np.zeros((6, 2)), np.array(['a', 'b', 'c'] * 2))


# ---------------------------------------------------------------------------
# 10. Time-resolved
# ---------------------------------------------------------------------------

class TestTimeResolved:
    def test_planted_effect_is_found_only_after_onset(self):
        spikes, t, labels = _planted_session(seed=0, n_events=100, n_cells=20)
        folds = ic.time_block_folds(t, 5)
        perms = ic.block_label_permutations(labels, t, 900.0, 199, seed=0)
        centers = np.arange(-1.75, 2.0, 0.5)              # the effect lives in [0, 2)
        res = ic.time_resolved_population_test(spikes, t, labels, folds, perms, centers,
                                               win_s=0.5, n_components=5)
        assert res['observed'].shape == (8,)
        assert res['null'].shape == (199, 8)
        assert res['null_mean'].shape == (8,) and res['null_ci'].shape == (2, 8)
        pre, post = centers < 0, centers > 0
        assert np.all(res['p_max'][post] <= 0.01)
        assert np.all(res['p_max'][pre] > 0.05)
        assert res['observed'][post].min() > res['observed'][pre].max() + 0.1
        # the max-statistic p can only be larger than the pointwise one
        assert np.all(res['p_max'] >= res['p_pointwise'])

    def test_pca_is_fitted_on_training_data_only(self):
        rng = np.random.default_rng(0)
        train = rng.normal(0.0, 1.0, (30, 12))
        test_a = rng.normal(0.0, 1.0, (8, 12))
        test_b = test_a + 100.0                           # a wildly different test set
        tr_a, te_a = ic._pca_project(train, test_a, 4)
        tr_b, te_b = ic._pca_project(train, test_b, 4)
        assert np.allclose(tr_a, tr_b)                    # test data never touch the fit
        assert not np.allclose(te_a, te_b)
        # rank-deficient training data: missing components are zero-padded
        low = np.outer(rng.normal(size=30), rng.normal(size=12))
        tr_low, te_low = ic._pca_project(low, test_a, 4)
        assert np.allclose(tr_low[:, 1:], 0.0) and np.allclose(te_low[:, 1:], 0.0)

    def test_falls_back_to_scipy_when_numpy_svd_does_not_converge(self, monkeypatch):
        rng = np.random.default_rng(1)
        train, test = rng.poisson(3.0, (40, 15)).astype(float), rng.poisson(3.0, (9, 15)).astype(float)
        tr_np, te_np = ic._pca_project(train, test, 5)

        def no_convergence(*args, **kwargs):
            raise np.linalg.LinAlgError("SVD did not converge")
        monkeypatch.setattr(np.linalg, "svd", no_convergence)
        tr_sp, te_sp = ic._pca_project(train, test, 5)
        # the same components up to the sign of each one
        sign = np.sign(np.sum(tr_np * tr_sp, axis=0))
        assert np.all(sign != 0)
        assert np.allclose(tr_sp * sign, tr_np) and np.allclose(te_sp * sign, te_np)


# ---------------------------------------------------------------------------
# 11. Power
# ---------------------------------------------------------------------------

class TestSubsamplePower:
    def test_power_increases_with_events_per_class(self):
        spikes, t, labels = _planted_session(seed=0, n_events=110, n_cells=12, extra_hz=2.5)
        X = ic.event_features(spikes, t)
        res = ic.subsample_power(X, labels, t, [8, 40, 500], n_repeats=12, n_perm=99,
                                 seed=0)
        assert list(res['n_per_class_grid']) == [8, 40]
        assert res['skipped'] == [500]                    # larger than the smaller class
        assert res['scores'].shape == (2, 12) == res['p_values'].shape == res['effects'].shape
        assert res['power'][1] > res['power'][0]
        assert res['power'][1] >= 0.75
        assert np.all(res['p_values'] >= 1.0 / 100.0)

    def test_seed_makes_it_reproducible(self):
        spikes, t, labels = _planted_session(seed=1, n_events=60, n_cells=4)
        X = ic.event_features(spikes, t)
        a = ic.subsample_power(X, labels, t, [15], n_repeats=3, n_perm=19, seed=4)
        b = ic.subsample_power(X, labels, t, [15], n_repeats=3, n_perm=19, seed=4)
        c = ic.subsample_power(X, labels, t, [15], n_repeats=3, n_perm=19, seed=5)
        assert np.array_equal(a['scores'], b['scores'])
        assert np.array_equal(a['p_values'], b['p_values'])
        assert not np.array_equal(a['scores'], c['scores'])


# ---------------------------------------------------------------------------
# 12. Proximity encounters
# ---------------------------------------------------------------------------

class TestProximityEncounters:
    def test_hand_built_trace(self):
        far, band, near, nan = 300.0, 150.0, 50.0, np.nan
        dist = np.array(
            [far] * 6          # t 0-5   apart for 5 s -> armed at t=5
            + [band, band]     # t 6-7   approach through the hysteresis band: no onset
            + [near] * 4       # t 8-11  ONSET at 8
            + [far, far]       # t 12-13 OFFSET at 12; apart only 2 s
            + [near, near]     # t 14-15 too-short separation: no onset
            + [far] * 7        # t 16-22 apart 6 s -> armed
            + [nan, nan]       # t 23-24 tracking gap: disarms
            + [near]           # t 25    no onset (unknown what happened in the gap)
            + [far] * 6        # t 26-31 apart 5 s -> armed at 31
            + [band]           # t 32
            + [near, nan, near, near]   # t 33-36 ONSET at 33; NaN does not end it
        )
        t = np.arange(dist.size, dtype=float)
        res = ic.proximity_encounters(t, dist, enter=100.0, exit=200.0, min_apart_s=5.0)
        assert np.array_equal(res['onset'], [8.0, 33.0])
        assert np.array_equal(res['offset'], [12.0, 36.0])       # second runs to the last sample

    def test_pair_together_at_the_start_is_not_an_encounter(self):
        dist = np.array([50.0] * 5 + [300.0] * 8 + [50.0] * 3 + [300.0] * 2)
        res = ic.proximity_encounters(np.arange(dist.size, dtype=float), dist, 100.0, 200.0)
        assert np.array_equal(res['onset'], [13.0])
        assert np.array_equal(res['offset'], [16.0])

    def test_exit_below_enter_is_refused(self):
        with pytest.raises(ValueError, match='exit'):
            ic.proximity_encounters(np.arange(3.0), np.ones(3), enter=200.0, exit=100.0)


# ---------------------------------------------------------------------------
# Wrapper: what can be exercised without the data share
# ---------------------------------------------------------------------------

class _StubKS:
    """Just the two KilosortData methods the selection uses."""

    def __init__(self, spike_lists):
        self._spikes = list(spike_lists)
        self.ks_ids = [100 + 7 * i for i in range(len(self._spikes))]
        self.spike_times_by_cell = self._spikes

    def get_filtered_cells_spike_times(self, **_):
        return list(self.ks_ids), list(self._spikes)

    def quality_ephys_window(self, **_):
        valid = [s for s in self._spikes if len(s)]
        return (float(min(s[0] for s in valid)), float(max(s[-1] for s in valid)))


def _events_frame(seed=0):
    """Events for focal rat631: three eligible EC opponents, one too rare, other
    behaviour types, an event past the end of the spikes and two whose padded
    window sticks out of the ephys window."""
    from video.behavioral_events import BehavioralEventsData

    rng = np.random.default_rng(seed)
    rows = []

    def add(kind, initiator, victim, start):
        rows.append((kind, initiator, victim, float(start)))

    for i, ts in enumerate(rng.uniform(60.0, 940.0, 22)):
        add('EC', *(('rat631', 'rat613') if i % 2 else ('rat613', 'rat631')), ts)
    for ts in rng.uniform(60.0, 940.0, 14):
        add('EC', 'rat631', 'rat615', ts)
    for ts in rng.uniform(60.0, 940.0, 9):
        add('EC', 'rat630', 'rat631', ts)
    for ts in rng.uniform(60.0, 940.0, 3):
        add('EC', 'rat631', 'rat632', ts)             # below min_events_per_class
    for ts in rng.uniform(60.0, 940.0, 12):
        add('F', 'rat631', 'rat630', ts)              # wrong behaviour type
    for ts in rng.uniform(60.0, 940.0, 10):
        add('EC', 'rat613', 'rat615', ts)             # does not involve the focal rat
    add('EC', 'rat631', 'rat613', 1200.0)             # after the last spike
    add('EC', 'rat631', 'rat615', 50.4)               # window start before the first spike
    add('EC', 'rat631', 'rat615', 998.5)              # window end after the last spike
    add('EC', 'rat631', 'rat615', 51.5)               # in range, but not with a (-2, -1) baseline
    df = pd.DataFrame(rows, columns=['type', 'initiator', 'victim', 'ts_start_ephys'])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df['ts_end_ephys'] = df['ts_start_ephys'] + 0.5
    return BehavioralEventsData(session_id='20251216', events_data=df, synchronized=True)


def _stub_ks(seed=0, n_cells=4):
    rng = np.random.default_rng(seed)
    spikes = [np.sort(np.concatenate([[50.0, 1000.0], rng.uniform(50.0, 1000.0, 4000)]))
              for _ in range(n_cells)]
    return _StubKS(spikes)


class TestSelectionMatchesPublished:
    """`select_identity_events` must pick the events and labels the published
    decode picks - otherwise the controls test a different dataset."""

    @pytest.mark.parametrize('max_opponents', [2, 3, None])
    def test_same_events_and_labels_as_decode_opponent_identity_population(self, max_opponents):
        from analysis.event_decoding.decode_opponent_identity import (
            decode_opponent_identity_population,
        )

        ks, behavior = _stub_ks(), _events_frame()
        published = decode_opponent_identity_population(
            ks_data=ks, behavior_data=behavior, animal_of_interest='631',
            behavior_type='EC', use_quality_cells=True, time_window=(-1.0, 2.0),
            time_bin_size=0.5, cv_folds=5, min_events_per_class=5,
            max_opponents=max_opponents)
        assert published['status'] == 'success'

        mine = ric.select_identity_events(ks, behavior, '631', behavior_type='EC',
                                          max_opponents=max_opponents)
        assert np.array_equal(mine['event_times'], published['event_times'])
        assert np.array_equal(mine['labels'], published['labels'])
        assert mine['cluster_ids'] == list(published['cell_results'].keys())
        assert mine['ephys_time_range'] == published['parameters']['ephys_time_range']
        assert (mine['n_events_dropped_outside_ephys_range']
                == published['parameters']['n_events_dropped_outside_ephys_range'])
        assert np.all(mine['event_end_times'] == mine['event_times'] + 0.5)

    def test_top_two_opponents_and_exclusions(self):
        sel = ric.select_identity_events(_stub_ks(), _events_frame(), '631')
        # rat613 22 events (the one at 1200 s is outside the spikes); rat615 14
        # + the 51.5 s one (50.4 and 998.5 have a window outside the spikes).
        assert sel['class_counts'] == {'rat613': 22, 'rat615': 15}
        assert sel['event_times'].max() < 998.0 and sel['event_times'].min() >= 51.0

    def test_baseline_window_widens_the_padded_range_check(self):
        plain = ric.select_identity_events(_stub_ks(), _events_frame(), '631')
        based = ric.select_identity_events(_stub_ks(), _events_frame(), '631',
                                           baseline_window=(-2.0, -1.0))
        assert 51.5 in plain['event_times'] and 51.5 not in based['event_times']
        assert based['event_times'].size == plain['event_times'].size - 1

    def test_too_few_events_raises(self):
        with pytest.raises(ValueError):
            ric.select_identity_events(_stub_ks(), _events_frame(), '631',
                                       behavior_type='PS')


class TestHoldoutGate:
    def test_reserved_session_raises_before_any_data_is_touched(self, tmp_path, monkeypatch):
        from database.lab_notebook import HoldoutViolation, LabNotebook
        import ingestion.data_paths as data_paths

        monkeypatch.chdir(tmp_path)                       # LabNotebook() -> tmp db
        LabNotebook().reserve_holdout('20251210', cohort='cohort7',
                                      reason='test reservation', reserved_by='pytest')

        def _must_not_be_built(*args, **kwargs):
            raise AssertionError('DataStorageManager was constructed for a held-out session')

        monkeypatch.setattr(data_paths, 'DataStorageManager', _must_not_be_built)
        with pytest.raises(HoldoutViolation):
            ric.load_identity_session('631', '20251210')
        with pytest.raises(HoldoutViolation):
            ric.run_identity_controls('631', '20251210', n_shuffles=10)

    def test_unresolvable_session_id_fails_closed(self, tmp_path, monkeypatch):
        from database.lab_notebook import HoldoutIndeterminate

        monkeypatch.chdir(tmp_path)
        with pytest.raises(HoldoutIndeterminate):
            ric.load_identity_session('631', 'not-a-session')


class TestLoadIdentitySessionWithStubbedLoaders:
    """The loading sequence, with every loader replaced: no share needed."""

    @staticmethod
    def _unsynced_events():
        from video.behavioral_events import BehavioralEventsData

        df = _events_frame().events_data
        df['ts_start'] = df.pop('ts_start_ephys') * 1e9          # Linux ns, as on disk
        df['ts_end'] = df.pop('ts_end_ephys') * 1e9
        return BehavioralEventsData(session_id='20251216', events_data=df,
                                    event_files=['root/20251216/20251216_behavior_event_df.csv'])

    def _patch(self, monkeypatch, tmp_path, calls, patch_events=True):
        import analysis.event_decoding.plot_decoding_accuracy_violins as violins
        import ingestion.data_paths as data_paths
        import ingestion.ephys_sync as ephys_sync
        import ingestion.kilosort_data_import as ks_import
        import video.behavioral_events as behavioral_events

        monkeypatch.chdir(tmp_path)                               # empty notebook db

        def fake_dsm(animal_id, session_id, config_path=None):
            calls.append(('dsm', config_path))
            return SimpleNamespace(
                animal_id=animal_id, session_id=session_id,
                recording_id=f'{session_id}_094334',
                get_kilosort_path=lambda: 'ks_dir',
                get_behavioral_event_files=lambda: ['canonical.csv'])

        def fake_events(files, session_id='unknown_session'):
            calls.append(('events', files))
            return self._unsynced_events()

        def fake_sync(dsm, dio_channel=1):
            calls.append(('sync', dio_channel))
            return _StubSync()

        monkeypatch.setattr(violins, 'resolve_cohort_config',
                            lambda session_id, override: override or 'config/stub_paths.json')
        monkeypatch.setattr(data_paths, 'DataStorageManager', fake_dsm)
        monkeypatch.setattr(ks_import, 'load_kilosort_data',
                            lambda path: calls.append(('ks', path)) or _stub_ks())
        if patch_events:
            monkeypatch.setattr(behavioral_events, 'load_behavioral_events', fake_events)
        monkeypatch.setattr(ephys_sync, 'DataSyncManager', fake_sync)

    def test_loads_syncs_then_selects(self, monkeypatch, tmp_path):
        calls = []
        self._patch(monkeypatch, tmp_path, calls)
        out = ric.load_identity_session('631', '20251216')
        assert out['status'] == 'success'
        # cohort config resolved, kilosort by path, canonical events, DIO 1
        assert calls == [('dsm', 'config/stub_paths.json'), ('ks', 'ks_dir'),
                         ('events', ['canonical.csv']), ('sync', 1)]
        # labels could only be extracted because the sync ran first (HZ-API-002),
        # and the selection is the published one
        expected = ric.select_identity_events(_stub_ks(), _events_frame(), '631')
        assert np.allclose(out['event_times'], expected['event_times'])
        assert np.array_equal(out['labels'], expected['labels'])
        assert out['class_counts'] == {'rat613': 22, 'rat615': 15}
        assert out['recording_id'] == '20251216_094334'
        assert out['events_file'] == 'root/20251216/20251216_behavior_event_df.csv'
        assert out['n_event_rows'] == len(_events_frame().events_data)
        for key in ('animal_id', 'session_id', 'cluster_ids', 'spike_times_list',
                    'event_end_times', 'ephys_time_range', 'dsm', 'sync'):
            assert key in out, key

    def test_events_file_override_is_cut_to_the_date(self, monkeypatch, tmp_path):
        calls = []
        self._patch(monkeypatch, tmp_path, calls, patch_events=False)   # real CSV reader

        df = self._unsynced_events().events_data[
            ['type', 'initiator', 'victim', 'ts_start', 'ts_end']].copy()
        df['session'] = 'cohort7_20251216_0959'
        other_day = df.iloc[:7].copy()
        other_day['session'] = 'cohort7_20251217_0959'
        csv = tmp_path / 'feral_dyadic_events.csv'
        pd.concat([df, other_day]).to_csv(csv, index=False)

        out = ric.load_identity_session('631', '20251216', events_file=str(csv))
        assert out['status'] == 'success'
        assert out['events_file'] == str(csv)
        assert out['n_event_rows'] == len(df) + 7                 # rows in the file
        assert out['n_event_rows_on_date'] == len(df)             # rows on this date
        assert out['class_counts'] == {'rat613': 22, 'rat615': 15}
        assert not [c for c in calls if c[0] == 'events']         # canonical loader unused

    def test_load_failure_returns_the_reduced_dict(self, monkeypatch, tmp_path):
        import ingestion.kilosort_data_import as ks_import

        self._patch(monkeypatch, tmp_path, [])

        def boom(path):
            raise FileNotFoundError("No '*.timestamps.dat' found")

        monkeypatch.setattr(ks_import, 'load_kilosort_data', boom)
        out = ric.load_identity_session('631', '20251216')
        assert out == {'error': "No '*.timestamps.dat' found", 'status': 'failed'}


def _session_dict(seed=0, silent_cell=True):
    """A `load_identity_session`-shaped dict built from the planted session."""
    spikes, t, labels = _planted_session(seed=seed, n_events=90, n_cells=8)
    cluster_ids = [11, 12, 13, 14, 15, 16, 17, 18]
    if silent_cell:
        spikes.insert(2, np.array([5.0, 5999.0]))         # no spike near any event
        cluster_ids.insert(2, 999)
    return {
        'status': 'success', 'animal_id': '631', 'session_id': '20251216',
        'recording_id': '20251216_094334', 'cluster_ids': cluster_ids,
        'spike_times_list': spikes, 'event_times': t, 'event_end_times': t + 0.5,
        'labels': labels, 'ephys_time_range': (0.0, 6000.0),
        'class_counts': {}, 'events_file': 'x/20251216/20251216_behavior_event_df.csv',
        'n_event_rows': 1141, 'n_event_rows_on_date': 1141,
        'n_events_dropped_outside_ephys_range': 0,
    }


class TestRunIdentityControls:
    def test_result_dict_contract(self, monkeypatch):
        import inspect
        from analysis._common._stats_utils import fdr_resolution

        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: _session_dict())
        res = ric.run_identity_controls('631', '20251216', n_shuffles=99, seed=3)
        assert res['status'] == 'success'

        params = res['parameters']
        assert params['class_label'] == 'Opponent'
        assert params['analysis_title'] == 'Partner-identity controls'
        for name in inspect.signature(ric.run_identity_controls).parameters:
            assert name in params, name                   # every knob is recorded
        assert params['seed'] == 3 and params['n_shuffles'] == 99 and params['alpha'] == 0.05

        summary = res['behavioral_summary']
        assert summary['n_events'] == 90
        assert sum(summary['class_counts'].values()) == 90
        assert summary['events_file'].endswith('20251216_behavior_event_df.csv')
        assert summary['n_event_rows'] == 1141
        assert summary['ephys_time_range'] == (0.0, 6000.0)
        assert summary['n_cells'] == 8 and summary['n_cells_dropped_no_spikes'] == 1
        assert summary['block_capacity']['n_mixed_blocks'] >= 5
        assert len(summary['fold_class_counts']) == 5

        # the silent cell is gone and ids stay attached to their scores
        assert res['cluster_ids'] == [11, 12, 13, 14, 15, 16, 17, 18]
        assert res['observed_per_cell'].shape == (8,)
        assert res['observed_per_cell'][:4].min() > res['observed_per_cell'][4:].max()
        assert res['observed_score'] == pytest.approx(res['observed_per_cell'].mean())

        sig = res['significance_population']
        assert sig['n_perm'] == 99 and sig['n_cells'] == 8
        assert sig['p_population'] == pytest.approx(0.01)
        assert sig['observed_score'] == pytest.approx(res['observed_score'])
        assert res['significance_resolution'] == fdr_resolution(8, 99, 0.05)

    def test_rigor_layer_is_opt_in(self, monkeypatch):
        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: _session_dict())
        res = ric.run_identity_controls('631', '20251216')
        assert res['status'] == 'success'
        assert res['parameters']['n_shuffles'] == 0
        assert res['significance_population'] is None
        assert res['significance_resolution'] is None
        assert np.isfinite(res['observed_score'])

    def test_seed_changes_the_null_and_only_the_null(self, monkeypatch):
        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: _session_dict())
        a = ric.run_identity_controls('631', '20251216', n_shuffles=30, seed=0)
        b = ric.run_identity_controls('631', '20251216', n_shuffles=30, seed=0)
        c = ric.run_identity_controls('631', '20251216', n_shuffles=30, seed=1)
        assert np.array_equal(a['significance_population']['null_scores'],
                              b['significance_population']['null_scores'])
        assert not np.array_equal(a['significance_population']['null_scores'],
                                  c['significance_population']['null_scores'])
        assert a['observed_score'] == c['observed_score']

    def test_failures_return_the_reduced_dict(self, monkeypatch):
        failed = {'error': 'No cells selected', 'status': 'failed'}
        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: dict(failed))
        assert ric.run_identity_controls('631', '20251216') == failed

        broken = _session_dict()
        broken['labels'] = np.array(['ratA'] * 90)        # one class: cannot decode
        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: broken)
        res = ric.run_identity_controls('631', '20251216', n_shuffles=10)
        assert res['status'] == 'failed' and set(res) == {'error', 'status'}

    def test_summary_prints_plain_ascii(self, monkeypatch, capsys):
        monkeypatch.setattr(ric, 'load_identity_session', lambda *a, **k: _session_dict())
        ric.print_summary(ric.run_identity_controls('631', '20251216', n_shuffles=20))
        out = capsys.readouterr().out
        out.encode('ascii')                               # cp1252 consoles (CLAUDE.md)
        assert 'p_population' in out and '1141 rows' in out


class TestFocalCovariates:
    def test_mean_in_windows(self):
        t = np.arange(10.0)
        values = np.column_stack([t, 2.0 * t])
        out = ric._mean_in_windows(t, values, np.array([2.0, 20.0, 0.0]),
                                   np.array([5.0, 21.0, 1.0]))
        assert np.allclose(out[0], [3.0, 6.0])            # samples 2, 3, 4
        assert np.all(np.isnan(out[1]))                   # no sample in the window
        assert np.allclose(out[2], [0.0, 0.0])            # half-open: only t = 0

    def test_uses_apt_chunks_only_and_the_focal_animal_only(self, monkeypatch):
        import video.tracking_import as ti

        def chunk(t0, focal_x, fmt, with_ts=True):
            t = t0 + np.arange(0.0, 100.0, 0.1)
            frame = lambda x: pd.DataFrame({'t': t, 'x': np.full(t.size, x),
                                            'y': np.linspace(0.0, 99.9, t.size),
                                            'speed': np.zeros(t.size)})
            tracking = _video_tracking({'rat631': frame(focal_x), 'rat613': frame(-999.0)})
            tracking.tracking_format = fmt
            if not with_ts:
                tracking.timestamps = None
            return tracking

        chunks = {
            'manual.csv': chunk(0.0, 5000.0, ti.TRACKING_FORMAT_MASK_METRICS),
            'apt_a.csv': chunk(0.0, 100.0, ti.TRACKING_FORMAT_APT_KEYPOINTS),
            'apt_b.csv': chunk(100.0, 200.0, ti.TRACKING_FORMAT_APT_KEYPOINTS),
            'apt_no_ts.csv': chunk(200.0, 300.0, ti.TRACKING_FORMAT_APT_KEYPOINTS, False),
            'apt_far.csv': chunk(5000.0, 400.0, ti.TRACKING_FORMAT_APT_KEYPOINTS),
        }
        monkeypatch.setattr(ti, 'load_tracking_data', lambda path: chunks[str(path)])
        dsm = SimpleNamespace(get_tracking_files=lambda: list(chunks))

        events = np.array([50.0, 150.0, 250.0])
        cov = ric.load_focal_covariates(dsm, _StubSync(), '631', events)
        assert list(cov.columns) == ['x', 'y', 'speed'] and len(cov) == 3
        # focal animal's x from the right APT chunk - not the partner's (-999),
        # not the manual file's pixel space (5000)
        assert cov['x'].iloc[0] == pytest.approx(100.0)
        assert cov['x'].iloc[1] == pytest.approx(200.0)
        # y is the mean over [t-1, t): y = t - t0 within a chunk
        assert cov['y'].iloc[0] == pytest.approx(49.45, abs=0.06)
        assert cov['speed'].iloc[0] == pytest.approx(1.0, abs=0.05)   # recomputed: px/s
        # the only chunk covering 250 s has no timestamps -> NaN, not an error
        assert cov.iloc[2].isna().all()
        used = [f['file'] for f in cov.attrs['tracking_files']]
        assert used == ['apt_a.csv', 'apt_b.csv']
        assert cov.attrs['units'] == 'pixels'


class TestRegistration:
    def test_entry_point_resolves(self):
        import importlib
        from database.lab_notebook import _ANALYSIS_ENTRY_POINTS, canonical_params

        module_name, _, func_name = _ANALYSIS_ENTRY_POINTS['ephys.identity_controls'].partition(':')
        func = getattr(importlib.import_module(module_name), func_name)
        assert func is ric.run_identity_controls
        params = canonical_params('ephys.identity_controls', {'n_shuffles': 1000})
        assert params['block_s'] == 900.0 and params['seed'] == 0 and params['n_splits'] == 5

    def test_module_adds_no_shuffled_cv_site(self):
        """HZ-STAT-005: the new package must not trip the k-fold audit."""
        from discovery.detectors import kfold_shuffle_audit

        audit = kfold_shuffle_audit()
        assert not [s for s in audit['unapproved_sites'] if 'identity_controls' in s]
