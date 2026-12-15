"""analysis/partner_decoder_video/partner_decoder.py on mock data (no share)."""
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from analysis._common._stats_utils import majority_class_baseline
from analysis.partner_decoder_video import partner_decoder as pd_


def _spikes(rng, n_cells, onsets, labels, gain, base=5.0, dur=None):
    """Poisson spikes: background ``base`` Hz plus, for class 'b', ``gain`` Hz in [0, 1.5] s."""
    dur = dur or float(onsets.max() + 10)
    out = []
    for c in range(n_cells):
        st = list(rng.uniform(0, dur, rng.poisson(base * dur)))
        g = gain * (1 if c % 2 == 0 else -0.5)          # some cells up, some down
        for t, lab in zip(onsets, labels):
            if lab == "b" and g > 0:
                st.extend(t + rng.uniform(0, 1.5, rng.poisson(g * 1.5)))
            elif lab == "a" and g < 0:
                st.extend(t + rng.uniform(0, 1.5, rng.poisson(-g * 1.5)))
        out.append(np.sort(np.asarray(st)))
    return out


def _dataset(seed=0, n=60, n_cells=12, gain=8.0):
    rng = np.random.default_rng(seed)
    onsets = np.sort(rng.uniform(5, 3600, n))
    labels = np.array(["a"] * (n * 2 // 3) + ["b"] * (n - n * 2 // 3))
    rng.shuffle(labels)
    return onsets, labels, _spikes(rng, n_cells, onsets, labels, gain)


class TestShapes:
    def test_features_and_oof_shapes(self):
        onsets, labels, spikes = _dataset(n_cells=7)
        X = pd_.event_features(spikes, onsets)
        assert X.shape == (onsets.size, 7 * 3)
        oof = pd_.oof_predict(X, labels, pd_.make_splits(labels))
        assert oof["pred"].shape == labels.shape
        assert oof["proba"].shape == (labels.size, 2)
        assert np.allclose(oof["proba"].sum(axis=1), 1.0)
        assert list(oof["classes"]) == ["a", "b"]
        assert oof["fold"].shape == labels.shape and set(oof["fold"]) == set(range(5))

    def test_features_are_cell_major_rates(self):
        spikes = [np.array([10.1, 10.6, 10.7, 11.2]), np.array([10.05])]
        X = pd_.event_features(spikes, np.array([10.0]))
        # cell0: 1 spike in [0,.5), 2 in [.5,1), 1 in [1,1.5) -> /0.5 s
        assert X[0].tolist() == [2.0, 4.0, 2.0, 2.0, 0.0, 0.0]


class _Spy(BaseEstimator, ClassifierMixin):
    """Remembers its training rows and refuses to predict any of them."""

    def fit(self, X, y):
        self.train_ = {tuple(r) for r in np.asarray(X)}
        self.classes_ = np.unique(y)
        return self

    def _check(self, X):
        seen = [tuple(r) in self.train_ for r in np.asarray(X)]
        assert not any(seen), "predicted an event the model was trained on"

    def predict(self, X):
        self._check(X)
        return np.full(len(X), self.classes_[0])

    def predict_proba(self, X):
        self._check(X)
        p = np.zeros((len(X), self.classes_.size))
        p[:, 0] = 1
        return p


class TestOutOfFold:
    def test_event_never_in_its_own_training_set(self):
        onsets, labels, spikes = _dataset()
        X = pd_.event_features(spikes, onsets)
        oof = pd_.oof_predict(X, labels, pd_.make_splits(labels))
        for i in range(labels.size):
            k = oof["fold"][i]
            assert i in oof["test_idx"][k]
            assert i not in oof["train_idx"][k]
        assert sorted(np.concatenate(oof["test_idx"]).tolist()) == list(range(labels.size))

    def test_spy_model_never_sees_the_row_it_predicts(self):
        onsets, labels, spikes = _dataset()
        X = pd_.event_features(spikes, onsets)
        X = np.c_[X, np.arange(len(X))]        # make every row unique
        pd_.oof_predict(X, labels, pd_.make_splits(labels), model_factory=_Spy)

    def test_spy_catches_a_leak(self):
        X = np.c_[np.arange(20.0)]
        y = np.array(["a", "b"] * 10)
        leaky = [(np.arange(20), np.arange(20))]
        with pytest.raises(AssertionError):
            pd_.fold_of_event(leaky, 20)

    def test_null_uses_the_same_folds(self):
        onsets, labels, spikes = _dataset()
        s1 = pd_.make_splits(labels)
        s2 = pd_.make_splits(labels)
        for (a, b), (c, d) in zip(s1, s2):
            assert np.array_equal(a, c) and np.array_equal(b, d)


class TestSignal:
    def test_planted_signal_beats_baseline_and_shuffled_does_not(self):
        onsets, labels, spikes = _dataset(seed=1, n=60, gain=10.0)
        X = pd_.event_features(spikes, onsets)
        res = pd_.decode(X, labels, onsets, n_shuffles=99, n_jobs=1)
        st = res["stats"]
        assert st["accuracy"] > majority_class_baseline(labels)
        assert st["p_label_shuffle"] < 0.05

        rng = np.random.default_rng(7)
        shuffled = labels[rng.permutation(labels.size)]
        res0 = pd_.decode(X, shuffled, onsets, n_shuffles=99, n_jobs=1)
        assert res0["stats"]["p_label_shuffle"] >= 0.05

    def test_window_stats_descriptive(self):
        y = np.array(["a", "a", "b", "b"])
        p = np.array(["a", "b", "b", "b"])
        t = np.array([1.0, 2.0, 3.0, 10.0])
        w = pd_.window_stats(y, p, t, 0, 5)
        assert w["n_events"] == 3 and w["n_correct"] == 2
        assert w["majority_rate_in_window"] == pytest.approx(2 / 3)


class TestAddOne:
    def test_floor(self):
        null = np.zeros(1000)
        assert pd_.add_one_p(1.0, null) == pytest.approx(1 / 1001)
        assert pd_.add_one_p(1.0, null) > 0

    def test_ties_count_as_exceedances(self):
        assert pd_.add_one_p(0.5, np.array([0.5, 0.4, 0.6])) == pytest.approx(3 / 4)
