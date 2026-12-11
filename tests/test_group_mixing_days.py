"""Mock-data tests for analysis/group_mixing_days (no share needed)."""

import math

import numpy as np
import pytest

from analysis.group_mixing_days import group_mixing_days as gm

GROUPS = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}


def test_own_other_labels_drops_unknown_partner():
    labels, known = gm.own_other_labels(["a2", "b1", "x9", "b2"], "a1", GROUPS)
    assert known.tolist() == [True, True, False, True]
    assert labels.tolist() == [gm.OWN, gm.OTHER, gm.OTHER]


def test_own_other_labels_unknown_focal_raises():
    with pytest.raises(KeyError):
        gm.own_other_labels(["a1"], "zz", GROUPS)


def test_body_length_ignores_missing_frames():
    nose = np.array([[0, 0], [0, 0], [np.nan, 0]], float)
    tail = np.array([[3, 4], [6, 8], [1, 1]], float)
    assert gm.body_length_px(nose, tail) == pytest.approx(7.5)


def test_pair_proximity_valid_and_threshold():
    pos = {"a1": np.array([[0, 0], [0, 0], [np.nan, np.nan]]),
           "b1": np.array([[1, 0], [5, 0], [0, 0]])}
    together, valid = gm.pair_proximity(pos, threshold=2.0)[("a1", "b1")]
    assert valid.tolist() == [True, True, False]
    assert together.tolist() == [True, False, False]


def _fractions(own_f, other_f):
    pairs = [("a1", "a2"), ("b1", "b2"), ("a1", "b1"), ("a1", "b2"), ("a2", "b1"),
             ("a2", "b2")]
    together = {p: (own_f if GROUPS[p[0]] == GROUPS[p[1]] else other_f) * 100 for p in pairs}
    valid = {p: 100.0 for p in pairs}
    return together, valid


def test_preference_index_no_preference_is_one():
    res = gm.preference_index(*_fractions(0.2, 0.2), GROUPS)
    assert res["own"] == pytest.approx(1.0)
    assert res["other"] == pytest.approx(1.0)
    assert res["own_minus_other"] == pytest.approx(0.0)


def test_preference_index_matches_hand_computation():
    # every rat: one own partner at 0.3, two other partners at 0.1 -> mean 5/30
    res = gm.preference_index(*_fractions(0.3, 0.1), GROUPS)
    norm = 0.5 / 3
    assert res["own"] == pytest.approx(0.3 / norm)
    assert res["other"] == pytest.approx(0.1 / norm)
    assert res["own_fraction"] == pytest.approx(0.3)


def test_preference_index_drops_poorly_tracked_and_ungrouped_pairs():
    together, valid = _fractions(0.3, 0.1)
    valid[("a1", "a2")] = 0.5
    together[("a1", "zz")] = 10.0
    valid[("a1", "zz")] = 100.0
    res = gm.preference_index(together, valid, GROUPS, min_valid=1.0)
    assert ("a1", "a2") not in res["fraction"]
    assert all("zz" not in p for p in res["fraction"])
    assert res["n_own_pairs"] == 1


def test_preference_index_focal_uses_only_its_pairs():
    together, valid = _fractions(0.3, 0.1)
    together[("b1", "b2")] = 90.0          # a strong own-group pair not involving a1
    res_all = gm.preference_index(together, valid, GROUPS)
    res_a1 = gm.preference_index(together, valid, GROUPS, focal="a1")
    assert res_a1["n_own_pairs"] == 1 and res_a1["n_other_pairs"] == 2
    assert res_a1["own"] != pytest.approx(res_all["own"])


def test_matched_draws_balanced_and_unique():
    labels = np.array(["x"] * 30 + ["y"] * 12)
    draws = gm.matched_draws(labels, 10, 5, seed=1)
    assert len(draws) == 5
    for d in draws:
        assert len(np.unique(d)) == 20
        assert (labels[d] == "x").sum() == 10 and (labels[d] == "y").sum() == 10
        assert np.all(np.diff(d) > 0)
    assert not all(np.array_equal(draws[0], d) for d in draws[1:])


def test_matched_draws_rejects_small_class():
    with pytest.raises(ValueError):
        gm.matched_draws(np.array(["x"] * 9 + ["y"] * 20), 10, 3)


def test_label_time_clustering_extremes():
    t = np.arange(40) * 60.0                        # 40 min, 3 blocks of 15 min
    mixed = np.array(["o", "t"] * 20)
    split = np.array(["o"] * 15 + ["t"] * 25)
    assert gm.label_time_clustering(mixed, t) < 0.1
    assert gm.label_time_clustering(split, t) > 0.9


def test_spearman_permutation_exact_p():
    x = np.arange(5.0)
    res = gm.spearman_permutation(x, x)
    assert res["exact"] and res["rho"] == pytest.approx(1.0)
    assert res["p"] == pytest.approx(1 / math.factorial(5))
    res_less = gm.spearman_permutation(x, -x, alternative="less")
    assert res_less["p"] == pytest.approx(1 / math.factorial(5))
    assert gm.spearman_permutation(x, -x)["p"] == pytest.approx(1.0)


def test_spearman_permutation_monte_carlo_add_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=12)
    res = gm.spearman_permutation(x, x, n_perm=500)
    assert not res["exact"]
    assert res["p"] == pytest.approx(1 / 501)


def test_clip_spikes_keeps_only_event_windows():
    spikes = [np.array([0.5, 1.5, 9.9, 10.5, 12.5, 30.0])]
    out = gm.clip_spikes(spikes, np.array([10.0, 11.0]), -1.0, 2.0)
    assert out[0].tolist() == [9.9, 10.5, 12.5]
