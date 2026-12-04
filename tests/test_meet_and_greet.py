"""Mock-data tests for the two-visit (meet-and-greet) controls and loader helpers.

Covers ``identity_controls.visit_folds`` / ``block_pairing_permutations`` /
``pairing_capacity``, the ``require_rearrangement=False`` path of
``label_permutation_test``, and ``analysis.meet_and_greet``'s schedule/visit
assignment. No share needed.
"""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis.identity_controls import identity_controls as ic
from analysis.meet_and_greet.meet_and_greet import assign_visits, read_schedule

ORDER_1 = ["a", "b", "c", "d", "e", "f"]
ORDER_2 = ["c", "a", "e", "b", "f", "d"]
BLOCK_S = 900.0


def _design(seed=0, n_per_block=(12, 8), drift=0.0, tuning=0.0, n_cells=25,
            order_2=ORDER_2):
    """Two passes of 6 partners, one block each per pass; Poisson-ish counts.

    ``drift``: fractional rate change per block (monotonic). ``tuning``: a
    per-cell, per-partner rate offset that is the same in both visits.
    Returns features X (n_events, n_cells, 1), labels, visits, times.
    """
    rng = np.random.default_rng(seed)
    blocks = [(p, 1) for p in ORDER_1] + [(p, 2) for p in order_2]
    base = rng.uniform(2.0, 10.0, n_cells)
    partner_gain = {p: rng.normal(0.0, 1.0, n_cells) for p in ORDER_1}
    labels, visits, times, rows = [], [], [], []
    for b, (p, v) in enumerate(blocks):
        n = n_per_block[v - 1]
        t = b * BLOCK_S + np.sort(rng.uniform(0, BLOCK_S, n))
        lam = base * (1.0 + drift * b) * np.exp(tuning * partner_gain[p])
        rows.append(rng.poisson(lam[None, :] * 3.0, (n, n_cells)) / 3.0)
        labels += [p] * n
        visits += [v] * n
        times.append(t)
    X = ic.standardize_features(np.concatenate(rows)[:, :, None])
    return X, np.array(labels), np.array(visits), np.concatenate(times)


class TestVisitFolds:
    def test_fold_is_visit(self):
        f = ic.visit_folds(np.array([1, 1, 2, 2, 1]))
        np.testing.assert_array_equal(f, [0, 0, 1, 1, 0])

    def test_needs_two_visits(self):
        with pytest.raises(ValueError):
            ic.visit_folds(np.array([1, 2, 3]))


class TestBlockPairingPermutations:
    def test_structure(self):
        _, labels, visits, _ = _design()
        perms = ic.block_pairing_permutations(labels, visits, n_perm=200, seed=1)
        assert perms.shape == (200, labels.size)
        first = visits == 1
        # first visit untouched
        assert (perms[:, first] == labels[first]).all()
        for row in perms:
            # each second-visit block relabelled as a whole, and a bijection
            mapping = {}
            for p in np.unique(labels):
                new = np.unique(row[(~first) & (labels == p)])
                assert new.size == 1
                mapping[p] = new[0]
            assert sorted(mapping.values()) == sorted(mapping)

    def test_uniform_over_pairings(self):
        labels = np.array(["a", "b", "c"] * 2)
        visits = np.array([1, 1, 1, 2, 2, 2])
        perms = ic.block_pairing_permutations(labels, visits, n_perm=6000, seed=0)
        keys, counts = np.unique([tuple(r[3:]) for r in perms], axis=0, return_counts=True)
        assert len(keys) == math.factorial(3)
        assert counts.min() > 850 and counts.max() < 1150

    def test_class_missing_from_a_visit_raises(self):
        with pytest.raises(ValueError):
            ic.block_pairing_permutations(np.array(["a", "b", "a"]), np.array([1, 1, 2]))

    def test_capacity(self):
        _, labels, visits, _ = _design()
        cap = ic.pairing_capacity(labels, visits)
        assert cap["n_pairings"] == 720 and cap["resolvable"]
        two = ic.pairing_capacity(np.array(["a", "b", "a", "b"]), np.array([1, 1, 2, 2]))
        assert two["n_pairings"] == 2 and not two["resolvable"]


class TestCrossVisitTest:
    def _test(self, X, labels, visits, n_perm=199, seed=0):
        return ic.label_permutation_test(
            X, labels, ic.visit_folds(visits),
            ic.block_pairing_permutations(labels, visits, n_perm, seed=seed),
            require_rearrangement=False, keep_null_per_cell=False)

    def test_default_still_refuses_count_changing_perms(self):
        X, labels, visits, _ = _design()
        # unequal second-visit blocks, so re-pairing changes the class counts
        keep = ~((visits == 2) & (labels == "a") & (np.cumsum(labels == "a") % 2 == 0))
        X, labels, visits = X[keep], labels[keep], visits[keep]
        perms = ic.block_pairing_permutations(labels, visits, 20, seed=0)
        with pytest.raises(ValueError):
            ic.label_permutation_test(X, labels, ic.visit_folds(visits), perms)

    def test_planted_identity_is_detected(self):
        X, labels, visits, _ = _design(seed=3, tuning=0.4)
        res = self._test(X, labels, visits)
        assert res["observed_score"] > 1 / 6 + 0.05
        assert res["p_population"] < 0.05

    def test_drift_alone_is_not_detected(self):
        """Strong monotonic drift, no identity tuning: rejection rate near alpha."""
        rejections = 0
        n_sessions = 40
        for seed in range(n_sessions):
            X, labels, visits, _ = _design(seed=100 + seed, drift=0.08)
            rejections += self._test(X, labels, visits, n_perm=99, seed=seed)["p_population"] < 0.05
        # Binomial(40, 0.05): P(>= 7) ~ 0.004
        assert rejections <= 6

    def test_null_p_roughly_uniform(self):
        ps = [self._test(*_design(seed=200 + s)[:3], n_perm=99, seed=s)["p_population"]
              for s in range(40)]
        assert 0.3 < np.mean(ps) < 0.7

    def test_time_resolved_accepts_pairing_perms(self):
        rng = np.random.default_rng(0)
        _, labels, visits, times = _design()
        spikes = [np.sort(rng.uniform(0, times.max() + 10, 3000)) for _ in range(8)]
        res = ic.time_resolved_population_test(
            spikes, times, labels, ic.visit_folds(visits),
            ic.block_pairing_permutations(labels, visits, 30, seed=0),
            np.array([-0.5, 0.5]), win_s=0.5, n_components=4)
        assert res["observed"].shape == (2,) and res["null"].shape == (30, 2)


class _Sync:
    mapping = {"slope": 1.0, "intercept_pulse_clock": 0.0}


class TestSchedule:
    def _schedule(self, tmp_path):
        p = tmp_path / "schedule.csv"
        pd.DataFrame({"time": ["16:00", "16:15", "16:30", "16:45"],
                      "opponent": [1, 2, 1, 2], "notes": ""}).to_csv(p, index=False)
        # the sync maps ephys seconds straight to Unix seconds
        return read_schedule(p, "20261022", _Sync())

    def test_slots_and_visits(self, tmp_path):
        s = self._schedule(tmp_path)
        assert list(s["opponent"]) == ["rat1", "rat2", "rat1", "rat2"]
        assert list(s["visit"]) == [1, 1, 2, 2]
        np.testing.assert_allclose(np.diff(s["start_s"]), 900.0)
        start = pd.Timestamp("2026-10-22 16:00", tz="America/New_York").timestamp()
        assert s["start_s"].iloc[0] == pytest.approx(start)

    def test_assign_visits(self, tmp_path):
        s = self._schedule(tmp_path)
        t0 = s["start_s"].iloc[0]
        t = t0 + np.array([10.0, 950.0, 1810.0, 2750.0, 905.0])
        labels = np.array(["rat1", "rat2", "rat1", "rat2", "rat1"])
        v = assign_visits(t, labels, s)
        np.testing.assert_array_equal(v["visit"], [1, 1, 2, 2, 1])
        # the last event is rat1 at 905 s, 5 s into rat2's slot: near its own, not inside it
        assert v["in_slot"].all()
        np.testing.assert_array_equal(v["in_scheduled_slot"], [True, True, True, True, False])
