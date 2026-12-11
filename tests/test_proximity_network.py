"""Mock-data tests for analysis.proximity_network.proximity_network (no share needed)."""

import itertools
import math

import numpy as np
import pytest

from analysis.proximity_network import proximity_network as pn

A = [f"a{i}" for i in range(6)]
B = [f"b{i}" for i in range(6)]
GROUPS = {**{n: "A" for n in A}, **{n: "B" for n in B}}


def _cliques(within=0.3, between=0.0):
    w = {}
    for x, y in itertools.combinations(sorted(A + B), 2):
        w[(x, y)] = within if GROUPS[x] == GROUPS[y] else between
    return w


def _random(seed=0):
    rng = np.random.default_rng(seed)
    return {p: float(rng.uniform(0.05, 0.15))
            for p in itertools.combinations(sorted(A + B), 2)}


class TestEdges:
    def test_min_valid_drops_pair_not_zero(self):
        w = pn.edge_weights({("a", "b"): 10.0, ("a", "c"): 0.0},
                            {("a", "b"): 100.0, ("a", "c"): 50.0}, min_valid=60.0)
        assert w == {("a", "b"): 0.1}

    def test_pair_order_normalised(self):
        w = pn.edge_weights({("b", "a"): 5.0}, {("b", "a"): 100.0}, min_valid=1.0)
        assert w == {("a", "b"): 0.05}

    def test_weight_matrix_nan_for_missing(self):
        W, names = pn.weight_matrix({("a", "b"): 0.2, ("b", "c"): 0.1})
        assert names == ["a", "b", "c"]
        assert np.isnan(W[0, 2]) and W[0, 1] == 0.2 and W[2, 1] == 0.1


class TestModularity:
    def test_disjoint_cliques(self):
        assert pn.group_modularity(_cliques(), GROUPS) == pytest.approx(0.5)

    def test_uniform_weights_zero_ish(self):
        w = _cliques(within=0.1, between=0.1)
        # every pair equal: the group split is no better than any other
        assert abs(pn.group_modularity(w, GROUPS)) < 0.1

    def test_null_is_exact_and_observed_ranks_first(self):
        res = pn.modularity_null(_cliques(), GROUPS)
        assert res["n_null"] == math.comb(12, 6)
        assert res["observed"] == pytest.approx(0.5)
        assert res["observed"] >= res["null"].max() - 1e-12
        # the observed split and its mirror are the only two at the maximum
        assert res["p"] == pytest.approx(2 / math.comb(12, 6))

    def test_null_with_missing_rat(self):
        w = {p: v for p, v in _cliques().items() if "a5" not in p}
        res = pn.modularity_null(w, GROUPS)
        assert res["n_rats"] == 11
        assert res["n_null"] == math.comb(11, 5)

    def test_random_mixing_not_significant(self):
        res = pn.modularity_null(_random(), GROUPS)
        assert res["p"] > 0.05


class TestMixing:
    def test_cross_share_cliques(self):
        res = pn.cross_group_share(_cliques(), GROUPS)
        assert res["share"] == 0.0
        assert res["expected"] == pytest.approx(36 / 66)

    def test_cross_share_random_near_expected(self):
        res = pn.cross_group_share(_cliques(0.1, 0.1), GROUPS)
        assert res["share"] == pytest.approx(36 / 66)

    def test_per_rat(self):
        res = pn.per_rat_cross_share(_cliques(0.1, 0.1), GROUPS)
        assert res["a0"]["share"] == pytest.approx(6 / 11)
        assert res["a0"]["expected"] == pytest.approx(6 / 11)

    def test_louvain_recovers_cliques(self):
        w = _cliques(within=0.3, between=0.01)
        res = pn.louvain_ari(w, GROUPS, n_seeds=10)
        assert res["ari"] == pytest.approx(1.0)
        assert res["n_communities"] == 2

    def test_edge_correlation(self):
        a = _random(0)
        assert pn.edge_correlation(a, a) == pytest.approx(1.0)
        assert abs(pn.edge_correlation(a, _random(1))) < 0.4


class TestWall:
    def test_fit_and_side(self):
        rng = np.random.default_rng(0)
        xa = np.c_[rng.uniform(0, 900, 2000), rng.uniform(0, 1000, 2000)]
        xb = np.c_[rng.uniform(1100, 2000, 2000), rng.uniform(0, 1000, 2000)]
        wall = pn.fit_wall(xa, xb)
        assert wall["accuracy"] == 1.0
        side = pn.side_of_wall(np.array([[100.0, 500.0], [1900.0, 500.0], [np.nan, 1.0]]), wall)
        assert side[0] == 1 and side[1] == -1 and np.isnan(side[2])
        seg = pn.wall_segment(wall, (0, 2000), (0, 1000))
        assert 900 < seg[:, 0].mean() < 1100

    def test_door_opening(self):
        t = np.arange(100.0)
        wrong = np.zeros(100, bool)
        wrong[10:13] = True           # too short
        wrong[40:60] = True
        assert pn.door_opening(t, wrong, min_run=5) == 40.0
        assert np.isnan(pn.door_opening(t, np.zeros(100, bool), 5))


class TestTime:
    def test_sliding_windows_stay_in_day(self):
        mids = np.arange(6) * 1800.0
        days = np.array(["d1"] * 3 + ["d2"] * 3)
        w = pn.sliding_windows(mids, days, n_chunks=5)
        assert list(w[0]) == [0, 1, 2]
        assert list(w[2]) == [0, 1, 2]
        assert list(w[3]) == [3, 4, 5]

    def test_sliding_windows_require_sorted(self):
        with pytest.raises(ValueError):
            pn.sliding_windows([2.0, 1.0], ["d", "d"])

    def test_speed_on_grid(self):
        t = np.arange(0, 20, 0.2)
        xy = np.c_[10.0 * t, np.zeros_like(t)]
        xy[50:55] = np.nan
        s = pn.speed_on_grid(xy, t, smooth_s=1.0)
        assert np.nanmedian(s) == pytest.approx(10.0, rel=0.05)
        assert np.all(np.isnan(s[50:55]))

    def test_circle_layout_sides(self):
        pos = pn.circle_layout(A + B, GROUPS)
        assert all(pos[n][0] < 0 for n in A) and all(pos[n][0] > 0 for n in B)


class TestArenaFrames:
    MOVIES = [f"cohort7_20251214_{h:02d}{m}" for h in range(9, 12) for m in ("29", "59")] + \
             [f"cohort7_20251215_{h:02d}{m}" for h in range(9, 11) for m in ("29", "59")]

    def test_window_movies_matches_sliding_windows(self):
        from analysis.proximity_network import arena_frames as af
        days = [m.split("_")[1] for m in self.MOVIES]
        wins = pn.sliding_windows(np.arange(len(self.MOVIES), dtype=float), days, n_chunks=5)
        for i, m in enumerate(self.MOVIES):
            assert af.window_movies(self.MOVIES, m, 5) == [self.MOVIES[j] for j in wins[i]]

    def test_raw_video_name(self):
        from analysis.proximity_network import arena_frames as af
        p = af.raw_video("cohort7_20251216_0859")
        assert p.name == "RatCity_20251216_0859_40Hz.mp4" and p.parent.name == "social_videos"


class TestOccupancyPeak:
    def test_peak_is_the_most_used_place(self):
        rng = np.random.default_rng(0)
        a = rng.normal([500, 1500], 20, size=(400, 2))     # 40%: the most-used place
        b = rng.normal([3000, 500], 20, size=(350, 2))     # 35%
        c = rng.normal([3000, 1500], 20, size=(250, 2))    # 25%
        xy = np.vstack([a, b, c, np.full((50, 2), np.nan)])
        h = pn.occupancy_hist(xy, 50, 4696, 2048)
        assert h.sum() == 1000
        peak = pn.occupancy_peak(h, 50, 1.5)
        assert np.linalg.norm(peak - [500, 1500]) < 50
        # the per-coordinate median takes x from b+c and y from a+c: the least-used place
        med = np.nanmedian(xy, axis=0)
        assert np.linalg.norm(med - [3000, 1500]) < 100

    def test_empty_gives_none(self):
        h = pn.occupancy_hist(np.full((10, 2), np.nan), 50, 1000, 1000)
        assert pn.occupancy_peak(h, 50, 1.5) is None
