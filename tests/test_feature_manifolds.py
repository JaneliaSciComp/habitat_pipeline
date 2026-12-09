"""Mock-data tests for analysis.feature_manifolds.fm_core."""

import numpy as np
import pytest

from analysis.feature_manifolds import fm_core as fc


def _ridge_direct(X, Y, tr, te, alpha):
    mu = X[tr].mean(0)
    ym = Y[tr].mean(0)
    Xa = X[tr] - mu
    W = np.linalg.solve(Xa.T @ Xa + alpha * np.eye(X.shape[1]), Xa.T @ (Y[tr] - ym))
    return ((Y[te] - ((X[te] - mu) @ W + ym)) ** 2).sum(0)


def _toy(n=6000, N=12, seed=0, beta_a=0.5, beta_b=0.0):
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter1d
    A = gaussian_filter1d(rng.standard_normal((n, 3)), 5, axis=0)
    B = gaussian_filter1d(rng.standard_normal((n, 3)), 5, axis=0)
    nu = fc.bspline_basis(n, 2000)
    X = np.column_stack([A, B, nu])
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    X = X[:, np.isfinite(X).all(0) & (X.std(0) > 0)]
    Wa = rng.standard_normal((3, N))
    Wb = rng.standard_normal((3, N))
    Y = beta_a * X[:, :3] @ Wa + beta_b * X[:, 3:6] @ Wb + rng.standard_normal((n, N))
    groups = {"a": np.arange(3), "b": np.arange(3, 6)}
    return X, Y, groups, np.arange(6, X.shape[1])


class TestSums:
    def test_fold_sse_matches_direct_ridge(self):
        X, Y, groups, nuis = _toy()
        enc = fc.Encoder(X, Y, groups, nuis, n_blocks=5, purge=50, alphas=(10.0,))
        folds = enc.folds_full(enc.S)
        cols = np.arange(X.shape[1])
        sse = sum(fc._fold_sse(tr, te, cols, (10.0,)) for tr, te in folds)[0]
        idx = np.arange(X.shape[0])
        direct = np.zeros(Y.shape[1])
        e = enc.edges
        for j in range(5):
            te = idx[e[j]:e[j + 1]]
            drop = np.zeros(len(idx), bool)
            drop[e[j]:e[j + 1]] = True
            if j > 0:
                drop[e[j] - 50:e[j]] = True
            if j < 4:
                drop[e[j + 1]:e[j + 1] + 50] = True
            direct += _ridge_direct(X, Y, idx[~drop], te, 10.0)
        assert np.allclose(sse, direct, rtol=1e-8)

    def test_shifted_sums_match_rolled_design(self):
        X, Y, groups, nuis = _toy()
        enc = fc.Encoder(X, Y, groups, nuis, n_blocks=5, purge=50)
        S = enc.shifted_sums("a", 777)
        X2 = X.copy()
        X2[:, groups["a"]] = np.roll(X[:, groups["a"]], 777, axis=0)
        ref = fc.Encoder(X2, Y, groups, nuis, n_blocks=5, purge=50).S
        for key in S:
            assert np.allclose(S[key].Sxx, ref[key].Sxx)
            assert np.allclose(S[key].Sxy, ref[key].Sxy)
            assert np.allclose(S[key].sx, ref[key].sx)


class TestEncoding:
    def test_unique_variance_finds_the_driving_group(self):
        X, Y, groups, nuis = _toy(beta_a=0.6, beta_b=0.0)
        enc = fc.Encoder(X, Y, groups, nuis, n_blocks=5, purge=50)
        U = enc.unique_r2()
        assert U["delta"]["a"].mean() > 0.05
        assert abs(U["delta"]["b"].mean()) < 0.005

    def test_shift_null_rejects_only_the_encoded_group(self):
        X, Y, groups, nuis = _toy(beta_a=0.4, beta_b=0.0, seed=3)
        enc = fc.Encoder(X, Y, groups, nuis, n_blocks=5, purge=50)
        U = enc.unique_r2()
        rng = np.random.default_rng(1)
        out = {}
        for g in groups:
            null = enc.shift_null(g, rng.integers(300, X.shape[0] - 300, 60), U["r2_drop"][g])
            out[g] = fc.p_upper(U["delta"][g].mean(), null.mean(1))
        assert out["a"] < 0.05
        assert out["b"] > 0.05

    def test_half_cv_is_close_to_full_cv(self):
        X, Y, groups, nuis = _toy(beta_a=0.6, seed=4)
        enc = fc.Encoder(X, Y, groups, nuis, n_blocks=6, purge=50)
        U = enc.unique_r2()
        H = enc.half_unique_r2(U["alpha_full"], U["alpha_drop"])
        assert np.corrcoef(H[0]["a"], U["delta"]["a"])[0, 1] > 0.8


class TestGeometry:
    def _two_groups(self, shared: bool, seed=0, N=40, n=8000):
        rng = np.random.default_rng(seed)
        from scipy.ndimage import gaussian_filter1d
        A = gaussian_filter1d(rng.standard_normal((n, 2)), 5, axis=0)
        B = gaussian_filter1d(rng.standard_normal((n, 2)), 5, axis=0)
        nu = fc.bspline_basis(n, 4000)
        X = np.column_stack([A, B, nu])
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        X = X[:, X.std(0) > 0]
        Q, _ = np.linalg.qr(rng.standard_normal((N, 4)))
        Wa = Q[:, :2].T * 3
        Wb = (Q[:, :2] if shared else Q[:, 2:]).T * 3
        lat = 0.5 * gaussian_filter1d(rng.standard_normal((n, 6)), 5, axis=0) @ rng.standard_normal((6, N))
        Y = X[:, :2] @ Wa + X[:, 2:4] @ Wb + lat + rng.standard_normal((n, N))
        groups = {"a": np.arange(2), "b": np.arange(2, 4)}
        return fc.Encoder(X, Y, groups, np.arange(4, X.shape[1]), n_blocks=6, purge=50)

    @pytest.mark.parametrize("shared", [True, False])
    def test_alignment_against_covariance_null(self, shared):
        enc = self._two_groups(shared)
        U = enc.unique_r2()
        MA, MB = enc.group_factors(0, U["alpha_full"]), enc.group_factors(1, U["alpha_full"])
        k = {"a": 2, "b": 2}
        a = fc.cv_alignment(MA, MB, k)
        nA = fc.random_alignments(MB, enc.activity_cov(0), 2, 400, 1)
        nB = fc.random_alignments(MA, enc.activity_cov(1), 2, 400, 2)
        nul = fc.pair_null(nA, nB, "a", "b", k, np.random.default_rng(0))
        assert a[("a", "a")] > 0.9 and a[("b", "b")] > 0.9
        if shared:
            assert a[("a", "b")] > 0.9 and a[("a", "b")] > np.percentile(nul, 99)
        else:
            assert a[("a", "b")] < 0.05 and a[("a", "b")] < np.percentile(nul, 1)

    def test_alignment_index_bounds(self):
        rng = np.random.default_rng(0)
        M = rng.standard_normal((3, 20))
        U, ev = fc.top_subspace(M, 3)
        assert fc.alignment(M, U, ev) == pytest.approx(1.0)
        Qp = np.linalg.qr(np.c_[U, rng.standard_normal((20, 3))])[0][:, 3:]
        assert fc.alignment(M, Qp, ev) == pytest.approx(0.0, abs=1e-10)


class TestSubpopulations:
    def _profiles(self, specialised: bool, n=300, G=4, seed=0):
        rng = np.random.default_rng(seed)
        if specialised:
            true = np.zeros((n, G))
            true[np.arange(n), rng.integers(0, G, n)] = rng.gamma(2, 0.01, n)
        else:
            true = np.tile(rng.gamma(2, 0.01, (n, 1)), (1, G)) * rng.uniform(0.7, 1.3, (n, G))
        noise = 0.002
        return (true + noise * rng.standard_normal((n, G)), true + noise * rng.standard_normal((n, G)),
                rng.integers(0, 5, n))

    def test_specialised_population_is_detected(self):
        DA, DB, st = self._profiles(True)
        r = fc.subpopulation_tests(DA, DB, list("abcd"), st, 300, 0)
        assert r["specialisation"] > np.percentile(r["specialisation_null"], 99)
        assert all(v["rho"] < v["null_mean"] for v in r["sharing"].values())

    def test_mixed_population_is_below_null(self):
        DA, DB, st = self._profiles(False)
        r = fc.subpopulation_tests(DA, DB, list("abcd"), st, 300, 0)
        assert r["specialisation"] < np.percentile(r["specialisation_null"], 1)
        assert all(v["p"] < 0.01 and v["rho"] > 0 for v in r["sharing"].values())

    def test_independent_profiles_are_calibrated(self):
        rng = np.random.default_rng(5)
        ps = []
        for rep in range(40):
            D = rng.gamma(2, 0.01, (200, 3))
            DA, DB = D + 0.003 * rng.standard_normal(D.shape), D + 0.003 * rng.standard_normal(D.shape)
            r = fc.subpopulation_tests(DA, DB, list("abc"), rng.integers(0, 5, 200), 200, rep)
            ps.append(r["p_specialisation"])
        ps = np.array(ps)
        assert 0.0 <= (ps < 0.1).mean() < 0.25


class TestBases:
    def test_event_kernels_and_boxcar(self):
        F = fc.event_kernels(np.array([50]), 100, -10, 15, 6)
        assert F.shape == (100, 6)
        assert F[:40].sum() == 0 and F[65:].sum() == 0 and F[40:65].sum() > 0
        b = fc.boxcar(np.array([10, 12]), 30, -5, 10)
        assert b.sum() == 17 and b.max() == 1

    def test_lagged_direction(self):
        v = np.arange(10.0)
        L = fc.lagged(v, (-1, 0, 1))
        assert L[5, 0] == 6 and L[5, 1] == 5 and L[5, 2] == 4


# --- smoothing sensitivity (σ on the binned counts, before sqrt / z-score)

def test_gaussian_smooth_matches_kernel_and_keeps_constants():
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(0)
    C = rng.poisson(2.0, (400, 3)).astype(float)
    S = fc.gaussian_smooth(C, 2.5)
    mid = slice(20, -20)                       # beyond 4 sigma of either end: plain convolution
    np.testing.assert_allclose(S[mid], gaussian_filter1d(C, 2.5, axis=0, mode="constant")[mid])
    np.testing.assert_allclose(fc.gaussian_smooth(np.full((50, 2), 3.0), 2.5), 3.0)   # ends not pulled to 0
    np.testing.assert_allclose(fc.gaussian_smooth(C, 0), C)
    assert S[mid].var(0).max() < C.var(0).min()       # it does smooth
    assert np.isclose(S.sum(), C.sum(), rtol=0.02)


def test_gaussian_smooth_is_symmetric_in_time():
    C = np.zeros((101, 1))
    C[50] = 1.0
    S = fc.gaussian_smooth(C, 1.25)[:, 0]
    np.testing.assert_allclose(S, S[::-1])
    assert S.argmax() == 50


def test_run_smoothing_bookkeeping_is_separate_from_primary():
    from analysis.feature_manifolds import run_feature_manifolds as r
    assert r.family_names(0) == (r.FAM_ENC, r.FAM_GEO)
    e25, g25 = r.family_names(0.25)
    e50, g50 = r.family_names(0.5)
    assert len({r.FAM_ENC, r.FAM_GEO, e25, g25, e50, g50}) == 6
    assert r.out_dir(0) == r.OUT and r.out_dir(0.25) != r.out_dir(0.5)
    rat = r.RATS[0]
    assert r._cache("fmresult", rat, 0.25) != r._cache("fmresult", rat, 0)
    assert r._cache("fmdesign", rat, 0.25) == r._cache("fmdesign", rat)       # the design is shared
