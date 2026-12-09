"""Core of the feature-manifold analysis: joint encoding model, unique variance per
feature group, a fast circular-shift null, cross-validated subspace alignment and
the subpopulation (specialisation / sharing) statistics.

Everything is pure numpy on arrays: ``X`` (bins x features, valid bins only,
columns already standardised), ``groups`` (name -> column indices into ``X``) and
``Y`` (bins x units). No data loading here.

Design (decisions 2026-12-07, ``~/.claude/plans/feature-manifolds.md``):

* **Folds.** The valid bins are cut into ``n_blocks`` contiguous blocks. Each block
  keeps a head, a core and a tail segment; head and tail are the ``purge`` bins at
  its edges. Full CV is leave-one-block-out, and its training set drops the tail of
  the block before and the head of the block after. The halves A (even blocks) and
  B (odd blocks) use cores only. Their within-half CV is leave-one-block-out over
  the half's own blocks, which are never time-adjacent.
* **Sufficient statistics.** Every model is fitted from per-segment sums (n, sum x,
  sum y, XᵀX, XᵀY, sum y²). A reduced model is therefore a sub-block of the full
  model's sums. A shifted group replaces only that group's rows and columns.
* **Ridge.** Features are standardised globally and an intercept is fitted by
  centring on the training means. Each unit gets the alpha in ``ALPHAS`` with the
  smallest pooled out-of-fold SSE. The same selection is repeated for every null
  draw and every reduced model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ALPHAS = (1.0, 10.0, 1e2, 1e3, 1e4, 1e5)


def mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """``A @ B`` in float64 through torch's BLAS.

    numpy in this environment (1.26.4 built for Python 3.14) has no optimised BLAS:
    a 2000^3 product takes 20 s there and 0.1 s here. torch accepts strided views
    (slices, transposes) without copying.
    """
    return (torch.from_numpy(np.asarray(A, np.float64)) @ torch.from_numpy(np.asarray(B, np.float64))).numpy()


# ---------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------

def raised_cosine(n_lags: int, n_basis: int) -> np.ndarray:
    """``(n_lags, n_basis)`` raised-cosine bumps with evenly spaced centres."""
    lag = np.arange(n_lags, dtype=float)
    c = np.linspace(0, n_lags - 1, n_basis)
    d = (c[1] - c[0]) if n_basis > 1 else float(n_lags)
    x = np.clip((lag[:, None] - c[None, :]) * np.pi / (2 * d), -np.pi, np.pi)
    return 0.5 * (1 + np.cos(x))


def event_kernels(onset_bins: np.ndarray, n_bins: int, lag_lo: int, lag_hi: int,
                  n_basis: int) -> np.ndarray:
    """``(n_bins, n_basis)``: each onset adds the basis at lags ``lag_lo .. lag_hi - 1``."""
    B = raised_cosine(lag_hi - lag_lo, n_basis)
    F = np.zeros((n_bins, n_basis))
    lags = lag_lo + np.arange(B.shape[0])
    for o in np.asarray(onset_bins, int):
        t = o + lags
        ok = (t >= 0) & (t < n_bins)
        F[t[ok]] += B[ok]
    return F


def boxcar(onset_bins: np.ndarray, n_bins: int, lo: int, hi: int) -> np.ndarray:
    """Indicator of ``[onset + lo, onset + hi)`` for any onset (overlaps stay 1)."""
    f = np.zeros(n_bins)
    for o in np.asarray(onset_bins, int):
        a, b = max(o + lo, 0), min(o + hi, n_bins)
        if b > a:
            f[a:b] = 1.0
    return f


def rbf(x: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((np.asarray(x, float)[:, None] - centers[None, :]) / sigma) ** 2)


def rbf_grid_2d(x: np.ndarray, y: np.ndarray, nx: int, ny: int,
                q: Tuple[float, float] = (1, 99)) -> np.ndarray:
    """Tensor-product Gaussian bumps on an ``nx`` x ``ny`` grid spanning the q-range."""
    ok = np.isfinite(x) & np.isfinite(y)
    xl, xh = np.percentile(x[ok], q)
    yl, yh = np.percentile(y[ok], q)
    cx, cy = np.linspace(xl, xh, nx), np.linspace(yl, yh, ny)
    sx = (cx[1] - cx[0]) if nx > 1 else (xh - xl)
    sy = (cy[1] - cy[0]) if ny > 1 else (yh - yl)
    Fx, Fy = rbf(x, cx, sx), rbf(y, cy, sy)
    return (Fx[:, :, None] * Fy[:, None, :]).reshape(len(x), nx * ny)


def bspline_basis(n_bins: int, every_bins: int, k: int = 3) -> np.ndarray:
    """Cubic B-spline basis over bin index, one interior knot per ``every_bins``."""
    from scipy.interpolate import BSpline
    n_int = max(1, int(np.ceil(n_bins / every_bins)))
    inner = np.linspace(0, n_bins - 1, n_int + 1)
    t = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
    return BSpline.design_matrix(np.arange(n_bins, dtype=float), t, k).toarray()


def lagged(M: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """``(n, k * len(lags))``: ``M`` shifted by each lag (NaN-padded); lag > 0 = past."""
    M = np.atleast_2d(np.asarray(M, float).T).T
    n, k = M.shape
    out = np.full((n, k * len(lags)), np.nan)
    for i, L in enumerate(lags):
        sl = out[:, i * k:(i + 1) * k]
        if L > 0:
            sl[L:] = M[:n - L]
        elif L < 0:
            sl[:L] = M[-L:]
        else:
            sl[:] = M
    return out


def gaussian_smooth(C: np.ndarray, sigma_bins: float, truncate: float = 4.0) -> np.ndarray:
    """Smooth ``C`` (bins x units) along time with a symmetric Gaussian of ``sigma_bins``.

    Normalised at the ends (each output bin divides by the kernel mass inside the
    array), so a constant stays constant and the edges are not pulled toward zero.
    ``sigma_bins <= 0`` returns a float copy.
    """
    C = np.asarray(C, np.float64)
    if sigma_bins <= 0:
        return C.copy()
    from scipy.ndimage import gaussian_filter1d
    num = gaussian_filter1d(C, sigma_bins, axis=0, mode="constant", cval=0.0, truncate=truncate)
    den = gaussian_filter1d(np.ones(C.shape[0]), sigma_bins, mode="constant", cval=0.0, truncate=truncate)
    return num / den.reshape((-1,) + (1,) * (C.ndim - 1))


def rolling_nanmedian(v: np.ndarray, w: int) -> np.ndarray:
    import pandas as pd
    return pd.Series(v).rolling(w, center=True, min_periods=max(1, w // 4)).median().to_numpy()


def rolling_nanmean(v: np.ndarray, w: int) -> np.ndarray:
    import pandas as pd
    return pd.Series(v).rolling(w, center=True, min_periods=max(1, w // 4)).mean().to_numpy()


def rest_indicator(v: np.ndarray, seed: int = 0) -> np.ndarray:
    """Posterior > .5 of the low-mean component of a 2-GMM on the finite values of ``v``."""
    from sklearn.mixture import GaussianMixture
    ok = np.isfinite(v)
    g = GaussianMixture(2, random_state=seed).fit(v[ok, None])
    lo = int(np.argmin(g.means_.ravel()))
    out = np.full(v.shape, np.nan)
    out[ok] = (g.predict_proba(v[ok, None])[:, lo] > 0.5).astype(float)
    return out


# ---------------------------------------------------------------------------
# Sufficient statistics
# ---------------------------------------------------------------------------

@dataclass
class Sums:
    n: float
    sx: np.ndarray        # (p,)
    sy: np.ndarray        # (N,)
    Sxx: np.ndarray       # (p, p)
    Sxy: np.ndarray       # (p, N)
    syy: np.ndarray       # (N,)

    def __add__(self, o):
        return Sums(self.n + o.n, self.sx + o.sx, self.sy + o.sy, self.Sxx + o.Sxx,
                    self.Sxy + o.Sxy, self.syy + o.syy)

    def __sub__(self, o):
        return Sums(self.n - o.n, self.sx - o.sx, self.sy - o.sy, self.Sxx - o.Sxx,
                    self.Sxy - o.Sxy, self.syy - o.syy)


def _sums(X: np.ndarray, Y: np.ndarray) -> Sums:
    return Sums(float(X.shape[0]), X.sum(0), Y.sum(0), mm(X.T, X), mm(X.T, Y), (Y ** 2).sum(0))


def _total(parts: Sequence[Sums]) -> Sums:
    out = parts[0]
    for s in parts[1:]:
        out = out + s
    return out


def _fold_sse(tr: Sums, te: Sums, cols: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
    """``(n_alpha, N)`` test SSE of ridge fits on ``tr`` restricted to ``cols``."""
    n, nt = tr.n, te.n
    yb = tr.sy / n
    yy = te.syy - 2 * yb * te.sy + nt * yb ** 2
    out = np.empty((len(alphas), yb.size))
    if cols.size == 0:
        out[:] = yy
        return out
    ix = np.ix_(cols, cols)
    m = tr.sx[cols] / n
    G = tr.Sxx[ix] - n * np.outer(m, m)
    R = tr.Sxy[cols] - n * np.outer(m, yb)
    tx = te.sx[cols]
    H = te.Sxx[ix] - np.outer(tx, m) - np.outer(m, tx) + nt * np.outer(m, m)
    Q = te.Sxy[cols] - np.outer(tx, yb) - np.outer(m, te.sy) + nt * np.outer(m, yb)
    lam, V = np.linalg.eigh(G)
    lam = np.clip(lam, 0, None)
    Z, Qv, Hv = mm(V.T, R), mm(V.T, Q), V.T @ H @ V
    for k, a in enumerate(alphas):
        Wv = Z / (lam + a)[:, None]
        out[k] = yy - 2 * (Wv * Qv).sum(0) + (Wv * mm(Hv, Wv)).sum(0)
    return out


def _fit(tr: Sums, cols: np.ndarray, alpha_per_unit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ridge weights ``(len(cols), N)`` and training feature means, one alpha per unit."""
    n = tr.n
    m = tr.sx[cols] / n
    yb = tr.sy / n
    G = tr.Sxx[np.ix_(cols, cols)] - n * np.outer(m, m)
    R = tr.Sxy[cols] - n * np.outer(m, yb)
    lam, V = np.linalg.eigh(G)
    lam = np.clip(lam, 0, None)
    Z = mm(V.T, R)
    W = np.empty_like(R)
    for a in np.unique(alpha_per_unit):
        u = alpha_per_unit == a
        W[:, u] = mm(V, Z[:, u] / (lam + a)[:, None])
    return W, m


class Encoder:
    """Block-structured sufficient statistics of one recording's design and targets."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, groups: Dict[str, np.ndarray],
                 nuisance: np.ndarray, n_blocks: int = 10, purge: int = 150,
                 alphas: Sequence[float] = ALPHAS):
        self.X = np.ascontiguousarray(X, float)
        self.Y = np.ascontiguousarray(Y, float)
        self.groups = {g: np.asarray(c, int) for g, c in groups.items()}
        self.nuisance = np.asarray(nuisance, int)
        self.alphas = tuple(alphas)
        self.n, self.p = self.X.shape
        self.N = self.Y.shape[1]
        self.n_blocks, self.purge = n_blocks, purge
        edges = np.linspace(0, self.n, n_blocks + 1).astype(int)
        if np.diff(edges).min() <= 2 * purge + 10:
            raise ValueError("blocks too short for the purge")
        self.edges = edges
        self.segs = []                                       # (block, part, slice)
        for j in range(n_blocks):
            a, b = edges[j], edges[j + 1]
            self.segs += [(j, "head", slice(a, a + purge)), (j, "core", slice(a + purge, b - purge)),
                          (j, "tail", slice(b - purge, b))]
        self.S = self._segment_sums(self.X)
        self.all_cols = np.arange(self.p)
        self.half_of = np.array([j % 2 for j in range(n_blocks)])     # 0 = A, 1 = B

    # -- segment bookkeeping
    def _segment_sums(self, X: np.ndarray) -> Dict[Tuple[int, str], Sums]:
        return {(j, part): _sums(X[sl], self.Y[sl]) for j, part, sl in self.segs}

    def _block(self, S, j):
        return S[(j, "head")] + S[(j, "core")] + S[(j, "tail")]

    def folds_full(self, S) -> List[Tuple[Sums, Sums]]:
        blocks = [self._block(S, j) for j in range(self.n_blocks)]
        tot = _total(blocks)
        out = []
        for j in range(self.n_blocks):
            tr = tot - blocks[j]
            if j > 0:
                tr = tr - S[(j - 1, "tail")]
            if j < self.n_blocks - 1:
                tr = tr - S[(j + 1, "head")]
            out.append((tr, blocks[j]))
        return out

    def half_rows(self, S, h: int) -> Sums:
        return _total([S[(j, "core")] for j in range(self.n_blocks) if self.half_of[j] == h])

    def folds_half(self, S, h: int) -> List[Tuple[Sums, Sums]]:
        js = [j for j in range(self.n_blocks) if self.half_of[j] == h]
        tot = self.half_rows(S, h)
        return [(tot - S[(j, "core")], S[(j, "core")]) for j in js]

    @staticmethod
    def _sst(folds) -> np.ndarray:
        te = _total([t for _, t in folds])
        return te.syy - te.sy ** 2 / te.n

    # -- models
    def model_cols(self, drop: Optional[str] = None) -> np.ndarray:
        keep = [self.nuisance] + [c for g, c in self.groups.items() if g != drop]
        return np.sort(np.concatenate(keep))

    def cv_r2(self, folds, cols, alpha_idx: Optional[np.ndarray] = None
              ) -> Tuple[np.ndarray, np.ndarray]:
        """Pooled out-of-fold R² per unit; alpha chosen per unit unless ``alpha_idx`` given."""
        sse = sum(_fold_sse(tr, te, cols, self.alphas) for tr, te in folds)
        sst = self._sst(folds)
        r2 = 1 - sse / sst
        if alpha_idx is None:
            alpha_idx = r2.argmax(0)
        return r2[alpha_idx, np.arange(self.N)], alpha_idx

    def unique_r2(self) -> Dict[str, object]:
        """Full-CV R² of the full model, every drop-one model and the nuisance-only model."""
        folds = self.folds_full(self.S)
        full, a_full = self.cv_r2(folds, self.model_cols())
        out = {"r2_full": full, "alpha_full": a_full, "r2_drop": {}, "alpha_drop": {},
               "delta": {}}
        for g in self.groups:
            r, a = self.cv_r2(folds, self.model_cols(drop=g))
            out["r2_drop"][g], out["alpha_drop"][g] = r, a
            out["delta"][g] = full - r
        out["r2_nuisance"] = self.cv_r2(folds, self.nuisance)[0]
        return out

    def half_unique_r2(self, alpha_full: np.ndarray, alpha_drop: Dict[str, np.ndarray]
                       ) -> Dict[int, Dict[str, np.ndarray]]:
        """Within-half CV ΔR² per group, with the full-CV alphas held fixed."""
        out = {}
        for h in (0, 1):
            folds = self.folds_half(self.S, h)
            full, _ = self.cv_r2(folds, self.model_cols(), alpha_full)
            out[h] = {g: full - self.cv_r2(folds, self.model_cols(drop=g), alpha_drop[g])[0]
                      for g in self.groups}
        return out

    # -- shift null
    def shifted_sums(self, g: str, shift: int) -> Dict[Tuple[int, str], Sums]:
        """Segment sums with group ``g``'s rows circularly shifted by ``shift`` bins."""
        gc = self.groups[g]
        Xg = np.roll(self.X[:, gc], shift, axis=0)
        out = {}
        for j, part, sl in self.segs:
            s = self.S[(j, part)]
            Xs, Ys, Gs = self.X[sl], self.Y[sl], Xg[sl]
            sx = s.sx.copy()
            sx[gc] = Gs.sum(0)
            Sxx = s.Sxx.copy()
            cross = mm(Xs.T, Gs)                               # (p, p_g)
            Sxx[:, gc] = cross
            Sxx[gc, :] = cross.T
            Sxx[np.ix_(gc, gc)] = mm(Gs.T, Gs)
            Sxy = s.Sxy.copy()
            Sxy[gc] = mm(Gs.T, Ys)
            out[(j, part)] = Sums(s.n, sx, s.sy, Sxx, Sxy, s.syy)
        return out

    def shift_null(self, g: str, shifts: Sequence[int], r2_drop: np.ndarray) -> np.ndarray:
        """``(n_shift, N)`` null ΔR²: full model with ``g`` shifted, minus the drop-g model."""
        cols = self.model_cols()
        out = np.empty((len(shifts), self.N))
        for i, s in enumerate(shifts):
            r2, _ = self.cv_r2(self.folds_full(self.shifted_sums(g, int(s))), cols)
            out[i] = r2 - r2_drop
        return out

    # -- subspaces
    def group_factors(self, h: int, alpha_full: np.ndarray) -> Dict[str, np.ndarray]:
        """Per group, ``M_g`` (p_g x N) with ``M_gᵀ M_g`` = the unique predicted covariance
        per bin of the full model fitted on half ``h`` (``None``: all core rows)."""
        tr = self.half_rows(self.S, h) if h in (0, 1) else \
            self.half_rows(self.S, 0) + self.half_rows(self.S, 1)
        cols = self.model_cols()
        W, m = _fit(tr, cols, np.asarray(self.alphas)[alpha_full])
        pos = {c: i for i, c in enumerate(cols)}
        Gc = (tr.Sxx[np.ix_(cols, cols)] - tr.n * np.outer(m, m)) / tr.n
        out = {}
        for g, gc in self.groups.items():
            ig = np.array([pos[c] for c in gc])
            io = np.setdiff1d(np.arange(cols.size), ig)
            Sgg = Gc[np.ix_(ig, ig)]
            if io.size:
                Sgo = Gc[np.ix_(ig, io)]
                Soo = Gc[np.ix_(io, io)] + 1e-8 * np.eye(io.size)
                Sgg = Sgg - Sgo @ np.linalg.solve(Soo, Sgo.T)
            e, Q = np.linalg.eigh((Sgg + Sgg.T) / 2)
            e = np.clip(e, 0, None)
            out[g] = (np.sqrt(e)[:, None] * Q.T) @ W[ig]
        return out

    def activity_cov(self, h: int) -> np.ndarray:
        """Covariance per bin of Y residualised on the nuisance columns, half ``h``."""
        js = [j for j in range(self.n_blocks) if self.half_of[j] == h]
        rows = np.concatenate([np.arange(self.n)[self.segs[3 * j + 1][2]] for j in js])
        Yh, Xh = self.Y[rows], self.X[np.ix_(rows, self.nuisance)]
        Xh = np.c_[np.ones(len(rows)), Xh]
        B = np.linalg.solve(mm(Xh.T, Xh) + 1e-9 * np.eye(Xh.shape[1]), mm(Xh.T, Yh))
        Rh = Yh - mm(Xh, B)
        return mm(Rh.T, Rh) / len(rows)


# ---------------------------------------------------------------------------
# Subspace geometry
# ---------------------------------------------------------------------------

def top_subspace(M: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``k`` right singular vectors of ``M`` (N x k) and all eigenvalues of ``MᵀM``."""
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:k].T, s ** 2


def n_dims(M: np.ndarray, frac: float = 0.8, k_max: int = 10) -> int:
    ev = np.linalg.svd(M, compute_uv=False) ** 2
    if ev.sum() <= 0:
        return 1
    k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), frac) + 1)
    return int(max(1, min(k, k_max, M.shape[0])))


def alignment(M: np.ndarray, U: np.ndarray, ev: Optional[np.ndarray] = None) -> float:
    """Fraction of ``C = MᵀM`` variance inside span(U), over the most any dim(U)-subspace holds."""
    if ev is None:
        ev = np.linalg.svd(M, compute_uv=False) ** 2
    k = U.shape[1]
    den = ev[:k].sum()
    return float(((M @ U) ** 2).sum() / den) if den > 0 else np.nan


def random_alignments(Ms: Dict[str, np.ndarray], cov: np.ndarray, k_max: int, n_draw: int,
                      seed: int, batch: int = 500) -> Dict[str, np.ndarray]:
    """Null alignments of each ``M_g`` into random subspaces drawn from ``cov``.

    Elsayed et al. (2016): directions ``E D^½ z``, orthonormalised; one draw of
    ``k_max`` directions gives nested subspaces for every ``k <= k_max``. Returns
    ``{g: (n_draw, k_max)}`` with column ``k - 1`` the alignment into ``k`` dims.
    """
    d, E = np.linalg.eigh((cov + cov.T) / 2)
    A = torch.from_numpy(E * np.sqrt(np.clip(d, 0, None))[None, :])
    gen = torch.Generator().manual_seed(int(seed))
    N = cov.shape[0]
    den = {}
    for g, M in Ms.items():
        ev = np.linalg.svd(M, compute_uv=False) ** 2
        den[g] = np.cumsum(np.r_[ev, np.zeros(max(0, k_max - ev.size))][:k_max])
    Mt = {g: torch.from_numpy(np.asarray(M, np.float64)) for g, M in Ms.items()}
    out = {g: np.empty((n_draw, k_max)) for g in Ms}
    for i0 in range(0, n_draw, batch):
        b = min(batch, n_draw - i0)
        Z = torch.randn((b, N, k_max), generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(A @ Z)                                   # (b, N, k_max)
        for g, M in Mt.items():
            num = np.cumsum(((M @ Q) ** 2).sum(1).numpy(), axis=1)      # (b, k_max)
            out[g][i0:i0 + b] = np.where(den[g] > 0, num / np.where(den[g] > 0, den[g], 1), np.nan)
    return out


def principal_angles_deg(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def cv_alignment(MA: Dict[str, np.ndarray], MB: Dict[str, np.ndarray], k: Dict[str, int]
                 ) -> Dict[Tuple[str, str], float]:
    """Cross-half alignment for every ordered pair, incl. g with itself (the ceiling).

    ``a_cv(g, h)`` = mean of a(C_g^A -> U_h^B), a(C_g^B -> U_h^A), a(C_h^A -> U_g^B),
    a(C_h^B -> U_g^A); ``a_cv(g, g)`` = mean of a(C_g^A -> U_g^B), a(C_g^B -> U_g^A).
    """
    U = {h: {g: top_subspace(M[g], k[g])[0] for g in M} for h, M in ((0, MA), (1, MB))}
    ev = {h: {g: np.linalg.svd(M[g], compute_uv=False) ** 2 for g in M} for h, M in ((0, MA), (1, MB))}
    M = {0: MA, 1: MB}

    def a(h, g, hh):           # C_g from half h into U_hh from the other half
        return alignment(M[h][g], U[1 - h][hh], ev[h][g])

    out = {}
    names = list(MA)
    for i, g in enumerate(names):
        out[(g, g)] = 0.5 * (a(0, g, g) + a(1, g, g))
        for hh in names[i + 1:]:
            out[(g, hh)] = 0.25 * (a(0, g, hh) + a(1, g, hh) + a(0, hh, g) + a(1, hh, g))
    return out


def pair_null(nullA: Dict[str, np.ndarray], nullB: Dict[str, np.ndarray], g: str, h: str,
              k: Dict[str, int], rng) -> np.ndarray:
    """Null of ``a_cv(g, h)``: each of its four terms with an independent random subspace.

    ``nullA[g]`` holds alignments of C_g^B into random subspaces drawn from half A's
    covariance, ``nullB[g]`` those of C_g^A into half B's.
    """
    n = nullA[g].shape[0]
    t = [nullB[g][rng.permutation(n), k[h] - 1], nullA[g][rng.permutation(n), k[h] - 1],
         nullB[h][rng.permutation(n), k[g] - 1], nullA[h][rng.permutation(n), k[g] - 1]]
    return np.mean(t, axis=0)


# ---------------------------------------------------------------------------
# Subpopulations
# ---------------------------------------------------------------------------

def _norm_cols(D: np.ndarray) -> np.ndarray:
    c = np.clip(D, 0, None)
    s = c.sum(0)
    return c / np.where(s > 0, s, 1)


def specialisation(DA: np.ndarray, DB: np.ndarray) -> float:
    """Cross-half specialisation of units' unique-variance profiles, in [1/G, 1].

    Columns (groups) are normalised to unit total. Each unit's preferred group comes
    from one half and its mass in that group from the other; summed over units, the
    result is divided by G and averaged over both directions. One group per unit
    gives 1; identical profiles give 1/G.
    """
    G = DA.shape[1]
    nA, nB = _norm_cols(DA), _norm_cols(DB)
    vals = []
    for P, Q in ((nA, nB), (nB, nA)):
        use = P.sum(1) > 0
        vals.append(Q[np.flatnonzero(use), P[use].argmax(1)].sum() / G)
    return float(np.mean(vals))


def _ranks_within(v: np.ndarray, strata: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    r = np.empty(v.size)
    for s in np.unique(strata):
        i = strata == s
        r[i] = (rankdata(v[i]) - 0.5) / i.sum() - 0.5
    return r


def sharing(DA_g, DB_g, DA_h, DB_h, strata) -> float:
    """Cross-half within-stratum Spearman correlation between groups' unique variance."""
    def rho(a, b):
        ra, rb = _ranks_within(a, strata), _ranks_within(b, strata)
        return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return 0.5 * (rho(DA_g, DB_h) + rho(DB_g, DA_h))


def strata_permutation(strata: np.ndarray, rng) -> np.ndarray:
    idx = np.arange(strata.size)
    out = idx.copy()
    for s in np.unique(strata):
        i = idx[strata == s]
        out[i] = rng.permutation(i)
    return out


def subpopulation_tests(DA: np.ndarray, DB: np.ndarray, names: Sequence[str], strata: np.ndarray,
                        n_perm: int, seed: int) -> Dict[str, object]:
    """Specialisation and pairwise sharing with a within-stratum column-permutation null.

    Each group's column is permuted across units within firing-rate strata, with the
    same permutation in both halves. That keeps each group's marginal distribution and
    the A/B pairing of every (unit, group) cell, and breaks the pairing across groups.
    """
    rng = np.random.default_rng(seed)
    G = len(names)
    obs_s = specialisation(DA, DB)
    pairs = [(i, j) for i in range(G) for j in range(i + 1, G)]
    obs_r = {(i, j): sharing(DA[:, i], DB[:, i], DA[:, j], DB[:, j], strata) for i, j in pairs}
    # ranks are invariant to a within-stratum permutation of the same column, so precompute
    RA = np.column_stack([_ranks_within(DA[:, i], strata) for i in range(G)])
    RB = np.column_stack([_ranks_within(DB[:, i], strata) for i in range(G)])
    nA, nB = np.sqrt((RA ** 2).sum(0)), np.sqrt((RB ** 2).sum(0))
    null_s = np.empty(n_perm)
    null_r = {pq: np.empty(n_perm) for pq in pairs}
    for t in range(n_perm):
        perm = [strata_permutation(strata, rng) for _ in range(G)]
        PA = np.column_stack([DA[perm[i], i] for i in range(G)])
        PB = np.column_stack([DB[perm[i], i] for i in range(G)])
        null_s[t] = specialisation(PA, PB)
        qa = np.column_stack([RA[perm[i], i] for i in range(G)])
        qb = np.column_stack([RB[perm[i], i] for i in range(G)])
        for i, j in pairs:
            null_r[(i, j)][t] = 0.5 * ((qa[:, i] * qb[:, j]).sum() / (nA[i] * nB[j])
                                      + (qb[:, i] * qa[:, j]).sum() / (nB[i] * nA[j]))
    from analysis.cell_type_network.manifolds import p_two_sided
    return {"specialisation": obs_s, "specialisation_null": null_s,
            "p_specialisation": p_two_sided(obs_s, null_s),
            "sharing": {(names[i], names[j]): {"rho": obs_r[(i, j)],
                                               "null_mean": float(null_r[(i, j)].mean()),
                                               "null_sd": float(null_r[(i, j)].std()),
                                               "p": p_two_sided(obs_r[(i, j)], null_r[(i, j)])}
                        for i, j in pairs}}


def p_upper(obs: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= obs - 1e-15)) / (1 + null.size))
