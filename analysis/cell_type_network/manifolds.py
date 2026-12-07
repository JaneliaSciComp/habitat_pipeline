"""Part 3: behavioural subspaces and RS-up / FS-down within them (pure functions).

Decisions (Misha, 2026-12-07):

* **Primary (b):** "RS up / FS down" is an *event-locked rate change*: the mean
  rate in ``RESP`` after an event onset minus the mean rate in ``BASE`` before
  it (baseline [-2, -1] s; onsets can be off by a second). Per unit this is
  standardised by the unit's own SD of binned rate, and the test statistic is
  the rate-stratified RS-minus-FS difference of those standardised changes.
* **Descriptive (a):** subspaces and loadings. Each continuous variable gets a
  cross-validated ridge decoder (blocked folds with a purge gap); each event
  family gets the top PCs of its event-locked mean response. The angles between
  these subspaces and each unit's loading (its correlation with the variable)
  are reported, never tested.
* **Movement control:** each unit's binned rate is regressed on lagged movement
  covariates (APT speed in cohort 7, IMU in cohort 9) with out-of-fold
  predictions, and the event-locked change is computed on the residual. The raw
  change is reported beside it.
* **Null:** one random circular shift of all onsets of a family at once, inside
  the recording window, so inter-event structure and every unit's
  autocorrelation are kept and only the alignment between events and spikes is
  broken. Add-one p-values.
* **Network test:** for FS->RS pairs, the correlation across events of the
  presynaptic FS unit's change with the RS unit's change, for connected pairs
  (a strict, split-excluded inhibitory edge) against unconnected eligible pairs
  in the same stratum (same presynaptic FS unit, distance bin and
  target-rate bin). Connection
  labels are permuted within strata for the null.

Assumptions: signals are on one uniform bin grid starting at ``t0`` with width
``dt``; onsets are on the ephys clock in seconds; unit types are 'FS', 'RS' or
anything else (ignored).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

RESP = (0.0, 1.0)
BASE = (-2.0, -1.0)
DT = 0.1


# ---------------------------------------------------------------------------
# Event-locked changes
# ---------------------------------------------------------------------------

def _cumsum0(Y: np.ndarray) -> np.ndarray:
    """Cumulative sum over bins with a leading zero row; NaN bins count as 0."""
    return np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(np.nan_to_num(Y), axis=0)])


def window_index(onsets: np.ndarray, t0: float, dt: float, win: Tuple[float, float]
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Bin index range ``[lo, hi)`` per onset for ``[onset + win[0], onset + win[1])``."""
    lo = np.round((np.asarray(onsets) + win[0] - t0) / dt).astype(np.int64)
    n = int(round((win[1] - win[0]) / dt))
    return lo, lo + n


def event_changes(cs: np.ndarray, onsets: np.ndarray, t0: float, dt: float,
                  resp: Tuple[float, float] = RESP, base: Tuple[float, float] = BASE
                  ) -> np.ndarray:
    """``(n_events, n_units)`` mean signal in ``resp`` minus mean in ``base``.

    ``cs`` is :func:`_cumsum0` of the binned signal (rates or residual rates).
    """
    rl, rh = window_index(onsets, t0, dt, resp)
    bl, bh = window_index(onsets, t0, dt, base)
    r = (cs[rh] - cs[rl]) / (rh - rl)[:, None]
    b = (cs[bh] - cs[bl]) / (bh - bl)[:, None]
    return r - b


def valid_onsets(onsets: np.ndarray, t0: float, dt: float, n_bins: int,
                 valid_bins: Optional[np.ndarray] = None, min_cover: float = 0.8,
                 resp: Tuple[float, float] = RESP, base: Tuple[float, float] = BASE
                 ) -> np.ndarray:
    """Onsets whose two windows fit in the grid and, given ``valid_bins``, are at
    least ``min_cover`` covered by valid bins (e.g. tracked frames)."""
    onsets = np.asarray(onsets, float)
    rl, rh = window_index(onsets, t0, dt, resp)
    bl, bh = window_index(onsets, t0, dt, base)
    ok = (np.minimum(rl, bl) >= 0) & (np.maximum(rh, bh) <= n_bins)
    if valid_bins is not None:
        cv = np.concatenate([[0], np.cumsum(np.asarray(valid_bins, float))])
        for lo, hi in ((rl, rh), (bl, bh)):
            lo_c, hi_c = np.clip(lo, 0, n_bins), np.clip(hi, 0, n_bins)
            frac = (cv[hi_c] - cv[lo_c]) / np.maximum(hi - lo, 1)
            ok &= frac >= min_cover
    return ok


def dedupe_onsets(onsets: np.ndarray, min_gap_s: float = 1.0) -> np.ndarray:
    """Sorted unique onsets, dropping any within ``min_gap_s`` of the last kept one."""
    out = []
    for t in np.sort(np.asarray(onsets, float)):
        if not out or t - out[-1] >= min_gap_s:
            out.append(t)
    return np.asarray(out)


def rate_strata(rates: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Quantile bins of firing rate (0..n_bins-1) over the units given."""
    r = np.asarray(rates, float)
    edges = np.quantile(r, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(r, edges)


def stratified_contrast(m: np.ndarray, types: np.ndarray, strata: np.ndarray
                        ) -> Dict[str, float]:
    """Rate-stratified RS - FS difference of per-unit values ``m``.

    Within each stratum holding both types the difference of means is weighted by
    ``n_RS * n_FS / (n_RS + n_FS)``; strata with one type only drop out. Also the
    plain means of each type (over the units that entered a stratum).
    """
    types = np.asarray(types, dtype=object)
    num = den = 0.0
    keep = np.zeros(m.shape[-1], bool)
    for s in np.unique(strata):
        rs = (strata == s) & (types == "RS") & np.isfinite(m)
        fs = (strata == s) & (types == "FS") & np.isfinite(m)
        nr, nf = rs.sum(), fs.sum()
        if nr == 0 or nf == 0:
            continue
        w = nr * nf / (nr + nf)
        num += w * (m[rs].mean() - m[fs].mean())
        den += w
        keep |= rs | fs
    out = {"contrast": num / den if den else np.nan,
           "mean_RS": float(m[keep & (types == "RS")].mean()) if (keep & (types == "RS")).any() else np.nan,
           "mean_FS": float(m[keep & (types == "FS")].mean()) if (keep & (types == "FS")).any() else np.nan,
           "n_RS": int((keep & (types == "RS")).sum()), "n_FS": int((keep & (types == "FS")).sum())}
    return out


def _stratified_contrast_many(M: np.ndarray, types: np.ndarray, strata: np.ndarray
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`stratified_contrast` for each row of ``M`` (n_draws, n_units), vectorised."""
    types = np.asarray(types, dtype=object)
    num = np.zeros(M.shape[0])
    den = 0.0
    rs_all = np.zeros(M.shape[1], bool)
    fs_all = np.zeros(M.shape[1], bool)
    for s in np.unique(strata):
        rs = (strata == s) & (types == "RS")
        fs = (strata == s) & (types == "FS")
        nr, nf = rs.sum(), fs.sum()
        if nr == 0 or nf == 0:
            continue
        w = nr * nf / (nr + nf)
        num += w * (M[:, rs].mean(1) - M[:, fs].mean(1))
        den += w
        rs_all |= rs
        fs_all |= fs
    c = num / den if den else np.full(M.shape[0], np.nan)
    return c, M[:, rs_all].mean(1), M[:, fs_all].mean(1)


def p_two_sided(obs: float, null: np.ndarray) -> float:
    """Add-one two-sided p about the null mean."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or null.size == 0:
        return np.nan
    c = null.mean()
    k = np.sum(np.abs(null - c) >= abs(obs - c) - 1e-12)
    return float((1 + k) / (1 + null.size))


def shift_offsets(n_shift: int, span_s: float, min_shift_s: float, rng) -> np.ndarray:
    """Circular offsets uniform in ``[min_shift_s, span_s - min_shift_s]``."""
    if span_s <= 2 * min_shift_s:
        raise ValueError(f"window {span_s:.0f} s too short for min shift {min_shift_s:.0f} s")
    return rng.uniform(min_shift_s, span_s - min_shift_s, n_shift)


def shift_null_changes(cs: np.ndarray, sd: np.ndarray, onsets: np.ndarray, t0: float, dt: float,
                       n_bins: int, *, n_shift: int, seed: int, min_shift_s: float = 60.0,
                       valid_bins: Optional[np.ndarray] = None,
                       resp: Tuple[float, float] = RESP, base: Tuple[float, float] = BASE
                       ) -> Dict[str, np.ndarray]:
    """Per-unit standardised change for the observed onsets and for ``n_shift``
    circular shifts of all of them together: ``m`` (n_units,), ``M`` (n_shift, n_units).

    Shifted onsets wrap within the part of the grid where both windows fit, and
    must pass the same coverage rule (``valid_bins``) as the observed ones; a
    shifted onset that fails is dropped from that draw only.
    """
    pad_lo, pad_hi = min(base[0], resp[0]), max(base[1], resp[1])
    lo_t, hi_t = t0 - pad_lo + dt, t0 + n_bins * dt - pad_hi - dt
    span = hi_t - lo_t
    ok = valid_onsets(onsets, t0, dt, n_bins, valid_bins, resp=resp, base=base)
    on = np.asarray(onsets, float)[ok]
    delta = event_changes(cs, on, t0, dt, resp, base) / sd[None, :]
    rng = np.random.default_rng(seed)
    offs = shift_offsets(n_shift, span, min_shift_s, rng)
    M = np.empty((n_shift, cs.shape[1]))
    for k, o in enumerate(offs):
        sh = lo_t + np.mod(on - lo_t + o, span)
        okk = valid_onsets(sh, t0, dt, n_bins, valid_bins, resp=resp, base=base)
        M[k] = (event_changes(cs, sh[okk], t0, dt, resp, base) / sd[None, :]).mean(0)
    return {"m": delta.mean(0), "M": M, "delta": delta, "onsets": on}


def rs_fs_test(cs: np.ndarray, sd: np.ndarray, onsets: np.ndarray, t0: float, dt: float,
               n_bins: int, types: np.ndarray, strata: np.ndarray, *, n_shift: int,
               seed: int, min_shift_s: float = 60.0,
               valid_bins: Optional[np.ndarray] = None,
               resp: Tuple[float, float] = RESP, base: Tuple[float, float] = BASE
               ) -> Dict[str, object]:
    """Observed RS-FS contrast of standardised event-locked change, with a circular-shift
    null (:func:`shift_null_changes`)."""
    s = shift_null_changes(cs, sd, onsets, t0, dt, n_bins, n_shift=n_shift, seed=seed,
                           min_shift_s=min_shift_s, valid_bins=valid_bins, resp=resp, base=base)
    m, M, delta, on = s["m"], s["M"], s["delta"], s["onsets"]
    obs = stratified_contrast(m, types, strata)
    c, mr, mf = _stratified_contrast_many(M, types, strata)
    return {**obs, "n_events": int(on.size), "unit_change": m, "event_delta": delta,
            "null_contrast": c, "null_mean_RS": mr, "null_mean_FS": mf,
            "p_contrast": p_two_sided(obs["contrast"], c),
            "p_mean_RS": p_two_sided(obs["mean_RS"], mr),
            "p_mean_FS": p_two_sided(obs["mean_FS"], mf),
            "onsets_used": on}


# ---------------------------------------------------------------------------
# Movement regression
# ---------------------------------------------------------------------------

def lagged(M: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """``(n_bins, n_feat * n_lags)`` copies of ``M`` shifted by each lag (NaN-padded)."""
    n, k = M.shape
    out = np.full((n, k * len(lags)), np.nan)
    for i, L in enumerate(lags):
        sl = out[:, i * k:(i + 1) * k]
        if L >= 0:
            sl[L:] = M[:n - L] if L else M
        else:
            sl[:L] = M[-L:]
    return out


ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)


def ridge_oof(X: np.ndarray, Y: np.ndarray, valid: np.ndarray, n_folds: int = 5,
              purge_bins: int = 20, alpha=ALPHAS, return_alpha: bool = False):
    """Out-of-fold ridge predictions of every column of ``Y`` from ``X``.

    Contiguous folds with a purge gap (``territory_encoding.blocked_folds``); rows
    outside ``valid`` are neither trained on nor predicted (NaN). Features are
    z-scored on the training rows; an intercept is fitted. With several
    ``alpha`` values, each column gets the one with the best out-of-fold R^2
    (a movement model only, so choosing it on the same folds is harmless here).
    """
    from analysis.territory.territory_encoding import blocked_folds
    alphas = np.atleast_1d(np.asarray(alpha, float))
    idx = np.flatnonzero(valid)
    folds = []
    for tr, te in blocked_folds(idx.size, n_folds, purge_bins):
        a, b = idx[tr], idx[te]
        mu, sdv = X[a].mean(0), X[a].std(0)
        sdv[sdv == 0] = 1
        Xa = (X[a] - mu) / sdv
        ym = Y[a].mean(0)
        folds.append((a, b, Xa, (X[b] - mu) / sdv, ym, Xa.T @ (Y[a] - ym), Xa.T @ Xa))

    def predict(al, cols=slice(None)):
        pred = np.full((Y.shape[0], Y[:, cols].shape[1]), np.nan, dtype=Y.dtype)
        for a, b, Xa, Xb, ym, XtY, G in folds:
            W = np.linalg.solve(G + al * np.eye(G.shape[0]), XtY[:, cols])
            pred[b] = Xb @ W + ym[cols]
        return pred

    if alphas.size == 1:
        best = np.zeros(Y.shape[1], int)
    else:
        sse = np.empty((alphas.size, Y.shape[1]))
        for k, al in enumerate(alphas):
            sse[k] = np.nansum((Y[idx] - predict(al)[idx]) ** 2, axis=0)
        best = sse.argmin(0)
    pred = np.full(Y.shape, np.nan, dtype=Y.dtype)
    for k in np.unique(best):
        cols = np.flatnonzero(best == k)
        pred[:, cols] = predict(alphas[k], cols)
    return (pred, alphas[best]) if return_alpha else pred


def cv_r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ok = np.isfinite(pred).all(1) if pred.ndim == 2 else np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    ss = ((y - pred) ** 2).sum(0)
    st = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ss / st


# ---------------------------------------------------------------------------
# 3A: subspaces (descriptive)
# ---------------------------------------------------------------------------

def smooth(Y: np.ndarray, sigma_bins: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(Y, sigma_bins, axis=0, mode="nearest")


class _RidgeFolds:
    """Blocked folds over ``valid`` rows, each fold's ridge system factorised once per
    alpha, so many targets (the shift null) cost one ``X^T y`` per fold."""

    def __init__(self, X: np.ndarray, valid: np.ndarray, n_folds: int, purge_bins: int,
                 alphas: Sequence[float]):
        from scipy.linalg import cho_factor
        from analysis.territory.territory_encoding import blocked_folds
        self.idx = np.flatnonzero(valid)
        self.alphas = tuple(alphas)
        self.folds = []
        for tr, te in blocked_folds(self.idx.size, n_folds, purge_bins):
            a, b = self.idx[tr], self.idx[te]
            mu, sdv = X[a].mean(0), X[a].std(0)
            sdv[sdv == 0] = 1
            Xa = (X[a] - mu) / sdv
            G = Xa.T @ Xa
            self.folds.append((tr, te, Xa, (X[b] - mu) / sdv,
                               [cho_factor(G + al * np.eye(G.shape[0])) for al in self.alphas]))

    def oof(self, y_valid: np.ndarray) -> np.ndarray:
        """``(n_alphas, n_valid)`` out-of-fold predictions for ``y`` on the valid rows."""
        from scipy.linalg import cho_solve
        pred = np.empty((len(self.alphas), y_valid.size))
        for tr, te, Xa, Xb, cfs in self.folds:
            ya = y_valid[tr]
            xty = Xa.T @ (ya - ya.mean())
            for k, cf in enumerate(cfs):
                pred[k, te] = Xb @ cho_solve(cf, xty) + ya.mean()
        return pred

    def best_r2(self, y_valid: np.ndarray) -> Tuple[float, float]:
        P = self.oof(y_valid)
        r2 = 1 - ((y_valid - P) ** 2).sum(1) / ((y_valid - y_valid.mean()) ** 2).sum()
        k = int(np.argmax(r2))
        return float(r2[k]), self.alphas[k]


def decode_variable(Xn: np.ndarray, y: np.ndarray, valid: np.ndarray, *, n_folds: int = 5,
                    purge_bins: int = 20, alphas: Sequence[float] = (10.0, 100.0, 1e3, 1e4, 1e5),
                    n_shift: int = 200, seed: int = 0, min_shift_bins: int = 120,
                    alpha: Optional[float] = None) -> Dict[str, object]:
    """Ridge decoder of ``y`` from the population, blocked-CV R^2 and a shift null.

    The penalty is the best of ``alphas`` by out-of-fold R^2, chosen the same way
    for every null draw, so the selection cannot favour the observed fit. The null
    circularly shifts ``y`` against the neural matrix (over the valid rows) by at
    least ``min_shift_bins``. The weight vector of a fit on all valid rows (at the
    chosen penalty) is the variable's 1-D subspace.
    """
    if alpha is not None:
        alphas = (alpha,)
    ok = valid & np.isfinite(y)
    rf = _RidgeFolds(Xn, ok, n_folds, purge_bins, alphas)
    yv = y[ok].astype(float)
    r2, al = rf.best_r2(yv)
    rng = np.random.default_rng(seed)
    null = np.array([rf.best_r2(np.roll(yv, int(rng.integers(min_shift_bins,
                                                             yv.size - min_shift_bins))))[0]
                     for _ in range(n_shift)])
    X = Xn[ok]
    mu, sdv = X.mean(0), X.std(0)
    sdv[sdv == 0] = 1
    Xs = (X - mu) / sdv
    w = np.linalg.solve(Xs.T @ Xs + al * np.eye(X.shape[1]), Xs.T @ (yv - yv.mean()))
    return {"cv_r2": r2, "alpha": al, "null_r2": null,
            "p_shift": float((1 + np.sum(null >= r2)) / (1 + n_shift)),
            "weights": w / np.linalg.norm(w), "n_bins": int(ok.sum())}


def unit_loadings(Y: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pearson correlation of each unit's binned signal with ``y`` over valid rows."""
    ok = valid & np.isfinite(y)
    A = Y[ok] - Y[ok].mean(0)
    b = y[ok] - y[ok].mean()
    den = np.sqrt((A ** 2).sum(0) * (b ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return (A * b[:, None]).sum(0) / den


def event_subspace(Yz: np.ndarray, onsets: np.ndarray, t0: float, dt: float,
                   win: Tuple[float, float] = (-2.0, 3.0), n_pc: int = 3
                   ) -> Dict[str, np.ndarray]:
    """Top PCs (units space) of the event-locked mean of ``Yz`` minus its baseline."""
    lo, hi = window_index(onsets, t0, dt, win)
    T = hi[0] - lo[0]
    seg = np.stack([Yz[a:a + T] for a in lo])          # events x time x units
    mean = seg.mean(0)
    bl0, bl1 = window_index(np.zeros(1), win[0], dt, BASE)
    mean = mean - mean[bl0[0]:bl1[0]].mean(0)
    U, S, Vt = np.linalg.svd(mean - mean.mean(0), full_matrices=False)
    k = min(n_pc, Vt.shape[0])
    return {"basis": Vt[:k].T, "var_explained": (S ** 2 / (S ** 2).sum())[:k],
            "mean_response": mean, "t": win[0] + (np.arange(T) + 0.5) * dt}


def principal_angles_deg(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between the column spans of ``A`` and ``B``."""
    qa, _ = np.linalg.qr(np.atleast_2d(A.T).T if A.ndim == 1 else A)
    qb, _ = np.linalg.qr(np.atleast_2d(B.T).T if B.ndim == 1 else B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


# ---------------------------------------------------------------------------
# Network test
# ---------------------------------------------------------------------------

def pair_event_correlation(delta: np.ndarray, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Pearson r across events between the changes of ``pre[k]`` and ``post[k]``."""
    D = delta - delta.mean(0)
    sd = np.sqrt((D ** 2).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (D[:, pre] * D[:, post]).sum(0) / (sd[pre] * sd[post])


def matched_connection_test(r: np.ndarray, connected: np.ndarray, strata: np.ndarray, *,
                            n_perm: int, seed: int) -> Dict[str, float]:
    """Connected-minus-unconnected mean ``r`` within strata, label-permutation null.

    Strata with no connected or no unconnected pair drop out. The statistic is the
    connected-pair-weighted mean over strata of ``mean(r | conn) - mean(r | not)``.
    """
    ok = np.isfinite(r)
    r, connected, strata = r[ok], connected[ok], strata[ok]
    _, g = np.unique(strata, return_inverse=True)
    n_g = np.bincount(g)
    nc_g = np.bincount(g, weights=connected).astype(int)
    use = (nc_g > 0) & (nc_g < n_g)
    keep = use[g]
    r, connected, g = r[keep], connected[keep], g[keep]
    _, g = np.unique(g, return_inverse=True)
    n_g, nc_g = np.bincount(g), np.bincount(g, weights=connected).astype(int)
    sum_g = np.bincount(g, weights=r)
    start = np.concatenate([[0], np.cumsum(n_g)[:-1]])

    def stat(lab):
        sc = np.bincount(g, weights=r * lab, minlength=n_g.size)
        d = sc / nc_g - (sum_g - sc) / (n_g - nc_g)
        return float((nc_g * d).sum() / nc_g.sum()) if nc_g.sum() else np.nan

    obs = stat(connected)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    rank = np.empty(r.size, np.int64)
    for k in range(n_perm):
        o = np.lexsort((rng.random(r.size), g))           # random order within each group
        rank[o] = np.arange(r.size) - start[g[o]]
        null[k] = stat(rank < nc_g[g])
    n_conn = int(nc_g.sum())
    return {"diff": obs, "p": p_two_sided(obs, null), "null_mean": float(np.nanmean(null)),
            "null_sd": float(np.nanstd(null)), "n_connected": n_conn,
            "n_unconnected": int(r.size - n_conn), "n_strata": int(n_g.size),
            "mean_r_connected": float(r[connected].mean()) if n_conn else np.nan,
            "mean_r_unconnected": float(r[~connected].mean()) if r.size > n_conn else np.nan}


# ---------------------------------------------------------------------------
# Movement-matched controls (family 25)
# ---------------------------------------------------------------------------

MATCH_WINDOWS = ((-2.0, -1.0), (0.0, 0.5), (0.5, 1.0))


def window_means(V: np.ndarray, onsets: np.ndarray, t0: float, dt: float,
                 windows: Sequence[Tuple[float, float]] = MATCH_WINDOWS) -> np.ndarray:
    """``(n_onsets, n_windows * n_vars)`` NaN-aware mean of each column of ``V``
    (n_bins, n_vars) in each window; NaN where a window has no finite bin."""
    V = np.asarray(V, float)
    fin = np.isfinite(V)
    cs = _cumsum0(np.where(fin, V, 0.0))
    cn = _cumsum0(fin.astype(float))
    out = []
    for w in windows:
        lo, hi = window_index(onsets, t0, dt, w)
        lo, hi = np.clip(lo, 0, V.shape[0]), np.clip(hi, 0, V.shape[0])
        n = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan))
    return np.hstack(out)


def match_controls(f_ev: np.ndarray, t_ev: np.ndarray, f_cand: np.ndarray, t_cand: np.ndarray,
                   *, k: int, max_dt_s: float, seed: int, min_sep_s: float = 0.0,
                   order: str = "random") -> np.ndarray:
    """``(n_events, k)`` indices into the candidates: for each event the ``k`` nearest
    unused candidates in feature space (features z-scored by the candidate pool)
    within ``max_dt_s`` of it in time. Greedy, without replacement across events;
    every pick also uses up the candidates within ``min_sep_s`` of it, so controls
    are not near-copies of each other. Events are taken in random order, or with
    ``order='hardest'`` farthest from the candidate mean first (ties broken by the
    seeded permutation). -1 where too few candidates are left.
    """
    mu, sdv = np.nanmean(f_cand, 0), np.nanstd(f_cand, 0)
    sdv = np.where(sdv > 0, sdv, 1.0)
    ze, zc = (f_ev - mu) / sdv, (f_cand - mu) / sdv
    used = np.zeros(len(f_cand), bool)
    out = np.full((len(f_ev), k), -1, np.int64)
    perm = np.random.default_rng(seed).permutation(len(f_ev))
    if order == "hardest":
        perm = perm[np.argsort(-(ze[perm] ** 2).sum(1), kind="stable")]
    srt = np.argsort(t_cand, kind="stable")
    ts = t_cand[srt]
    for i in perm:
        ok = ~used & (np.abs(t_cand - t_ev[i]) <= max_dt_s)
        idx = np.nonzero(ok)[0]
        if idx.size < k:
            continue
        d = ((zc[idx] - ze[i]) ** 2).sum(1)
        picks, blocked = [], set()
        for j in idx[np.argsort(d, kind="stable")]:
            if j in blocked:
                continue
            picks.append(j)
            if len(picks) == k:
                break
            if min_sep_s > 0:
                lo_ = np.searchsorted(ts, t_cand[j] - min_sep_s, "left")
                hi_ = np.searchsorted(ts, t_cand[j] + min_sep_s, "right")
                blocked.update(srt[lo_:hi_].tolist())
        if len(picks) < k:
            continue
        out[i] = picks
        for j in picks:
            used[j] = True
            if min_sep_s > 0:
                lo_ = np.searchsorted(ts, t_cand[j] - min_sep_s, "left")
                hi_ = np.searchsorted(ts, t_cand[j] + min_sep_s, "right")
                used[srt[lo_:hi_]] = True
    return out


def standardized_mean_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per column (mean a - mean b) / pooled SD."""
    sp = np.sqrt((np.nanvar(a, 0) + np.nanvar(b, 0)) / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.nanmean(a, 0) - np.nanmean(b, 0)) / sp


def matched_set_test(G: np.ndarray, types: np.ndarray, strata: np.ndarray, *, n_perm: int,
                     seed: int) -> Dict[str, object]:
    """RS-FS contrast of (event - mean of its matched controls), matched-set permutation.

    ``G`` is ``(n_events, k + 1, n_units)`` standardised changes, member 0 the event and
    1..k its controls. Under the null the event is exchangeable with its controls, so
    each draw relabels one member of every set, chosen uniformly, as the event.
    """
    n_ev, kp1, _ = G.shape
    S = G.sum(1)

    def diff(J):
        pick = G[np.arange(n_ev), J]
        return (pick - (S - pick) / (kp1 - 1)).mean(0)

    m = diff(np.zeros(n_ev, np.int64))
    obs = stratified_contrast(m, types, strata)
    rng = np.random.default_rng(seed)
    M = np.empty((n_perm, G.shape[2]))
    for d in range(n_perm):
        M[d] = diff(rng.integers(0, kp1, n_ev))
    c, mr, mfs = _stratified_contrast_many(M, types, strata)
    return {**obs, "n_events": int(n_ev), "unit_diff": m, "null_contrast": c,
            "p_contrast": p_two_sided(obs["contrast"], c),
            "p_mean_RS": p_two_sided(obs["mean_RS"], mr),
            "p_mean_FS": p_two_sided(obs["mean_FS"], mfs)}


# ---------------------------------------------------------------------------
# Pooling recordings (family 26)
# ---------------------------------------------------------------------------

def pooled_contrast(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, object]:
    """RS-FS contrast over the units of several recordings, strata kept within recording.

    Each part holds ``m`` (n_units,), ``M`` (n_draws, n_units) from the same draw count,
    ``types`` and ``strata``. Draw ``d`` of the pooled null combines draw ``d`` of every
    recording; the recordings' shifts are independent, so this is a valid joint null.
    """
    m = np.concatenate([p["m"] for p in parts])
    M = np.hstack([p["M"] for p in parts])
    types = np.concatenate([np.asarray(p["types"], dtype=object) for p in parts])
    strata = np.concatenate([np.where(np.asarray(p["strata"]) >= 0,
                                      i * 1000 + np.asarray(p["strata"]), -1)
                             for i, p in enumerate(parts)])
    obs = stratified_contrast(m, types, strata)
    c, mr, mfs = _stratified_contrast_many(M, types, strata)
    return {**obs, "null_contrast": c, "p_contrast": p_two_sided(obs["contrast"], c),
            "p_mean_RS": p_two_sided(obs["mean_RS"], mr),
            "p_mean_FS": p_two_sided(obs["mean_FS"], mfs), "null_sd": float(np.std(c))}
