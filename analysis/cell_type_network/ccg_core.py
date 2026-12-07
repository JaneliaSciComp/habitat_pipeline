"""Short-lag spike cross-correlograms and the Stark & Abeles (2012) monosynaptic test.

The test is the one in ``analysis/opponent_barcode/barcode_connectivity.py``, with
its constants turned into a ``CCGParams`` and its loops vectorised (numba per-pair
CCGs, one matrix product for the predictor). That module is left untouched;
``tests/test_cell_type_network.py`` checks this one against it at its constants.

* CCG of ``t_post - t_pre`` in ``bin_s`` bins over ``[-half_s, half_s)``.
* Predictor: the CCG convolved with a Gaussian (``sigma_s``) whose centre bin is
  ``hollow`` hollowed, with the bins at ``|lag| < win[1] + 0.5 ms`` left out of the
  convolution input (normalised convolution) and reflected edges. It follows slow
  co-modulation (shared responses, drift, oscillations) but not a few-ms peak.
* Causal window ``win`` (default +1..+4 ms). Counts summed over the window vs the
  summed predictor: mid-p Poisson ``P(>= obs)`` for excitation, ``P(<= obs)`` for
  inhibition. The causal window must also exceed (excitation) or fall below
  (inhibition) the mirrored anti-causal window.
* Lags under 1 ms are never used: Kilosort's overlap suppression and refractory
  shadowing of nearby-channel units live there.

``half_s`` only has to cover the window plus the kernel (4 sigma = 40 ms + 4 ms);
the window predictions are then identical to a ±100 ms CCG.

Assumptions: spike times in seconds, sorted ascending, on one clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson

try:                                    # numba is in the environment; keep a fallback
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:                     # pragma: no cover
    _HAVE_NUMBA = False


@dataclass(frozen=True)
class CCGParams:
    bin_s: float = 0.0005
    half_s: float = 0.050
    sigma_s: float = 0.010
    hollow: float = 0.6
    win: Tuple[float, float] = (0.001, 0.004)

    @property
    def nb(self) -> int:
        return int(round(2 * self.half_s / self.bin_s))

    @property
    def lags(self) -> np.ndarray:
        return (np.arange(self.nb) + 0.5) * self.bin_s - self.half_s

    @property
    def causal(self) -> np.ndarray:
        L = self.lags
        return (L > self.win[0]) & (L < self.win[1])

    @property
    def anti(self) -> np.ndarray:
        L = self.lags
        return (L < -self.win[0]) & (L > -self.win[1])


DEFAULT = CCGParams()


# ---------------------------------------------------------------------------
# CCG counts
# ---------------------------------------------------------------------------

def ccg(ti: np.ndarray, tj: np.ndarray, params: CCGParams = DEFAULT) -> np.ndarray:
    """Counts of ``tj - ti`` in ``params.nb`` bins over ``[-half, half)``; both sorted.

    Pure numpy; same arithmetic as ``barcode_connectivity.ccg``.
    """
    half, binw, nb = params.half_s, params.bin_s, params.nb
    lo = np.searchsorted(tj, ti - half)
    hi = np.searchsorted(tj, ti + half)
    n = hi - lo
    keep = n > 0
    lo, n, t0 = lo[keep], n[keep], ti[keep]
    if n.sum() == 0:
        return np.zeros(nb, np.int64)
    start = np.repeat(lo - np.concatenate(([0], np.cumsum(n)[:-1])), n)
    idx = start + np.arange(n.sum())
    dt = tj[idx] - np.repeat(t0, n)
    b = np.floor((dt + half) / binw).astype(np.int64)
    b = b[(b >= 0) & (b < nb)]
    return np.bincount(b, minlength=nb)


if _HAVE_NUMBA:
    @njit(cache=True)
    def _ccg_into(ti, tj, half, binw, nb, out):
        nj = tj.size
        lo = 0
        for a in range(ti.size):
            t = ti[a]
            while lo < nj and tj[lo] < t - half:
                lo += 1
            k = lo
            while k < nj and tj[k] < t + half:
                b = int(np.floor(((tj[k] - t) + half) / binw))
                if b >= 0 and b < nb:
                    out[b] += 1
                k += 1

    @njit(parallel=True, cache=True)
    def _pairs_ccg(flat, offsets, I, J, half, binw, nb):
        C = np.zeros((I.size, nb), np.int32)
        for p in prange(I.size):
            i, j = I[p], J[p]
            _ccg_into(flat[offsets[i]:offsets[i + 1]], flat[offsets[j]:offsets[j + 1]],
                      half, binw, nb, C[p])
        return C


def pair_ccgs(spikes: Sequence[np.ndarray], I: np.ndarray, J: np.ndarray,
              params: CCGParams = DEFAULT) -> np.ndarray:
    """``C[p]`` counts ``t_J[p] - t_I[p]`` (J after I = positive lag), int32."""
    I = np.asarray(I, np.int64)
    J = np.asarray(J, np.int64)
    if not _HAVE_NUMBA:                                   # pragma: no cover
        C = np.zeros((I.size, params.nb), np.int32)
        for p, (i, j) in enumerate(zip(I, J)):
            C[p] = ccg(spikes[i], spikes[j], params)
        return C
    lens = np.array([len(s) for s in spikes], np.int64)
    offsets = np.concatenate(([0], np.cumsum(lens)))
    flat = (np.concatenate([np.asarray(s, np.float64) for s in spikes])
            if lens.sum() else np.zeros(0))
    return _pairs_ccg(flat, offsets, I, J, params.half_s, params.bin_s, params.nb)


# ---------------------------------------------------------------------------
# Predictor and window test
# ---------------------------------------------------------------------------

def hollow_kernel(params: CCGParams = DEFAULT) -> np.ndarray:
    m = int(4 * params.sigma_s / params.bin_s)
    x = np.arange(-m, m + 1) * params.bin_s
    k = np.exp(-x ** 2 / (2 * params.sigma_s ** 2))
    k[x.size // 2] *= 1 - params.hollow
    return k / k.sum()


def _conv_matrix(params: CCGParams) -> Tuple[np.ndarray, np.ndarray, int]:
    """``(K, norm, pad)`` with ``predictor = (reflect(C) * mask) @ K / norm``."""
    k = hollow_kernel(params)
    pad = k.size // 2
    nb = params.nb
    K = np.zeros((nb + 2 * pad, nb))
    for b in range(nb):
        K[b:b + k.size, b] = k[::-1]                 # 'valid' convolution, column b
    mask = (np.abs(params.lags) >= params.win[1] + 0.0005).astype(float)
    mp = _reflect(mask[None, :], pad)[0]
    norm = mp @ K
    return K, norm, pad


def _reflect(A: np.ndarray, pad: int) -> np.ndarray:
    return np.concatenate([A[..., pad:0:-1], A, A[..., -2:-pad - 2:-1]], axis=-1)


def predictor(C: np.ndarray, params: CCGParams = DEFAULT, chunk: int = 50000) -> np.ndarray:
    """Hollowed-Gaussian normalised convolution along lags (reflected edges)."""
    K, norm, pad = _conv_matrix(params)
    mask = (np.abs(params.lags) >= params.win[1] + 0.0005).astype(float)
    mp = _reflect(mask[None, :], pad)
    out = np.empty(C.shape, float)
    for s in range(0, C.shape[0], chunk):
        Cp = _reflect(C[s:s + chunk].astype(float), pad) * mp
        out[s:s + chunk] = (Cp @ K) / norm
    return out


def window_test(C: np.ndarray, P: np.ndarray, params: CCGParams = DEFAULT) -> dict:
    """Summed-window mid-p Poisson tests for ``C`` read as pre -> post (+ lags)."""
    causal, anti = params.causal, params.anti
    obs = C[:, causal].sum(1).astype(float)
    pred = P[:, causal].sum(1)
    mirror = C[:, anti].sum(1).astype(float)
    p_exc = poisson.sf(obs, pred) + 0.5 * poisson.pmf(obs, pred)
    p_inh = poisson.cdf(obs - 1, pred) + 0.5 * poisson.pmf(obs, pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (obs - pred) / np.sqrt(pred)
    p_exc = np.where(obs > mirror, p_exc, 1.0)
    p_inh = np.where(obs < mirror, p_inh, 1.0)
    resid = C[:, causal] - P[:, causal]
    lag_c = params.lags[causal]
    return {"obs": obs, "pred": pred, "mirror": mirror, "z": z,
            "p_exc": np.clip(p_exc, 0, 1), "p_inh": np.clip(p_inh, 0, 1),
            "lag_peak_ms": lag_c[resid.argmax(1)] * 1e3,
            "lag_trough_ms": lag_c[resid.argmin(1)] * 1e3}


def ordered_pair_tests(I: np.ndarray, J: np.ndarray, C: np.ndarray, P: np.ndarray,
                       params: CCGParams = DEFAULT) -> pd.DataFrame:
    """Both directions as rows: ``pre -> post`` with post-after-pre at positive lags."""
    rows = []
    for pre, post, flip in ((I, J, False), (J, I, True)):
        Cd = C[:, ::-1] if flip else C
        Pd = P[:, ::-1] if flip else P
        r = window_test(Cd, Pd, params)
        rows.append(pd.DataFrame({"pre": pre, "post": post, "pair": np.arange(len(I)),
                                  "reversed": flip, **r}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Whole-recording driver (pure: spikes and positions in, tables out)
# ---------------------------------------------------------------------------

def connectivity_tests(spikes: Sequence[np.ndarray], dv: np.ndarray, xx: np.ndarray,
                       params: CCGParams = DEFAULT, min_dist_um: float = 50.0,
                       min_spikes: int = 1000, alpha: float = 0.05,
                       keep_ccg_frac: float = 0.02, seed: int = 0) -> dict:
    """Test every eligible ordered pair of one recording.

    Eligible: both units have ``>= min_spikes`` spikes and their peak sites are
    ``>= min_dist_um`` apart (Euclidean over ``dv``/``xx``). BH runs over all
    eligible ordered pairs, separately per sign, so ``q`` is per recording.
    Returns ``{'pairs': DataFrame, 'ccg_pairs': int array, 'ccg': (k, nb) int32,
    'pred': (k, nb) float32}``, keeping CCGs of every pair that is significant in
    either direction plus a random ``keep_ccg_frac`` of the rest.
    """
    from analysis._common._stats_utils import benjamini_hochberg

    dv = np.asarray(dv, float)
    xx = np.asarray(xx, float)
    nsp = np.array([len(s) for s in spikes])
    I, J = np.triu_indices(len(spikes), 1)
    dist = np.hypot(dv[I] - dv[J], xx[I] - xx[J])
    ok = (nsp[I] >= min_spikes) & (nsp[J] >= min_spikes) & (dist >= min_dist_um)
    I, J, dist = I[ok], J[ok], dist[ok]
    C = pair_ccgs(spikes, I, J, params)
    P = predictor(C, params)
    op = ordered_pair_tests(I, J, C, P, params)
    op["dist_um"] = dist[op.pair.to_numpy()]
    op["ddepth_um"] = np.abs(dv[op.pre.to_numpy()] - dv[op.post.to_numpy()])
    op = op[np.isfinite(op.z)].reset_index(drop=True)
    op["q_exc"] = benjamini_hochberg(op.p_exc.to_numpy())
    op["q_inh"] = benjamini_hochberg(op.p_inh.to_numpy())
    op["conn"] = np.select([op.q_exc < alpha, op.q_inh < alpha], ["exc", "inh"], "none")
    sig_pairs = np.unique(op.pair[op.conn != "none"].to_numpy())
    rng = np.random.default_rng(seed)
    rest = np.setdiff1d(np.arange(len(I)), sig_pairs)
    extra = rng.choice(rest, size=int(round(keep_ccg_frac * rest.size)), replace=False) \
        if rest.size else rest
    keep = np.sort(np.concatenate([sig_pairs, extra])).astype(np.int64)
    return {"pairs": op, "pair_i": I, "pair_j": J, "ccg_pairs": keep,
            "ccg": C[keep], "pred": P[keep].astype(np.float32),
            "n_eligible_pairs": int(len(I)), "params": params,
            "min_dist_um": min_dist_um, "min_spikes": min_spikes, "alpha": alpha}


# ---------------------------------------------------------------------------
# Split-unit exclusion (decision 2026-12-07)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitRule:
    """A pair is a split-unit suspect when one CCG bin at ``|lag| <= near_ms``

    * holds ``>= ratio`` x the far baseline (mean count at ``|lag| >= far_ms``),
    * has an excess over the predictor of ``>= coinc`` x the smaller train's
      spike count, and
    * carries ``>= sharp`` of the positive excess within ``+-wide_ms`` (a one-bin
      spike, where a synaptic peak spreads over 1-3 ms).

    One neuron split across two templates gives exactly that: a single-bin peak
    at the first lag Kilosort's overlap handling leaves alone (+-1.0-1.5 ms) or at
    zero. The thresholds were set on the distribution of these features over the
    stored CCGs, before any Part 3 result existed.
    """
    near_ms: float = 1.5
    wide_ms: float = 4.5
    far_ms: float = 25.0
    ratio: float = 3.0
    coinc: float = 0.01
    sharp: float = 0.5


SPLIT_RULE = SplitRule()


def split_unit_features(C: np.ndarray, P: np.ndarray, n_i: np.ndarray, n_j: np.ndarray,
                        params: CCGParams = DEFAULT, rule: SplitRule = SPLIT_RULE) -> pd.DataFrame:
    """``peak_ratio``, ``coinc``, ``sharp``, ``peak_lag_ms`` and ``flag`` per CCG row."""
    lags = params.lags * 1e3
    C = np.asarray(C, float)
    P = np.asarray(P, float)
    near = np.abs(lags) <= rule.near_ms
    wide = np.abs(lags) <= rule.wide_ms
    base = C[:, np.abs(lags) >= rule.far_ms].mean(1)
    b = np.argmax(np.where(near[None, :], C, -1.0), axis=1)
    rows = np.arange(C.shape[0])
    ex = C - P
    peak_ex = np.clip(ex[rows, b], 0, None)
    tot = np.clip(ex[:, wide], 0, None).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base > 0, C[rows, b] / base, np.inf)
        sharp = np.where(tot > 0, peak_ex / tot, 0.0)
    coinc = peak_ex / np.minimum(np.asarray(n_i, float), np.asarray(n_j, float))
    flag = (ratio >= rule.ratio) & (coinc >= rule.coinc) & (sharp >= rule.sharp)
    return pd.DataFrame({"peak_ratio": ratio, "coinc": coinc, "sharp": sharp,
                         "peak_lag_ms": lags[b], "flag": flag})


def exclude_pairs(pairs: pd.DataFrame, drop_pairs: np.ndarray, alpha: float = 0.05) -> pd.DataFrame:
    """Drop both directions of ``drop_pairs`` and redo BH per sign over the rest.

    Removing tests changes every BH threshold (either way), so ``q`` and ``conn``
    are recomputed rather than kept.
    """
    from analysis._common._stats_utils import benjamini_hochberg
    op = pairs[~pairs.pair.isin(np.asarray(drop_pairs))].copy().reset_index(drop=True)
    op["q_exc"] = benjamini_hochberg(op.p_exc.to_numpy(float)).astype(np.float32)
    op["q_inh"] = benjamini_hochberg(op.p_inh.to_numpy(float)).astype(np.float32)
    op["conn"] = np.select([op.q_exc < alpha, op.q_inh < alpha], ["exc", "inh"], "none")
    return op
