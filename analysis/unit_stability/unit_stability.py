"""Recording-stability metrics for Kilosort units: does a unit's firing drift
across a multi-hour recording, and is that drift biology or the recording?

The project's quality table (``scripts/paper/quality_metrics.py``) holds one
Fano factor per cell over the *whole* recording. That number cannot tell three
things apart: fast bursting, real slow modulation (sleep/wake, behavioural
state over hours) and recording instability (probe motion, a unit fading out of
or into the sort). This module separates them:

``rate_drift_stats``     5-min rate trace: trend (Spearman rho), half-to-half
                         change, excess-over-Poisson CV of window counts, first
                         and last spike as a fraction of the window (late
                         appearance / early death), longest silence.
``fano_decomposition``   law of total variance on a common bin grid:
                         Var_global = E[Var within window] + Var(window means),
                         so ``slow_frac`` is the share of the global count
                         variance that comes from slow rate changes. Exact
                         when every window holds the same number of bins.
``fano_curve``           Fano factor as a function of bin size. A stationary
                         Poisson train is flat at 1 at every bin size; slow
                         nonstationarity makes the curve rise at long bins.
``detrended_fano``       Fano at one bin size, raw and after removing the
                         cell's own slow rate (leave-one-out centred moving
                         average over ``DETREND_S``), calibrated to 1 for an
                         inhomogeneous Poisson train.
``population_stability`` cells x windows: PC1 of z-scored rates (shared,
                         coordinated change = state) and each cell's trend
                         after PC1 is removed (cell-specific drift).
``amplitude_stability``  per-spike Kilosort amplitude and position per window
                         plus Hill's amplitude cutoff (share of spikes lost
                         below threshold). A rate change with stable amplitude
                         reads as biology; one with a falling amplitude and
                         rising cutoff reads as the unit leaving the sort.
``drift_summary``        Kilosort 4's own probe-motion estimate (``ops['dshift']``).

Every window is placed on a **common clock** passed in by the caller (the
animal's ``quality_ephys_window``), not on each cell's own first spike as
``KilosortData.calculate_firing_pattern_metrics`` does, so a unit that appears
late is seen as late rather than as normal.

Assumptions: spike times in seconds on the ephys clock, sorted ascending.
Windows that do not fill a whole ``win_s`` at the end of the recording are
dropped (at most ``win_s`` of data per cell), which keeps the variance
decomposition exact.
"""

from __future__ import annotations

import contextlib
import pathlib
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d

WIN_S = 300.0                                    # rate / amplitude window
FANO_BIN_S = 0.5                                 # the decoding bin (= fano_factor_short)
FANO_CURVE_BINS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
MIN_BINS_FOR_FANO = 10
FANO_WINDOWS = (0.5, 10.0, 60.0)                 # raw vs drift-detrended Fano (Misha, 2026-12-03)
DETREND_S = 600.0                                # slow-drift timescale removed by detrended_fano
MIN_SPIKES_FOR_CUTOFF = 100
DROPOUT_FRACTION = 0.1                           # a window "drops out" below 10 % of the median rate


# ---------------------------------------------------------------------------
# Windows and counts
# ---------------------------------------------------------------------------

def window_edges(window: Tuple[float, float], win_s: float = WIN_S) -> np.ndarray:
    """Edges of the whole ``win_s`` windows that fit in ``window``.

    A window shorter than ``win_s`` gives the single window ``[lo, hi]``.
    """
    lo, hi = float(window[0]), float(window[1])
    if not hi > lo:
        raise ValueError(f"empty window {window}")
    n = int(np.floor((hi - lo) / win_s))
    if n < 1:
        return np.array([lo, hi])
    return lo + win_s * np.arange(n + 1)


def binned_counts(st: np.ndarray, lo: float, bin_s: float, n_bins: int) -> np.ndarray:
    """Spike counts in ``n_bins`` bins of ``bin_s`` starting at ``lo``."""
    st = np.asarray(st, dtype=float)
    idx = np.floor((st - lo) / bin_s).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < n_bins)]
    return np.bincount(idx, minlength=n_bins)[:n_bins]


# ---------------------------------------------------------------------------
# Per-cell rate drift
# ---------------------------------------------------------------------------

def _spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0 or np.ptp(x[ok]) == 0:
        return np.nan, np.nan
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p)


def rate_drift_stats(st: np.ndarray, window: Tuple[float, float], win_s: float = WIN_S,
                     smooth_windows: int = 3) -> Dict[str, object]:
    """Slow-rate summary of one spike train on the common ``window``.

    Returns the per-window ``rates`` (Hz) and ``centers`` (s) as well as:

    ``rho`` / ``rho_p``   Spearman correlation of window rate with time.
    ``log2_half``         log2(rate in the second half / rate in the first
                          half), with a one-spike-per-half floor.
    ``log2_maxmin``       log2(max / min) of the ``smooth_windows``-window
                          moving average, floored at one spike per window.
    ``slow_cv``           CV of the window counts in excess of Poisson:
                          sqrt(max(var - mean, 0)) / mean (0 if stationary).
    ``disp_chi2``/``disp_p``  dispersion test of the window counts against a
                          stationary Poisson (chi-square, df = n_windows - 1).
                          Nearly every real neuron fails it at hours-long
                          scale; use ``slow_cv`` for magnitude.
    ``first_frac`` / ``last_frac``  first and last spike in the window as a
                          fraction of its length (0 / 1 for a unit present
                          throughout).
    ``max_gap_s``         longest interval with no spike, including the gaps
                          from the window edges.
    ``dropout_frac``      share of windows whose rate is below
                          ``DROPOUT_FRACTION`` of the cell's median window rate.
    """
    lo, hi = float(window[0]), float(window[1])
    st = np.asarray(st, dtype=float)
    st_in = st[(st >= lo) & (st <= hi)]
    edges = window_edges(window, win_s)
    widths = np.diff(edges)
    counts = np.histogram(st_in, bins=edges)[0].astype(float)
    rates = counts / widths
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_win = len(counts)
    out: Dict[str, object] = {"rates": rates, "centers": centers, "n_windows": n_win,
                              "n_spikes_window": int(len(st_in))}

    rho, rho_p = _spearman(centers, rates)
    out["rho"], out["rho_p"] = rho, rho_p

    mid = 0.5 * (lo + hi)
    n1 = np.sum(st_in < mid)
    n2 = len(st_in) - n1
    out["log2_half"] = float(np.log2((n2 + 1.0) / (n1 + 1.0)))

    if n_win >= smooth_windows:
        kernel = np.ones(smooth_windows) / smooth_windows
        sm = np.convolve(rates, kernel, mode="valid")
        floor = 1.0 / win_s
        out["log2_maxmin"] = float(np.log2((sm.max() + floor) / (sm.min() + floor)))
    else:
        out["log2_maxmin"] = np.nan

    mean_c = counts.mean() if n_win else 0.0
    if n_win >= 2 and mean_c > 0:
        var_c = counts.var(ddof=1)
        out["slow_cv"] = float(np.sqrt(max(var_c - mean_c, 0.0)) / mean_c)
        chi2 = float(np.sum((counts - mean_c) ** 2) / mean_c)
        out["disp_chi2"] = chi2
        out["disp_p"] = float(stats.chi2.sf(chi2, n_win - 1))
    else:
        out["slow_cv"] = out["disp_chi2"] = out["disp_p"] = np.nan

    span = hi - lo
    if len(st_in):
        out["first_frac"] = float((st_in[0] - lo) / span)
        out["last_frac"] = float((st_in[-1] - lo) / span)
        gaps = np.diff(np.concatenate(([lo], st_in, [hi])))
        out["max_gap_s"] = float(gaps.max())
    else:
        out["first_frac"] = out["last_frac"] = np.nan
        out["max_gap_s"] = float(span)

    med = np.median(rates) if n_win else 0.0
    out["dropout_frac"] = float(np.mean(rates < DROPOUT_FRACTION * med)) if med > 0 else np.nan
    return out


# ---------------------------------------------------------------------------
# Fano factor: decomposition and bin-size curve
# ---------------------------------------------------------------------------

def fano_decomposition(st: np.ndarray, window: Tuple[float, float], bin_s: float = FANO_BIN_S,
                       win_s: float = WIN_S) -> Dict[str, float]:
    """Split the count variance at ``bin_s`` into within- and between-window parts.

    Bins tile whole ``win_s`` windows from ``window[0]``; bins past the last
    whole window are dropped, so every window has ``k = win_s / bin_s`` bins
    and the decomposition is exact (population variances, ddof = 0)::

        var_global = var_within + var_between
        fano_global = var_global / mean   fano_local = var_within / mean
        slow_frac   = var_between / var_global

    ``fano_global`` here is on the common grid; it differs slightly from the
    cached ``fano_factor_short``, whose grid starts at the cell's first spike.
    """
    k = int(round(win_s / bin_s))
    if k < 2 or not np.isclose(k * bin_s, win_s):
        raise ValueError("win_s must be a whole multiple (>= 2) of bin_s")
    lo, hi = float(window[0]), float(window[1])
    n_win = int(np.floor((hi - lo) / win_s))
    nan = {"fano_global": np.nan, "fano_local": np.nan, "slow_frac": np.nan,
           "var_within": np.nan, "var_between": np.nan, "mean_count": np.nan, "n_windows": n_win}
    if n_win < 2:
        return nan
    counts = binned_counts(st, lo, bin_s, n_win * k).astype(float).reshape(n_win, k)
    mean = counts.mean()
    if mean <= 0:
        return nan
    var_within = float(counts.var(axis=1).mean())
    var_between = float(counts.mean(axis=1).var())
    var_global = var_within + var_between
    return {"fano_global": var_global / mean, "fano_local": var_within / mean,
            "slow_frac": var_between / var_global if var_global > 0 else np.nan,
            "var_within": var_within, "var_between": var_between, "mean_count": float(mean),
            "n_windows": n_win}


def fano_curve(st: np.ndarray, window: Tuple[float, float],
               bins: Sequence[float] = FANO_CURVE_BINS) -> np.ndarray:
    """Fano factor at each bin size on the common grid (NaN if < 10 bins or no spikes)."""
    lo, hi = float(window[0]), float(window[1])
    out = np.full(len(bins), np.nan)
    for j, b in enumerate(bins):
        n = int(np.floor((hi - lo) / b))
        if n < MIN_BINS_FOR_FANO:
            continue
        c = binned_counts(st, lo, b, n).astype(float)
        m = c.mean()
        if m > 0:
            out[j] = c.var() / m
    return out


def detrended_fano(st: np.ndarray, window: Tuple[float, float], bin_s: float,
                   detrend_s: float = DETREND_S) -> Dict[str, float]:
    """Raw and slow-drift-detrended Fano factor at one counting window ``bin_s``.

    Bins tile ``window`` from ``window[0]`` (the same grid as ``fano_curve``).
    ``fano_raw`` = var / mean over all bins (ddof = 0).

    ``fano_detrended`` removes each cell's own slow rate drift. Bin ``i`` is
    compared with ``lam_i``, the mean count of the other bins in a centred
    window ``detrend_s`` wide; bin ``i`` itself is left out, so ``lam_i`` does
    not absorb that bin's noise. The result is::

        fano_detrended = sum (c_i - lam_i)^2 / sum lam_i (1 + 1/M_i)

    ``M_i`` is the number of neighbours, and ``(1 + 1/M_i)`` cancels the
    variance of ``lam_i`` itself. For an inhomogeneous Poisson train whose rate
    is roughly linear over ``detrend_s``, the result is therefore about 1 at
    every bin size, however large the drift. Excess over 1 is variability
    faster than ``detrend_s``, such as bursts or minute-scale state changes.

    Two limitations. Modulation with a period only a few times ``detrend_s``
    is only partly removed. The ``(1 + 1/M)`` term assumes neighbouring bins
    are uncorrelated, which matters only for the largest ``bin_s`` (60 s at
    the default gives M = 10).

    Bins within ``detrend_s / 2`` of either end of the window are left out of
    the detrended sum. There the neighbour window is one-sided, and a trend
    would bias ``lam_i``. ``n_bins_detrended`` is the number of bins that
    remain. Either value is NaN with fewer than ``MIN_BINS_FOR_FANO`` bins or
    no spikes.
    """
    lo, hi = float(window[0]), float(window[1])
    half = int(round(detrend_s / (2.0 * bin_s)))
    if half < 1:
        raise ValueError(f"detrend_s ({detrend_s}) must be at least 2 x bin_s ({bin_s})")
    n = int(np.floor((hi - lo) / bin_s))
    out = {"fano_raw": np.nan, "fano_detrended": np.nan, "mean_count": np.nan,
           "n_bins": n, "n_bins_detrended": max(n - 2 * half, 0), "neighbours": 2 * half}
    if n < MIN_BINS_FOR_FANO:
        return out
    c = binned_counts(st, lo, bin_s, n).astype(float)
    m = c.mean()
    if m <= 0:
        return out
    out["mean_count"] = float(m)
    out["fano_raw"] = float(c.var() / m)
    interior = np.arange(half, n - half)
    if len(interior) < MIN_BINS_FOR_FANO:
        return out
    cs = np.concatenate(([0.0], np.cumsum(c)))
    neigh = cs[interior + half + 1] - cs[interior - half] - c[interior]
    lam = neigh / (2 * half)
    denom = float(np.sum(lam) * (1.0 + 1.0 / (2 * half)))
    if denom > 0:
        out["fano_detrended"] = float(np.sum((c[interior] - lam) ** 2) / denom)
    return out


def fano_windows(st: np.ndarray, window: Tuple[float, float],
                 bins: Sequence[float] = FANO_WINDOWS,
                 detrend_s: float = DETREND_S) -> Dict[str, float]:
    """``detrended_fano`` at each of ``bins``, as flat columns ``ff_raw_<b>`` / ``ff_detr_<b>``."""
    row: Dict[str, float] = {}
    for b in bins:
        r = detrended_fano(st, window, b, detrend_s)
        row[f"ff_raw_{b:g}"] = r["fano_raw"]
        row[f"ff_detr_{b:g}"] = r["fano_detrended"]
    return row


# ---------------------------------------------------------------------------
# Population: shared versus cell-specific slow change
# ---------------------------------------------------------------------------

def population_stability(rates: np.ndarray, centers: np.ndarray, n_pcs: int = 5) -> Dict[str, object]:
    """Shared (PC1) versus cell-specific slow rate change across cells.

    ``rates`` is cells x windows (Hz). Each cell's sqrt-rate trace is
    z-scored; cells with a constant trace are left out (``kept``). PC1 of the
    z-scored matrix is the dominant *coordinated* change; its sign is set so
    the mean loading is positive (PC1 up = most cells up). ``resid_rho`` is
    each cell's Spearman trend with time after its PC1 component is
    subtracted, i.e. the drift PC1 does not explain.
    """
    rates = np.asarray(rates, dtype=float)
    centers = np.asarray(centers, dtype=float)
    n_cells, n_win = rates.shape
    med = np.median(rates, axis=1, keepdims=True)
    active = (rates >= DROPOUT_FRACTION * med) & (med > 0)
    out: Dict[str, object] = {"n_active": active.sum(axis=0), "pop_rate": rates.sum(axis=0),
                              "centers": centers}
    x = np.sqrt(rates)
    sd = x.std(axis=1)
    kept = sd > 0
    out["kept"] = kept
    if kept.sum() < 2 or n_win < 3:
        out.update(pc1=np.full(n_win, np.nan), explained=np.full(n_pcs, np.nan),
                   loadings=np.full(n_cells, np.nan), resid_rho=np.full(n_cells, np.nan),
                   pc1_rho=np.nan, rho_with_time=np.full(n_cells, np.nan))
        return out
    z = (x[kept] - x[kept].mean(axis=1, keepdims=True)) / sd[kept, None]
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    sign = 1.0 if u[:, 0].mean() >= 0 else -1.0
    u0, v0 = sign * u[:, 0], sign * vt[0]
    ev = s ** 2 / np.sum(s ** 2)
    explained = np.full(n_pcs, np.nan)
    explained[:min(n_pcs, len(ev))] = ev[:n_pcs]
    resid = z - np.outer(u0 * s[0], v0)
    loadings = np.full(n_cells, np.nan)
    loadings[kept] = u0
    resid_rho = np.full(n_cells, np.nan)
    rho_t = np.full(n_cells, np.nan)
    for i, row in zip(np.flatnonzero(kept), range(int(kept.sum()))):
        resid_rho[i] = _spearman(centers, resid[row])[0]
        rho_t[i] = _spearman(centers, z[row])[0]
    out.update(pc1=v0 * s[0] / np.sqrt(kept.sum()), explained=explained, loadings=loadings,
               resid_rho=resid_rho, rho_with_time=rho_t, pc1_rho=_spearman(centers, v0)[0])
    return out


# ---------------------------------------------------------------------------
# Per-spike amplitude and position
# ---------------------------------------------------------------------------

def amplitude_cutoff(amplitudes: np.ndarray, n_bins: int = 100, smooth: float = 3.0) -> float:
    """Hill et al. / Allen ``amplitude_cutoff``: estimated fraction of spikes below threshold.

    Assumes the amplitude distribution is symmetric about its peak; the mass
    missing on the low side is estimated from the mirrored high side. Capped
    at 0.5. NaN with fewer than ``MIN_SPIKES_FOR_CUTOFF`` spikes.
    """
    a = np.asarray(amplitudes, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < MIN_SPIKES_FOR_CUTOFF or np.ptp(a) == 0:
        return np.nan
    pdf, edges = np.histogram(a, bins=n_bins, density=True)
    pdf = gaussian_filter1d(pdf.astype(float), smooth)
    bin_w = float(np.mean(np.diff(edges)))
    peak = int(np.argmax(pdf))
    g = int(np.argmin(np.abs(pdf[peak:] - pdf[0]))) + peak
    return float(min(np.sum(pdf[g:]) * bin_w, 0.5))


def amplitude_stability(spike_times: np.ndarray, amplitudes: np.ndarray,
                        ypos: Optional[np.ndarray], window: Tuple[float, float],
                        win_s: float = WIN_S) -> Dict[str, object]:
    """Per-window amplitude / position / cutoff of one unit, and their summaries.

    Windows with fewer than ``MIN_SPIKES_FOR_CUTOFF`` spikes get NaN for the
    cutoff and, if empty, for the medians.

    Summaries:
    ``amp_log2_half``   log2(median amplitude, second half / first half).
    ``amp_rho``         Spearman trend of window median amplitude with time.
    ``amp_range_pct``   (max - min) of window medians as % of the overall median.
    ``pos_change_um``   median y, second half minus first half (µm).
    ``pos_range_um``    max - min of window median y (µm).
    ``cutoff_median`` / ``cutoff_max``  over windows with enough spikes.
    """
    t = np.asarray(spike_times, dtype=float)
    a = np.asarray(amplitudes, dtype=float)
    y = None if ypos is None else np.asarray(ypos, dtype=float)
    lo, hi = float(window[0]), float(window[1])
    inw = (t >= lo) & (t <= hi)
    t, a = t[inw], a[inw]
    y = None if y is None else y[inw]
    edges = window_edges(window, win_s)
    n_win = len(edges) - 1
    which = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_win - 1)
    amp_med = np.full(n_win, np.nan)
    y_med = np.full(n_win, np.nan)
    cutoff = np.full(n_win, np.nan)
    n = np.bincount(which, minlength=n_win)
    for w in range(n_win):
        sel = which == w
        if not sel.any():
            continue
        amp_med[w] = np.median(a[sel])
        if y is not None:
            y_med[w] = np.median(y[sel])
        cutoff[w] = amplitude_cutoff(a[sel])
    centers = 0.5 * (edges[:-1] + edges[1:])
    mid = 0.5 * (lo + hi)
    first, second = t < mid, t >= mid
    out: Dict[str, object] = {"centers": centers, "amp_median": amp_med, "y_median": y_med,
                              "cutoff": cutoff, "n_spikes": n}
    if first.any() and second.any() and np.median(a[first]) > 0 and np.median(a[second]) > 0:
        out["amp_log2_half"] = float(np.log2(np.median(a[second]) / np.median(a[first])))
    else:
        out["amp_log2_half"] = np.nan
    out["amp_rho"] = _spearman(centers, amp_med)[0]
    overall = np.median(a) if len(a) else np.nan
    out["amp_range_pct"] = (float(100 * (np.nanmax(amp_med) - np.nanmin(amp_med)) / overall)
                            if np.isfinite(amp_med).any() and overall > 0 else np.nan)
    if y is not None and first.any() and second.any():
        out["pos_change_um"] = float(np.median(y[second]) - np.median(y[first]))
        out["pos_range_um"] = float(np.nanmax(y_med) - np.nanmin(y_med))
    else:
        out["pos_change_um"] = out["pos_range_um"] = np.nan
    out["cutoff_median"] = float(np.nanmedian(cutoff)) if np.isfinite(cutoff).any() else np.nan
    out["cutoff_max"] = float(np.nanmax(cutoff)) if np.isfinite(cutoff).any() else np.nan
    return out


# ---------------------------------------------------------------------------
# Kilosort 4 outputs
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _posix_paths_loadable():
    """Let ``np.load(allow_pickle=True)`` unpickle Linux ``PosixPath`` objects on Windows."""
    if not hasattr(pathlib, "WindowsPath") or Path is pathlib.PosixPath:
        yield
        return
    saved = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    try:
        yield
    finally:
        pathlib.PosixPath = saved


OPS_KEYS = ("dshift", "batch_size", "NT", "Nbatches", "fs", "nblocks", "tmax", "tmin",
            "n_samples", "Nchan")


def load_ops(ks_folder: Path) -> Dict[str, object]:
    """The few ``ops.npy`` entries needed for the drift trace (dshift, batch size, ...)."""
    with _posix_paths_loadable():
        ops = np.load(Path(ks_folder) / "ops.npy", allow_pickle=True).item()
    return {k: ops[k] for k in OPS_KEYS if k in ops}


def drift_summary(dshift: np.ndarray, step_um: float = 20.0) -> Dict[str, float]:
    """Summary of Kilosort's per-batch probe-motion trace (µm).

    ``dshift`` is batches x blocks; blocks are averaged into one trace.
    ``range_um`` max - min; ``p95_step_um`` 95th percentile of the absolute
    batch-to-batch change; ``n_steps`` steps larger than ``step_um``;
    ``path_um`` total distance travelled.
    """
    d = np.asarray(dshift, dtype=float)
    trace = d.mean(axis=1) if d.ndim == 2 else d
    trace = trace[np.isfinite(trace)]
    if len(trace) < 2:
        return {"range_um": np.nan, "p95_step_um": np.nan, "n_steps": 0, "path_um": np.nan,
                "sd_um": np.nan}
    step = np.abs(np.diff(trace))
    return {"range_um": float(np.ptp(trace)), "p95_step_um": float(np.percentile(step, 95)),
            "n_steps": int(np.sum(step > step_um)), "path_um": float(step.sum()),
            "sd_um": float(trace.std())}


def valid_spike_mask(raw_spike_times: np.ndarray) -> np.ndarray:
    """Spikes ``load_kilosort_data`` keeps: index >= 0 after the template-centre shift.

    Must be applied to every per-spike array (``amplitudes.npy``,
    ``spike_positions.npy``) so they stay aligned with the loader's spike times.
    """
    from ingestion._conventions import SPIKE_TEMPLATE_OFFSET
    return np.asarray(raw_spike_times).astype(np.int64) - SPIKE_TEMPLATE_OFFSET >= 0


def load_per_spike(ks_folder: Path, cluster_ids: Iterable[int],
                   with_positions: bool = True,
                   with_templates: bool = False) -> Dict[int, Dict[str, np.ndarray]]:
    """Per-spike time (s, ephys clock), amplitude and y-position for ``cluster_ids``.

    Spike times go through exactly the loader's path: template-centre shift,
    drop of negative indices, then ``_sample_counts_at`` onto the day's
    absolute sample clock. The result for a cluster therefore matches
    ``spike_times_by_cell`` of ``load_kilosort_data`` spike for spike.
    ``with_templates`` adds each spike's Kilosort template (key ``'template'``).
    """
    from ingestion._conventions import SAMPLE_RATE, SPIKE_TEMPLATE_OFFSET
    from ingestion.kilosort_data_import import _sample_counts_at

    ks_folder = Path(ks_folder)
    raw = np.load(ks_folder / "spike_times.npy")
    valid = valid_spike_mask(raw)
    st = raw.astype(np.int64)[valid] - SPIKE_TEMPLATE_OFFSET
    clu = np.load(ks_folder / "spike_clusters.npy")[valid]
    amps = np.load(ks_folder / "amplitudes.npy").ravel()[valid]
    pos = None
    if with_positions and (ks_folder / "spike_positions.npy").exists():
        pos = np.load(ks_folder / "spike_positions.npy", mmap_mode="r")[valid, 1].astype(float)
    tmpl = np.load(ks_folder / "spike_templates.npy").ravel()[valid] if with_templates else None
    ids = np.asarray(list(cluster_ids))
    keep = np.isin(clu, ids)
    sec = _sample_counts_at(ks_folder, st[keep]).astype(float) / SAMPLE_RATE
    clu_k, amp_k = clu[keep], amps[keep]
    pos_k = None if pos is None else pos[keep]
    tmpl_k = None if tmpl is None else tmpl[keep]
    order = np.lexsort((sec, clu_k))
    sec, clu_k, amp_k = sec[order], clu_k[order], amp_k[order]
    pos_k = None if pos_k is None else pos_k[order]
    tmpl_k = None if tmpl_k is None else tmpl_k[order]
    bounds = np.searchsorted(clu_k, ids)
    ends = np.searchsorted(clu_k, ids, side="right")
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for cid, b, e in zip(ids, bounds, ends):
        out[int(cid)] = {"t": sec[b:e], "amp": amp_k[b:e],
                         "y": None if pos_k is None else pos_k[b:e]}
        if tmpl_k is not None:
            out[int(cid)]["template"] = tmpl_k[b:e]
    return out


def batch_times(ks_folder: Path, ops: Dict[str, object]) -> np.ndarray:
    """Ephys-clock time (s) of the centre of each Kilosort batch in ``dshift``."""
    from ingestion._conventions import SAMPLE_RATE
    from ingestion.kilosort_data_import import _sample_counts_at, _timestamps_payload_offset

    ks_folder = Path(ks_folder)
    nt = int(ops.get("batch_size", ops.get("NT", 60000)))
    n_batches = int(np.asarray(ops["dshift"]).shape[0])
    idx = (np.arange(n_batches) * nt + nt // 2).astype(np.int64)
    ts = next(ks_folder.parent.glob("*.timestamps.dat"))
    n_samples = (ts.stat().st_size - _timestamps_payload_offset(ts)) // 4
    idx = np.minimum(idx, n_samples - 1)                 # last batch is usually partial
    return _sample_counts_at(ks_folder, idx).astype(float) / SAMPLE_RATE


def amplitude_drift(t: np.ndarray, amp: np.ndarray, win_s: float = WIN_S,
                    min_spikes: int = 100) -> Dict[str, object]:
    """Drift of a unit's spike amplitude across ``win_s`` windows of its own span.

    Windows tile ``[t[0], t[-1]]``; a window counts only with at least
    ``min_spikes`` spikes, so its median is not dominated by sampling noise.
    ``range_pct`` = (max - min of the window medians) / overall median x 100;
    ``log2_last_first`` compares the last counted window to the first.
    NaN when fewer than two windows count. A stationary unit still has a
    nonzero range from sampling noise, larger for low-rate units.
    """
    t = np.asarray(t, dtype=float)
    a = np.asarray(amp, dtype=float)
    nan = {"range_pct": np.nan, "log2_last_first": np.nan, "n_windows": 0,
           "centers": np.array([]), "medians": np.array([])}
    if len(t) < 2 * min_spikes or not t[-1] > t[0]:
        return nan
    n_win = max(1, int(np.ceil((t[-1] - t[0]) / win_s)))
    w = np.minimum(((t - t[0]) // win_s).astype(np.int64), n_win - 1)
    order = np.argsort(w, kind="stable")
    bounds = np.searchsorted(w[order], np.arange(n_win + 1))
    centers, meds = [], []
    for k in range(n_win):
        seg = a[order[bounds[k]:bounds[k + 1]]]
        if len(seg) >= min_spikes:
            centers.append(t[0] + (k + 0.5) * win_s)
            meds.append(np.median(seg))
    meds = np.asarray(meds)
    overall = np.median(a)
    if len(meds) < 2 or overall <= 0:
        return {**nan, "n_windows": len(meds)}
    return {"range_pct": float(100 * np.ptp(meds) / overall),
            "log2_last_first": float(np.log2(meds[-1] / meds[0])) if meds[0] > 0 and meds[-1] > 0 else np.nan,
            "n_windows": len(meds), "centers": np.asarray(centers), "medians": meds}
