"""Waveform features and a fast-spiking / regular-spiking split for Kilosort units.

``modal_templates``     each cluster's most frequent ``spike_templates`` entry
                        (and how much of the cluster it accounts for), so a
                        curated merge still gets a waveform. ``scripts/paper/
                        fig34_data.py`` assumes cluster id == template index and
                        returns NaN for merges.
``unit_waveform``       that template un-whitened with ``whitening_mat_inv``, on
                        its largest peak-to-peak channel, oriented trough-first.
                        97-99 % of templates in these recordings are positive-
                        going, so each waveform is flipped before measuring;
                        ``positive`` records which ones were.
``trough_to_peak_ms``   cubic-spline (x10) time from the trough to the following
                        peak; same function as ``fig34_data.trough_to_peak_ms``.
``half_width_ms``       full width of the trough at half its depth.
``peak_trough_ratio``   |following peak| / |trough|.
``burst_index``         share of ISIs shorter than 6 ms.
``waveform_table``      all of the above for a list of clusters, from a
                        ``kilosort4`` folder.
``fit_fs_rs``           a data-driven trough-to-peak cut: a Gaussian mixture with
                        K chosen by BIC (narrowest component = FS, the rest = RS),
                        the KDE valley between FS and the main RS component, and a
                        guard band where neither class's posterior reaches
                        ``min_posterior``.
``apply_fs_rs``         'FS' / 'RS' / 'unclassified' from a fitted cut.

Assumptions: Kilosort 4 output at 30 kHz (``ingestion/_conventions.SAMPLE_RATE``);
``templates.npy`` is ``(n_templates, n_time, n_channels)`` and whitened;
``spike_templates.npy`` and ``spike_clusters.npy`` are parallel per-spike arrays.
Templates are band-passed (Kilosort's 300 Hz high-pass), so absolute widths are
shorter than widths from wide-band mean waveforms; the cut is fitted on this
data, not imported from the literature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

SAMPLE_RATE = 30000.0
UPSAMPLE = 10
BURST_ISI_S = 0.006
REFERENCE_CUT_MS = 0.4          # make_figure3.NARROW_MS, kept as the sensitivity cut


# ---------------------------------------------------------------------------
# Single-waveform measures
# ---------------------------------------------------------------------------

def _spline(w: np.ndarray, upsample: int = UPSAMPLE):
    from scipy.interpolate import CubicSpline
    x = np.arange(len(w))
    xf = np.linspace(0, len(w) - 1, (len(w) - 1) * upsample + 1)
    return xf, CubicSpline(x, w)(xf)


def trough_to_peak_ms(w: np.ndarray, upsample: int = UPSAMPLE) -> float:
    """Time from the trough of a negative-going spike to the following peak."""
    w = np.asarray(w, dtype=float)
    xf, wf = _spline(w, upsample)
    i = int(np.argmin(wf))
    if i >= len(wf) - 2:
        return np.nan
    j = i + int(np.argmax(wf[i:]))
    return float((xf[j] - xf[i]) / SAMPLE_RATE * 1e3)


def half_width_ms(w: np.ndarray, upsample: int = UPSAMPLE) -> float:
    """Full width of the trough at half its depth (relative to zero)."""
    w = np.asarray(w, dtype=float)
    xf, wf = _spline(w, upsample)
    i = int(np.argmin(wf))
    half = wf[i] / 2.0
    if not half < 0:
        return np.nan
    left = np.where(wf[:i] > half)[0]
    right = np.where(wf[i:] > half)[0]
    if left.size == 0 or right.size == 0:
        return np.nan
    return float((xf[i + right[0]] - xf[left[-1]]) / SAMPLE_RATE * 1e3)


def peak_trough_ratio(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    i = int(np.argmin(w))
    if w[i] >= 0 or i >= len(w) - 1:
        return np.nan
    return float(abs(w[i:].max()) / abs(w[i]))


def burst_index(spike_times: np.ndarray, isi_s: float = BURST_ISI_S) -> float:
    st = np.asarray(spike_times, dtype=float)
    if st.size < 3:
        return np.nan
    return float(np.mean(np.diff(st) < isi_s))


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def modal_templates(spike_templates: np.ndarray, spike_clusters: np.ndarray,
                    cluster_ids: Iterable[int]) -> Dict[int, tuple]:
    """``{cid: (template_index, purity)}``; ``(-1, nan)`` for an empty cluster.

    One pass over the spikes (sort by cluster) rather than a boolean mask per
    cluster, since a recording holds 10^7-10^8 spikes.
    """
    st = np.asarray(spike_templates).ravel().astype(np.int64)
    sc = np.asarray(spike_clusters).ravel().astype(np.int64)
    order = np.argsort(sc, kind="stable")
    sc_s, st_s = sc[order], st[order]
    out = {}
    for cid in cluster_ids:
        cid = int(cid)
        lo, hi = np.searchsorted(sc_s, cid), np.searchsorted(sc_s, cid, side="right")
        if hi <= lo:
            out[cid] = (-1, np.nan)
            continue
        counts = np.bincount(st_s[lo:hi])
        k = int(counts.argmax())
        out[cid] = (k, float(counts[k] / (hi - lo)))
    return out


def unit_waveform(template: np.ndarray, winv: Optional[np.ndarray] = None) -> dict:
    """Peak-channel waveform of one ``(n_time, n_channels)`` template, trough-first."""
    t = np.asarray(template, dtype=float)
    unwhitened = winv is not None and winv.shape[0] == t.shape[1]
    if unwhitened:
        t = t @ winv
    ch = int(np.ptp(t, axis=0).argmax())
    w = t[:, ch].copy()
    positive = bool(abs(w.max()) > abs(w.min()))
    if positive:
        w = -w
    return {"waveform": w, "peak_channel": ch, "positive": positive, "unwhitened": unwhitened}


def waveform_table(ks_folder: Path, cluster_ids: Sequence[int],
                   spike_times: Optional[Sequence[np.ndarray]] = None) -> tuple:
    """``(DataFrame, {cid: waveform})`` for ``cluster_ids`` from a ``kilosort4`` folder.

    ``spike_times`` (parallel to ``cluster_ids``) adds rate-free spike-train
    descriptors (burst index); rates are added by the caller over its window.
    """
    ks_folder = Path(ks_folder)
    templates = np.load(ks_folder / "templates.npy", mmap_mode="r")
    winv_path = ks_folder / "whitening_mat_inv.npy"
    winv = np.load(winv_path) if winv_path.exists() else None
    mt = modal_templates(np.load(ks_folder / "spike_templates.npy"),
                         np.load(ks_folder / "spike_clusters.npy"), cluster_ids)
    rows, waves = [], {}
    for n, cid in enumerate(cluster_ids):
        cid = int(cid)
        k, purity = mt[cid]
        row = {"cluster_id": cid, "template": k, "template_purity": purity,
               "cid_is_template": k == cid}
        if k < 0 or k >= templates.shape[0]:
            row.update({"peak_channel": -1, "positive": False, "unwhitened": False,
                        "t2p_ms": np.nan, "half_width_ms": np.nan, "pt_ratio": np.nan})
        else:
            u = unit_waveform(templates[k], winv)
            w = u.pop("waveform")
            waves[cid] = w.astype(np.float32)
            row.update(u)
            row.update({"t2p_ms": trough_to_peak_ms(w), "half_width_ms": half_width_ms(w),
                        "pt_ratio": peak_trough_ratio(w)})
        if spike_times is not None:
            row["burst_index"] = burst_index(spike_times[n])
        rows.append(row)
    return pd.DataFrame(rows), waves


# ---------------------------------------------------------------------------
# FS / RS split
# ---------------------------------------------------------------------------

def fit_fs_rs(t2p_ms: np.ndarray, min_posterior: float = 0.9, random_state: int = 0,
              grid_step_ms: float = 0.001, max_components: int = 4) -> dict:
    """Fit a two-class cut on trough-to-peak times.

    A Gaussian mixture with K = 1..``max_components`` components is fitted and K is
    chosen by BIC. The narrowest component is FS; every other component is RS.
    More than two components are allowed because the broad-spike distribution is
    right-skewed: forced into one Gaussian, its long tail inflates the RS variance
    until the RS posterior swallows the narrow mode (cohort 7 pooled: FS posterior
    >= 0.9 only below 0.23 ms with K = 2). If BIC picks K = 1 the classes still come
    from a K = 2 fit, and ``bimodal_bic`` is False.

    Returns the chosen mixture (means, sds, weights, ``k``), BIC per K, the KDE
    valley between the FS mean and the main RS mean (``None`` if the density has no
    local minimum there), the P(FS) = 0.5 point, the cut actually used (the valley
    if there is one, else the 0.5 point) and the guard band ``[fs_max, rs_min]``:
    at or below ``fs_max`` P(FS) >= ``min_posterior``, at or above ``rs_min``
    P(RS) >= ``min_posterior``. Units in between are 'unclassified'.
    """
    from scipy.stats import gaussian_kde
    from sklearn.mixture import GaussianMixture

    x = np.asarray(t2p_ms, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError(f"need >= 20 finite widths, got {x.size}")
    X = x[:, None]
    fits = {k: GaussianMixture(k, random_state=random_state, n_init=5).fit(X)
            for k in range(1, max_components + 1)}
    bics = {k: float(g.bic(X)) for k, g in fits.items()}
    k_best = min(bics, key=bics.get)
    g = fits[max(k_best, 2)]
    order = np.argsort(g.means_.ravel())
    means = g.means_.ravel()[order]
    sds = np.sqrt(g.covariances_.ravel()[order])
    weights = g.weights_[order]
    main_rs = means[1:][np.argmax(weights[1:])]             # the heaviest broad component

    grid = np.arange(max(0.0, x.min() - 0.05), x.max() + 0.05, grid_step_ms)
    p_fs = g.predict_proba(grid[:, None])[:, order[0]]
    between = (grid >= means[0]) & (grid <= main_rs)
    gb = grid[between]
    eq = float(gb[np.argmin(np.abs(p_fs[between] - 0.5))]) if gb.size else float(
        (means[0] + main_rs) / 2)

    kde = gaussian_kde(x)
    dens = kde(gb) if gb.size else np.array([])
    valley = None
    if dens.size >= 3:
        k = int(np.argmin(dens))
        if 0 < k < dens.size - 1 and dens[k] < dens[0] and dens[k] < dens[-1]:
            valley = float(gb[k])
    cut = valley if valley is not None else eq

    # Contiguous runs from each side of the cut, so a far-tail posterior flip (a
    # narrow RS component, unequal variances) cannot re-label wide units as FS.
    fs_ok = p_fs >= min_posterior
    rs_ok = p_fs <= 1 - min_posterior
    below, above = grid <= cut, grid >= cut
    fs_max = -np.inf
    if np.any(fs_ok & below):
        idx = np.where(below)[0][::-1]                       # walk left from the cut
        run = idx[fs_ok[idx]]
        fs_max = float(grid[run.max()]) if run.size else -np.inf
    rs_min = float(grid[above][rs_ok[above]].min()) if np.any(rs_ok & above) else np.inf
    fs_max, rs_min = min(fs_max, cut), max(rs_min, cut)
    return {"n": int(x.size), "k": int(g.n_components), "k_bic": int(k_best), "bics": bics,
            "means": means, "sds": sds, "weights": weights,
            "bic1": bics[1], "bic2": bics[2], "bimodal_bic": bool(k_best > 1),
            "valley": valley, "equal_posterior": eq, "cut": float(cut),
            "fs_max": fs_max, "rs_min": rs_min, "min_posterior": float(min_posterior)}


def apply_fs_rs(t2p_ms: np.ndarray, fit: dict) -> np.ndarray:
    """'FS' at or below ``fit['fs_max']``, 'RS' at or above ``fit['rs_min']``, else 'unclassified'."""
    x = np.asarray(t2p_ms, dtype=float)
    out = np.full(x.shape, "unclassified", dtype=object)
    out[x <= fit["fs_max"]] = "FS"
    out[x >= fit["rs_min"]] = "RS"
    out[~np.isfinite(x)] = "unclassified"
    return out


def apply_reference_cut(t2p_ms: np.ndarray, cut_ms: float = REFERENCE_CUT_MS) -> np.ndarray:
    """The single 0.4 ms cut of ``scripts/paper/make_figure3.py`` (no guard band)."""
    x = np.asarray(t2p_ms, dtype=float)
    out = np.where(x < cut_ms, "FS", "RS").astype(object)
    out[~np.isfinite(x)] = "unclassified"
    return out
