"""Spike-sorting quality metrics for Kilosort 4 output: Hill contamination,
L-ratio on Kilosort PC features, and spike amplitudes in microvolts.

``hill_contamination``  Hill, Mehta & Kleinfeld (2011, J Neurosci 31:8699).
    Refractory violations r of a unit with N spikes over T seconds, if a
    fraction f_p of its spikes come from an independent Poisson source:

        r = 2 (tau_R - tau_C) N^2 f_p (1 - f_p) / T

    so with k = r T / (2 (tau_R - tau_C) N^2), f_p = (1 - sqrt(1 - 4k)) / 2.
    For k > 0.25 there is no real solution: more violations than any
    contamination level explains. That is returned as NaN with
    ``undefined=True``, never clipped. (The equation is the one reproduced by
    UltraMegaSort2000 and the Allen/IBL pipelines; the paper's full text could
    not be retrieved when this was written, 2026-12-02.)

``l_ratio``  Schmitzer-Torbert et al. (2005), as used by Chen et al. (2014,
    Open Biomed Eng J 8:60, eq. 9):

        L(C) = (1 / n_c) sum_{i not in C} [1 - CDF_chi2(df)(D2_{i,C})]

    D2 is the squared Mahalanobis distance from the cluster mean under the
    cluster covariance; df is the number of features. Thinning the cluster and
    the other spikes at the same rate leaves L unbiased.

``pc_neighbourhood_features``  On a silicon probe every spike carries PC
    features on its own template's channel set (``pc_feature_ind``). For a
    cluster we use PCs 1..n_pcs on its n_chan channels nearest the peak; a spike
    of any other template enters only if its channel set holds all of those
    channels, and its features are read at the matching positions.

``spike_amplitudes_uv``  Kilosort 4's per-spike ``amplitudes`` are the norm of
    the spike's PC features, on the same scale as its template's norm (the
    template norm is exactly ``cluster_Amplitude.tsv``). So a spike's size
    relative to its template is ``amplitude / template_norm``, and in microvolts

        amplitude / ||template|| * ptp(template @ whitening_mat_inv) * uV_per_bit.

    phy's ``amp`` column is the last two factors alone (the template's
    un-whitened peak-to-peak; checked on rat631 20251216: r = 1.000, ratio
    1.000). Per-spike values run ~1.35x higher on average because a norm also
    collects the noise in the features, which the amplitude cutoff tolerates.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

TAU_R = 0.002                     # refractory period, s (repo convention, REFRACTORY_S)
TAU_C_DEFAULT = 0.00025           # Kilosort 4 duplicate_spike_ms = 0.25 ms
L_RATIO_N_PCS = 3
L_RATIO_N_CHAN = 4
L_RATIO_MIN_SPIKES = 50


# ---------------------------------------------------------------------------
# Hill et al. 2011
# ---------------------------------------------------------------------------

def hill_contamination(n_viol, n_spikes, T, tau_r: float = TAU_R,
                       tau_c: float = TAU_C_DEFAULT) -> Dict[str, np.ndarray]:
    """``{'k', 'fp', 'undefined'}`` (arrays) from violation counts.

    ``fp`` is NaN where ``k > 0.25`` (``undefined``) or the inputs are unusable.
    """
    n_viol = np.asarray(n_viol, dtype=float)
    n = np.asarray(n_spikes, dtype=float)
    T = np.asarray(T, dtype=float)
    if not tau_r > tau_c:
        raise ValueError("tau_r must exceed tau_c")
    with np.errstate(divide="ignore", invalid="ignore"):
        k = n_viol * T / (2.0 * (tau_r - tau_c) * n ** 2)
    k = np.where((n > 1) & (T > 0), k, np.nan)
    undefined = k > 0.25
    with np.errstate(invalid="ignore"):
        fp = np.where(undefined, np.nan, (1.0 - np.sqrt(1.0 - 4.0 * np.clip(k, 0, 0.25))) / 2.0)
    fp = np.where(np.isnan(k), np.nan, fp)
    return {"k": k, "fp": fp, "undefined": undefined & ~np.isnan(k)}


def refractory_violations(st: np.ndarray, tau_r: float = TAU_R) -> int:
    """Number of inter-spike intervals shorter than ``tau_r``."""
    st = np.asarray(st, dtype=float)
    return int(np.sum(np.diff(st) < tau_r)) if len(st) > 1 else 0


# ---------------------------------------------------------------------------
# L-ratio
# ---------------------------------------------------------------------------

def mahalanobis_sq(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of each row of ``x`` (pseudo-inverse covariance)."""
    inv = np.linalg.pinv(cov)
    d = np.asarray(x, float) - mean
    return np.einsum("ij,jk,ik->i", d, inv, d)


def l_ratio(cluster_feats: np.ndarray, other_feats: np.ndarray,
            min_spikes: int = L_RATIO_MIN_SPIKES) -> float:
    """L-ratio of a cluster given its features and those of all other spikes."""
    c = np.asarray(cluster_feats, float)
    o = np.asarray(other_feats, float)
    if c.ndim != 2 or len(c) < max(min_spikes, c.shape[1] + 1):
        return np.nan
    if len(o) == 0:
        return 0.0
    mean = c.mean(axis=0)
    cov = np.cov(c, rowvar=False)
    d2 = mahalanobis_sq(o, mean, cov)
    return float(np.sum(stats.chi2.sf(d2, df=c.shape[1])) / len(c))


def template_channel_positions(pc_ind: np.ndarray, chans: np.ndarray) -> np.ndarray:
    """For each template, the column of each of ``chans`` in its ``pc_feature_ind`` row.

    Returns (n_templates, len(chans)) int, -1 where a template lacks the channel.
    """
    pc_ind = np.asarray(pc_ind)
    chans = np.asarray(chans)
    match = pc_ind[:, :, None] == chans[None, None, :]          # (n_t, n_feat_chan, n_chans)
    pos = np.where(match.any(axis=1), match.argmax(axis=1), -1)
    return pos


def pc_neighbourhood_features(pc: np.ndarray, pc_ind: np.ndarray, spike_templates: np.ndarray,
                              chans: np.ndarray, n_pcs: int = L_RATIO_N_PCS
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Features of every spike whose template covers all of ``chans``.

    ``pc`` is (n_spikes, n_pc, n_feat_chan) for the spikes in ``spike_templates``.
    Returns ``(keep, feats)``: a boolean mask over those spikes and the
    (keep.sum(), n_pcs * len(chans)) feature matrix, ordered channel-major
    as ``chans``.
    """
    pos = template_channel_positions(pc_ind, chans)             # (n_templates, n_chans)
    ok_t = (pos >= 0).all(axis=1)
    st = np.asarray(spike_templates)
    keep = ok_t[st]
    p = pos[st[keep]]                                           # (n_keep, n_chans)
    rows = np.flatnonzero(keep)
    sub = np.asarray(pc)[rows][:, :n_pcs, :]                    # (n_keep, n_pcs, n_feat_chan)
    feats = np.take_along_axis(sub, p[:, None, :].repeat(n_pcs, axis=1), axis=2)
    return keep, feats.transpose(0, 2, 1).reshape(len(rows), -1).astype(float)


# ---------------------------------------------------------------------------
# Amplitudes in microvolts
# ---------------------------------------------------------------------------

def unwhitened_peak_ptp(templates: np.ndarray, winv: Optional[np.ndarray]) -> np.ndarray:
    """Peak-to-peak of each template on its largest channel, after un-whitening."""
    t = np.asarray(templates, dtype=np.float32)
    if winv is not None:
        t = t @ np.asarray(winv, dtype=np.float32)
    return np.ptp(t, axis=1).max(axis=1).astype(float)


def template_norms(templates: np.ndarray) -> np.ndarray:
    """Frobenius norm of each (whitened) template = Kilosort 4's cluster ``Amplitude``."""
    t = np.asarray(templates, dtype=np.float32)
    return np.linalg.norm(t.reshape(len(t), -1), axis=1).astype(float)


def spike_amplitudes_uv(amplitudes: np.ndarray, spike_templates: np.ndarray, peak_ptp: np.ndarray,
                        uv_per_bit: float, template_norm: np.ndarray) -> np.ndarray:
    """Per-spike amplitude in microvolts (see module docstring)."""
    st = np.asarray(spike_templates)
    return (np.asarray(amplitudes, dtype=float) / np.asarray(template_norm, float)[st]
            * np.asarray(peak_ptp, float)[st] * float(uv_per_bit))


_SCALING_RE = re.compile(r'spikeScalingToUv="([0-9.eE+-]+)"')


def trodes_uv_per_bit(trodesconf_text: str) -> float:
    """``spikeScalingToUv`` from a Trodes config; raises if absent or inconsistent."""
    vals = {float(v) for v in _SCALING_RE.findall(trodesconf_text)}
    if not vals:
        raise ValueError("no spikeScalingToUv in the Trodes config")
    if len(vals) > 1:
        raise ValueError(f"channels disagree on spikeScalingToUv: {sorted(vals)}")
    return vals.pop()


def find_trodesconf(ks_folder: Path) -> Path:
    """The ``.trodesconf`` of the recording whose ``.kilosort`` directory holds ``ks_folder``."""
    rec_dir = Path(ks_folder).parent                            # <stem>.kilosort
    stem = rec_dir.name[: -len(".kilosort")] if rec_dir.name.endswith(".kilosort") else rec_dir.name
    cand = rec_dir.parent / f"{stem}.trodesconf"
    if cand.exists():
        return cand
    found = sorted(rec_dir.parent.glob("*.trodesconf"))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"no unique .trodesconf for {rec_dir}")


def chunk_rows(n_rows: int, frac: float, n_chunks: int = 20) -> np.ndarray:
    """Row indices of ``n_chunks`` evenly spaced contiguous chunks covering ``frac`` of rows."""
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    if frac == 1:
        return np.arange(n_rows)
    size = max(1, int(round(n_rows * frac / n_chunks)))
    starts = np.linspace(0, max(n_rows - size, 0), n_chunks).astype(np.int64)
    return np.unique(np.concatenate([np.arange(s, min(s + size, n_rows)) for s in starts]))
