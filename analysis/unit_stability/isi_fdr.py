"""False discovery rate from ISI violations, after Vincent & Economo (2024, eNeuro 11:ENEURO.0554-23.2024).

Their homogeneous model (Eq. 9): a cluster's spikes come from one true-positive neuron (rate f_TP)
and N contaminant neurons (together f_FP), all firing at constant rates. With FDR = x = f_FP / f_t,
ISI_v = violations / spikes and tau_e = tau - tau_c (refractory period less the sorter's censor
window),

    ISI_v = 2 tau_e f_t [ x (1 - x) + (N - 1) / (2N) x^2 ] = 2 tau_e f_t [ x - a x^2 ],
    a = (N + 1) / (2N),

so x = (1 - sqrt(1 - 4 a c)) / (2a) with c = ISI_v / (2 tau_e f_t). N = 1 is Hill et al. (2011);
N = inf is Llobet et al. (2022). Where 4ac > 1 there is no real root and the estimate is capped at
FDR_max = N / (N + 1) (their Eq. 1). Table 2 reports the mean of the N = 1 and N = inf estimates
per cluster (cap 0.75 for the pair), then the median and mean over clusters.

The paper uses the homogeneous model for the datasets without trials (Stringer et al. 2019,
Juavinett et al. 2019), with tau = 2.5 ms for every dataset.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

TAU_S = 0.0025                      # the paper's refractory period for every dataset in Table 2


def fdr_homogeneous(isi_v, f_t, tau_e: float, n_contaminants: float) -> np.ndarray:
    """FDR of each cluster for ``n_contaminants`` (np.inf allowed), capped at N / (N + 1)."""
    isi_v = np.asarray(isi_v, dtype=float)
    f_t = np.asarray(f_t, dtype=float)
    if not tau_e > 0:
        raise ValueError("tau_e must be positive")
    a = 0.5 if np.isinf(n_contaminants) else (n_contaminants + 1) / (2 * n_contaminants)
    cap = 1.0 if np.isinf(n_contaminants) else n_contaminants / (n_contaminants + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = isi_v / (2 * tau_e * f_t)
        disc = 1 - 4 * a * c
        x = np.where(disc >= 0, (1 - np.sqrt(np.clip(disc, 0, None))) / (2 * a), cap)
    return np.where(np.isfinite(c) & (f_t > 0), x, np.nan)


def fdr_table2(n_viol, n_spikes, duration_s, tau: float = TAU_S, tau_c: float = 0.0) -> Dict[str, np.ndarray]:
    """Per-cluster FDR as the paper's Table 2 averages it: mean of the N = 1 and N = inf cases."""
    n_viol = np.asarray(n_viol, dtype=float)
    n = np.asarray(n_spikes, dtype=float)
    T = np.asarray(duration_s, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        isi_v = np.where(n > 0, n_viol / n, np.nan)
        f_t = np.where(T > 0, n / T, np.nan)
    tau_e = tau - tau_c
    one = fdr_homogeneous(isi_v, f_t, tau_e, 1)
    inf = fdr_homogeneous(isi_v, f_t, tau_e, np.inf)
    return {"isi_v": isi_v, "f_t": f_t, "fdr_n1": one, "fdr_ninf": inf, "fdr": (one + inf) / 2}


def summarise(fdr, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Median and mean FDR with standard errors (bootstrap for the median), as in Table 2."""
    x = np.asarray(fdr, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    boots = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return {"n": int(len(x)), "median": float(np.median(x)), "median_se": float(boots.std(ddof=1)),
            "mean": float(x.mean()), "mean_se": float(x.std(ddof=1) / np.sqrt(len(x)))}
