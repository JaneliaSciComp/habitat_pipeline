"""Identity coding direction and the power of Figure 3's per-cell test (2026-12-03).

Two questions about Figure 3 (partner and housing-group decoding, five merge-day rats):

1. ``coding_direction_projection``: where along an identity axis is the population around encounter
   onset? The axis is the difference of the two classes' mean z-scored rates in a response window,
   fitted on training encounters only (repeated stratified K-fold); held-out encounters are projected
   bin by bin over the whole peri-onset window. A separation already present before onset is a slow
   state or drift difference, not an evoked one. ``projection_null`` refits the axis on shuffled labels.

2. ``cell_test`` / ``subsample_power``: would the per-cell test have found cells in the rats where it
   found none, had they coded identity like the rats where it did? ``cell_test`` reimplements the
   manuscript's single-cell test (``_lda_decoding.single_cell_lda_decode``: six 0.5-s rate bins from
   -1 to 2 s, StandardScaler, LDA, stratified 5-fold CV with ``random_state=42``, balanced accuracy,
   permutation p, BH within the rat) vectorised over cells and permutations, so it can be rerun on
   many subsamples. It differs from the manuscript in two ways, both checked against the published
   counts by the caller: folds are drawn once from the true labels and reused for every permutation
   (the manuscript re-stratifies on the shuffled labels), and a small ridge (``RIDGE`` x mean
   variance) replaces sklearn's SVD rank cut for singular covariances.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

RIDGE = 1e-6


# --------------------------------------------------------------------------
# features from the cached 50-ms counts
# --------------------------------------------------------------------------
def window_rates(counts: np.ndarray, edges: np.ndarray, lo: float, hi: float, bin_s: float) -> np.ndarray:
    """(events, cells, n_bins) rates in consecutive ``bin_s`` bins over [lo, hi), from finer counts."""
    fine = float(np.median(np.diff(edges)))
    k = int(round(bin_s / fine))
    i0 = int(np.argmin(np.abs(edges - lo)))
    n_bins = int(round((hi - lo) / bin_s))
    if not np.isclose(edges[i0], lo) or not np.isclose(k * fine, bin_s):
        raise ValueError("window does not fall on the count grid")
    sl = counts[:, :, i0:i0 + k * n_bins].astype(float)
    return sl.reshape(sl.shape[0], sl.shape[1], n_bins, k).sum(-1) / bin_s


def sliding_rates(counts: np.ndarray, edges: np.ndarray, width_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rates in a ``width_s`` window slid one fine bin at a time; returns (centres, events x cells x t)."""
    fine = float(np.median(np.diff(edges)))
    k = int(round(width_s / fine))
    c = np.cumsum(np.concatenate([np.zeros(counts.shape[:2] + (1,)), counts.astype(float)], axis=2), axis=2)
    r = (c[:, :, k:] - c[:, :, :-k]) / width_s
    centres = edges[:len(edges) - k] + width_s / 2
    return centres, r


# --------------------------------------------------------------------------
# vectorised single-cell LDA with permutations
# --------------------------------------------------------------------------
def _standardise(X: np.ndarray) -> np.ndarray:
    """StandardScaler over events, per cell and feature (as ``_prepare_lda_features``)."""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return np.where(sd > 0, (X - mu) / np.where(sd > 0, sd, 1), 0.0)


def folds_for(y: np.ndarray, n_folds: int = 5, seed: int = 42):
    counts = np.unique(y, return_counts=True)[1]
    cv = StratifiedKFold(n_splits=min(n_folds, int(counts.min())), shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def lda_balanced_accuracy(X: np.ndarray, Y: np.ndarray, folds) -> np.ndarray:
    """Mean-over-folds balanced accuracy of two-class LDA for each cell and each label row.

    X: (events, cells, features), already standardised. Y: (perms, events) in {0, 1}.
    Returns (perms, cells).
    """
    n_ev, n_cells, n_f = X.shape
    P = Y.shape[0]
    out = np.zeros((P, n_cells))
    eye = np.eye(n_f)
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]                                   # (ntr, C, F)
        Ytr, Yte = Y[:, tr].astype(float), Y[:, te]
        n1 = Ytr.sum(1)                                           # (P,)
        n0 = len(tr) - n1
        s1 = np.einsum("pn,ncf->pcf", Ytr, Xtr)
        s_all = Xtr.sum(0)[None]
        mu1 = s1 / n1[:, None, None]
        mu0 = (s_all - s1) / n0[:, None, None]
        xx = np.einsum("ncf,ncg->cfg", Xtr, Xtr)[None]            # (1, C, F, F)
        S = (xx - n1[:, None, None, None] * mu1[..., :, None] * mu1[..., None, :]
             - n0[:, None, None, None] * mu0[..., :, None] * mu0[..., None, :]) / (len(tr) - 2)
        tr_ = np.trace(S, axis1=-2, axis2=-1)[..., None, None] / n_f
        S = S + RIDGE * np.maximum(tr_, 1e-12) * eye
        w = np.linalg.solve(S, (mu1 - mu0)[..., None])[..., 0]    # (P, C, F)
        b = -0.5 * np.einsum("pcf,pcf->pc", w, mu1 + mu0) + np.log(n1 / n0)[:, None]
        score = np.einsum("ncf,pcf->pnc", Xte, w) + b[:, None, :]  # (P, nte, C)
        pred = score > 0
        truth = Yte.astype(bool)[:, :, None]
        tp = (pred & truth).sum(1)
        tn = (~pred & ~truth).sum(1)
        pos = truth.sum(1)
        neg = (~truth).sum(1)
        out += 0.5 * (tp / np.maximum(pos, 1) + tn / np.maximum(neg, 1))
    return out / len(folds)


def fold_ids(Y: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """(perms, events) test-fold index of each event, stratified on each row's own labels.

    As the manuscript's null: ``StratifiedKFold(shuffle=True, random_state=42)`` is rebuilt on
    every shuffled label vector, so folds change with the shuffle.
    """
    out = np.empty(Y.shape, dtype=np.int8)
    for p, y in enumerate(Y):
        for f, (_, te) in enumerate(folds_for(y, n_folds, seed)):
            out[p, te] = f
    return out


def lda_cv_scores(X: np.ndarray, Y: np.ndarray, fids: np.ndarray, metric: str = "accuracy",
                  cell_chunk: int = 48) -> np.ndarray:
    """Mean-over-folds CV score of two-class LDA, each label row with its own folds.

    X: (events, cells, features) standardised; Y: (perms, events) in {0, 1}; fids: (perms, events).
    Returns (perms, cells). Same arithmetic as ``lda_balanced_accuracy`` with masks in place of
    index sets, so that every permutation can carry its own folds.
    """
    n_ev, n_cells, n_f = X.shape
    P = Y.shape[0]
    n_folds = int(fids.max()) + 1
    out = np.zeros((P, n_cells))
    eye = np.eye(n_f)
    Yf = Y.astype(float)
    for c0 in range(0, n_cells, cell_chunk):
        Xc = X[:, c0:c0 + cell_chunk]                               # (n, C, F)
        C = Xc.shape[1]
        XX = np.einsum("ncf,ncg->ncfg", Xc, Xc).reshape(n_ev, -1)   # (n, C*F*F)
        acc = np.zeros((P, C))
        for f in range(n_folds):
            tr = (fids != f).astype(float)                          # (P, n)
            te = fids == f
            w1, w0 = tr * Yf, tr * (1 - Yf)
            n1, n0 = w1.sum(1), w0.sum(1)
            ntr = n1 + n0
            mu1 = np.einsum("pn,ncf->pcf", w1, Xc) / n1[:, None, None]
            mu0 = np.einsum("pn,ncf->pcf", w0, Xc) / n0[:, None, None]
            xx = (tr @ XX).reshape(P, C, n_f, n_f)
            S = (xx - n1[:, None, None, None] * mu1[..., :, None] * mu1[..., None, :]
                 - n0[:, None, None, None] * mu0[..., :, None] * mu0[..., None, :]) / (ntr - 2)[:, None, None, None]
            tr_ = np.trace(S, axis1=-2, axis2=-1)[..., None, None] / n_f
            S = S + RIDGE * np.maximum(tr_, 1e-12) * eye
            w = np.linalg.solve(S, (mu1 - mu0)[..., None])[..., 0]
            b = -0.5 * np.einsum("pcf,pcf->pc", w, mu1 + mu0) + np.log(n1 / n0)[:, None]
            pred = (np.einsum("ncf,pcf->pnc", Xc, w) + b[:, None, :]) > 0
            truth = Y.astype(bool)[:, :, None]
            tem = te[:, :, None]
            correct = (pred == truth) & tem
            if metric == "accuracy":
                acc += correct.sum(1) / te.sum(1)[:, None]
            else:
                pos, neg = (truth & tem), (~truth & tem)
                acc += 0.5 * ((correct & truth).sum(1) / np.maximum(pos.sum(1), 1)
                              + (correct & ~truth).sum(1) / np.maximum(neg.sum(1), 1))
        out[:, c0:c0 + C] = acc / n_folds
    return out


def cell_test(X: np.ndarray, y: np.ndarray, n_perm: int = 1000, refine_p: float = 0.05,
              n_refine: int = 20000, seed: int = 0, chunk: int = 250,
              metric: str = "accuracy") -> Dict[str, np.ndarray]:
    """Per-cell CV score and add-one permutation p, refined for cells with p < ``refine_p``.

    X: (events, cells, features) raw rates; y: two-class labels. The tested statistic is plain
    accuracy, as in ``refine_permutation_fdr`` (the figure plots balanced accuracy, also returned).
    """
    y = (np.asarray(y) == np.unique(y)[1]).astype(int)
    Xs = _standardise(X)
    fid0 = fold_ids(y[None])
    obs = lda_cv_scores(Xs, y[None], fid0, metric)[0]
    bacc = lda_cv_scores(Xs, y[None], fid0, "balanced_accuracy")[0]
    rng = np.random.default_rng(seed)

    def exceed(cells: np.ndarray, n: int) -> np.ndarray:
        k = np.zeros(len(cells))
        for start in range(0, n, chunk):
            m = min(chunk, n - start)
            Y = np.array([rng.permutation(y) for _ in range(m)])
            null = lda_cv_scores(Xs[:, cells], Y, fold_ids(Y), metric)
            k += (null >= obs[cells][None] - 1e-12).sum(0)
        return k

    all_cells = np.arange(X.shape[1])
    k = exceed(all_cells, n_perm)
    n = np.full(X.shape[1], n_perm)
    p = (1 + k) / (1 + n)
    hot = all_cells[p < refine_p]
    if len(hot) and n_refine > n_perm:
        k[hot] += exceed(hot, n_refine - n_perm)
        n[hot] = n_refine
        p = (1 + k) / (1 + n)
    return {"score": obs, "balanced_accuracy": bacc, "p": p, "n_perm": n}


def bh(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of discoveries."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    keep = np.zeros(m, bool)
    if ok.any():
        keep[order[:np.flatnonzero(ok).max() + 1]] = True
    return keep


def subsample(y: np.ndarray, n_per_class: Dict, rng) -> np.ndarray:
    """Indices of a random subsample with ``n_per_class[label]`` events of each class."""
    idx = [rng.choice(np.flatnonzero(y == lab), size=int(n), replace=False)
           for lab, n in n_per_class.items()]
    return np.sort(np.concatenate(idx))


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(1 - (1 - conf) / 2, k + 1, n - k))


# --------------------------------------------------------------------------
# coding direction
# --------------------------------------------------------------------------
def coding_direction_projection(resp: np.ndarray, traj: np.ndarray, y: np.ndarray,
                                n_folds: int = 5, n_repeats: int = 10, seed: int = 0) -> np.ndarray:
    """Held-out projection of every encounter onto the identity axis, averaged over repeats.

    resp: (events, cells) rates in the response window (the axis is fitted on these).
    traj: (events, cells, t) rates over the peri-onset window (these are projected).
    y: two-class labels. The axis is the difference of class means of training-set z-scores
    (class 1 minus class 0), unit length; z-scoring uses training means and SDs of ``resp``.
    Returns (events, t).
    """
    y = (np.asarray(y) == np.unique(y)[1]).astype(int)
    proj = np.zeros((len(y), traj.shape[2]))
    seen = np.zeros(len(y))
    for r in range(n_repeats):
        for tr, te in folds_for(y, n_folds, seed + r):
            mu = resp[tr].mean(0)
            sd = resp[tr].std(0)
            ok = sd > 0
            z = (resp[tr][:, ok] - mu[ok]) / sd[ok]
            cd = z[y[tr] == 1].mean(0) - z[y[tr] == 0].mean(0)
            norm = np.linalg.norm(cd)
            if norm == 0:
                continue
            cd /= norm
            zt = (traj[te][:, ok, :] - mu[ok][None, :, None]) / sd[ok][None, :, None]
            proj[te] += np.einsum("ect,c->et", zt, cd)
            seen[te] += 1
    return proj / np.maximum(seen, 1)[:, None]


def separation(proj: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Class-1 minus class-0 mean projection at each time."""
    y = (np.asarray(y) == np.unique(y)[1]).astype(int)
    return proj[y == 1].mean(0) - proj[y == 0].mean(0)


def projection_null(resp: np.ndarray, traj: np.ndarray, y: np.ndarray, n_shuffles: int = 200,
                    seed: int = 0, n_repeats: int = 2) -> np.ndarray:
    """Separation time courses with the labels shuffled (axis refitted each time): (shuffles, t)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_shuffles, traj.shape[2]))
    for s in range(n_shuffles):
        ys = rng.permutation(y)
        out[s] = separation(coding_direction_projection(resp, traj, ys, n_repeats=n_repeats,
                                                        seed=seed + 1000 + s), ys)
    return out
