"""
Partner-identity decoding controls (I/O-free core).

The published per-cell partner-identity result
(:func:`analysis.event_decoding.decode_opponent_identity.decode_opponent_identity_population`:
EC events, top-2 opponents, window -1..2 s, 0.5 s bins, 5-fold LDA) is scored
with shuffled stratified folds and tested against a free label shuffle. Both
choices assume the events are exchangeable across the whole session. They are
not when the two partners are met at different times of the session (in
rat631 they are) and firing rates drift: a cell that merely fires less as the
session goes on then "decodes" the partner, and a free shuffle calls it
significant because the shuffle destroys the partner/time relation too.

This module re-tests the effect under time-aware folds and nulls, and adds a
time course, a power curve, covariate matching and proximity-defined events.
It follows the I/O-free-core + thin-wrapper split of
:mod:`analysis.partner_distance.decode_partner_distance`: everything here
takes plain arrays (spike-time arrays, event times, label vectors) and returns
arrays or dicts; loading and clock alignment live in
:mod:`analysis.identity_controls.run_identity_controls`.

The shared LDA core (:mod:`analysis.event_decoding._lda_decoding`) is not
reused, deliberately: its splitter is fixed (and must stay fixed, see
``HZ-STAT-005``), and these controls need caller-supplied folds, caller-supplied
nulls and of the order of 10^6 fits. The LDA here is the same classical model
(class means, pooled within-class covariance, training-frequency priors),
vectorised over cells; ``tests/test_identity_controls.py`` proves it agrees
with ``sklearn.discriminant_analysis.LinearDiscriminantAnalysis`` and that
:func:`event_features` reproduces the published features exactly.

Headline statistic
------------------
**Population identity score** = mean over cells of the cross-validated balanced
accuracy. It is one number per animal-recording, so it is one test, its
permutation p-value has resolution ``1 / (n_shuffles + 1)``, and it needs no
correction across cells.

Statistical notes
-----------------
* **Folds are contiguous in time**, not shuffled. :func:`time_block_folds`
  sorts the events by time and cuts them into ``n_splits`` consecutive
  segments, so a test event is never bracketed by training events a few
  seconds either side of it. Events arrive in bouts and rates drift, so
  interleaved folds let the classifier learn "what the population looks like
  around minute 40" and be tested on minute 40. Fold ids are an *input* to
  every scoring function here; this module provides no shuffled fold builder.
  Contiguous folds do **not** by themselves remove a monotonic confound (a
  classifier trained on "late = partner B" still extrapolates to a later
  block); that is what the block-restricted null is for.
* **The score is the pooled out-of-fold balanced accuracy**, not a mean of
  per-fold scores. Predictions from all folds are concatenated and the recall
  of each class is computed once, over all its events. A contiguous fold can
  contain one class only (that is the confound being controlled), and a
  per-fold balanced accuracy is undefined or degenerate there. Chance for the
  pooled balanced accuracy is ``1 / n_classes`` whatever the class imbalance.
* **Three nulls, in increasing strictness about time**:

  - *free label shuffle* (:func:`free_label_permutations`) — preserves the
    features and the class counts; breaks every relation between label and
    anything else, including time. Assumes events are exchangeable across the
    whole session. This is the published null, kept for comparison.
  - *block label shuffle* (:func:`block_label_permutations`) — labels are
    permuted only within consecutive ``block_s`` windows. Preserves each
    block's partner mix, hence everything slower than a block: rate drift, the
    changing partner mix, slow state changes. Breaks only the label/feature
    relation *within* a block. Assumes exchangeability within a block. A block
    holding one class contributes nothing; if most blocks are like that the
    null has no freedom and cannot reject at any effect size — check
    :func:`block_permutation_capacity` and the ``p_floor`` / ``resolvable``
    fields of :func:`label_permutation_test` before reading a non-rejection
    (the same trap as an under-budgeted FDR screen).
  - *circular shift* (:func:`circular_shift_test`) — all event times move
    together by a random offset. Preserves the label sequence, the event
    spacing and each spike train's autocorrelation; breaks event/spike
    alignment. Assumes stationarity, so it is weaker against a monotonic drift
    than contiguous folds + block shuffle.

* **The block shuffle is approximate under drift, not exact.** What drifts
  *within* a block is still attributed to identity. Measured on 200 synthetic
  sessions with no identity tuning, a +-40-80 % monotonic rate drift and the
  partner mix going from 90/10 to 10/90 over two hours
  (``tests/test_identity_controls.py::_drift_session``, seeds 1000-1199, 199
  permutations, alpha = 0.05), the rejection rates were: published scheme
  (shuffled folds + free shuffle) 200/200; contiguous folds + free shuffle
  195/200; contiguous folds + 900 s block shuffle **18/200 = 9.0 %** (exact
  95 % CI 5.4-13.9 %); 450 s blocks 13/200 = 6.5 % (3.5-10.9 %); 900 s blocks
  with a ``(-2, -1)`` s per-event baseline subtracted 6/200 = 3.0 %
  (1.1-6.4 %). So the 900 s block shuffle without a baseline removes almost
  all of the drift artefact but is mildly anti-conservative when drift is that
  strong; shorter blocks or the per-event baseline tighten it, at the price of
  fewer exchangeable events (:func:`block_permutation_capacity`).
* **One relabelling per permutation index, shared by every cell.** The
  population score is a mean over cells, and its null must be the mean over
  cells of one coherent relabelling; independent permutations per cell would
  shrink the null's variance and make the test anti-conservative (same reason
  as in ``_lda_decoding.compute_population_significance``).
* **Per-cell FDR is deliberately not the headline.** 1000 permutations across
  149-576 cells cannot resolve it: ``fdr_resolution(149, 1000)`` gives a best
  achievable q of 0.149 and ``fdr_resolution(576, 1000)`` gives 0.575, both
  above alpha = 0.05 (see :func:`analysis._common._stats_utils.fdr_resolution`).
  ``p_per_cell`` is returned for description; the count of cells above their
  own null 95th percentile is tested as a single statistic against its own
  permutation distribution instead.
* All p-values use the add-one form via
  :func:`analysis._common._stats_utils.empirical_p_value` (``HZ-STAT-003``).

Units
-----
Times are in **seconds** on the ephys clock. Features are firing rates in
**Hz** (z-scored across events when ``standardize=True``, then unitless).
Position covariates handed to :func:`match_events` and distances handed to
:func:`proximity_encounters` are in **pixels** (APT pixel space; no
``pixels_per_cm`` is applied, see CLAUDE.md). ``caliper`` in
:func:`match_events` is in pooled standard deviations of the covariates.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from analysis._common._stats_utils import empirical_p_value

CLASS_LABEL = "Opponent"
ANALYSIS_TITLE = "Partner-identity controls"


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _encode_labels(labels) -> Tuple[np.ndarray, np.ndarray]:
    """``(classes, codes)``: sorted unique labels and each event's class index."""
    classes, codes = np.unique(np.asarray(labels), return_inverse=True)
    return classes, codes.astype(np.intp)


def _encode_with(classes: np.ndarray, labels) -> np.ndarray:
    """Class index of every entry of ``labels`` under an existing ``classes``."""
    labels = np.asarray(labels)
    codes = np.searchsorted(classes, labels)
    codes = np.clip(codes, 0, len(classes) - 1)
    if not np.array_equal(classes[codes], labels):
        raise ValueError("permuted labels contain a value that is not in `labels`")
    return codes.astype(np.intp)


def _sorted_spikes(spike_times_list: Sequence[np.ndarray]) -> list:
    """Float64 copies of the spike arrays, sorted (sorted input is not copied twice)."""
    out = []
    for st in spike_times_list:
        st = np.asarray(st, dtype=np.float64).ravel()
        if st.size > 1 and np.any(st[1:] < st[:-1]):
            st = np.sort(st)
        out.append(st)
    return out


def _class_counts(classes: np.ndarray, codes: np.ndarray) -> Dict:
    counts = np.bincount(codes, minlength=len(classes))
    return {c.item() if hasattr(c, "item") else c: int(n)
            for c, n in zip(classes, counts)}


# ---------------------------------------------------------------------------
# 1. Features
# ---------------------------------------------------------------------------

def standardize_features(features: np.ndarray) -> np.ndarray:
    """Z-score each (cell, bin) feature across events (axis 0), ddof=0.

    A feature with no variance across events becomes 0 (what
    ``StandardScaler`` does). Label-free, so doing it once on all events before
    cross-validation leaks nothing about the labels.
    """
    X = np.asarray(features, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    # "No variance" up to rounding: a constant column whose mean is inexact
    # would otherwise be divided by ~1e-17 and come out as O(1) noise.
    flat = sd <= 1e-12 * np.maximum(1.0, np.abs(mu))
    out = (X - mu) / np.where(flat, 1.0, sd)
    out[np.broadcast_to(flat, out.shape)] = 0.0
    return out


def _event_features_sorted(spikes_sorted: Sequence[np.ndarray],
                           event_times: np.ndarray,
                           time_window: Tuple[float, float],
                           time_bin_size: float,
                           baseline_window: Optional[Tuple[float, float]],
                           standardize: bool) -> np.ndarray:
    """:func:`event_features` on spike arrays already known to be sorted."""
    event_times = np.asarray(event_times, dtype=np.float64).ravel()
    # Same edge expression as _lda_decoding.extract_firing_rate_features, so
    # the number of bins agrees with the published features in every case.
    edges = np.arange(time_window[0], time_window[1] + time_bin_size, time_bin_size)
    n_bins = len(edges) - 1
    if n_bins < 1:
        raise ValueError("time_window is shorter than time_bin_size")
    abs_edges = event_times[:, None] + edges[None, :]          # (n_events, n_bins + 1)

    X = np.zeros((event_times.size, len(spikes_sorted), n_bins), dtype=np.float64)
    for ci, st in enumerate(spikes_sorted):
        # np.histogram's convention: every bin is [left, right) except the
        # last, which also includes its right edge.
        cum = np.empty(abs_edges.shape, dtype=np.int64)
        cum[:, :-1] = np.searchsorted(st, abs_edges[:, :-1], side="left")
        cum[:, -1] = np.searchsorted(st, abs_edges[:, -1], side="right")
        X[:, ci, :] = np.diff(cum, axis=1) / time_bin_size

    if baseline_window is not None:
        a, b = float(baseline_window[0]), float(baseline_window[1])
        if not b > a:
            raise ValueError(f"baseline_window must be (a, b) with b > a, got {baseline_window!r}")
        for ci, st in enumerate(spikes_sorted):
            n_base = (np.searchsorted(st, event_times + b, side="left")
                      - np.searchsorted(st, event_times + a, side="left"))
            X[:, ci, :] -= (n_base / (b - a))[:, None]

    return standardize_features(X) if standardize else X


def event_features(spike_times_list: Sequence[np.ndarray],
                   event_times: np.ndarray,
                   time_window: Tuple[float, float] = (-1.0, 2.0),
                   time_bin_size: float = 0.5,
                   baseline_window: Optional[Tuple[float, float]] = None,
                   standardize: bool = True) -> np.ndarray:
    """Binned firing rates around each event, ``(n_events, n_cells, n_bins)``.

    Rates are in Hz per ``time_bin_size`` bin of ``time_window`` relative to
    each event time. With ``baseline_window=None`` and ``standardize=True`` the
    slice ``[:, i, :]`` equals
    ``_lda_decoding._prepare_lda_features(spike_times_list[i], ...)``, i.e. the
    features of the published per-cell decode (same bin edges, same edge
    inclusion, same label-free z-scoring).

    Parameters
    ----------
    spike_times_list : sequence of 1-D arrays
        Spike times (s) per cell. Sorted on entry if they are not already.
    event_times : (n_events,)
        Alignment times (s, same clock).
    baseline_window : (a, b), optional
        If given (e.g. ``(-2.0, -1.0)``), subtract from every bin of an event
        that cell's mean rate in ``[t + a, t + b)`` — a per-event, per-cell
        baseline. Removes any offset that is constant over the event (slow
        drift included) before standardisation.
    standardize : bool
        Z-score each (cell, bin) feature across events
        (:func:`standardize_features`).
    """
    return _event_features_sorted(_sorted_spikes(spike_times_list), event_times,
                                  time_window, time_bin_size, baseline_window,
                                  standardize)


# ---------------------------------------------------------------------------
# 2. Folds
# ---------------------------------------------------------------------------

def time_block_folds(event_times: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Fold id per event: ``n_splits`` time-contiguous segments of near-equal size.

    Events are sorted by time and cut into ``n_splits`` consecutive segments
    whose event counts differ by at most one; fold 0 is the earliest. The ids
    are returned in the *original* event order.

    This is the only fold builder this module provides. See the module's
    "Statistical notes" for why folds are contiguous.
    """
    t = np.asarray(event_times, dtype=np.float64).ravel()
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if t.size < n_splits:
        raise ValueError(f"{t.size} events cannot fill {n_splits} folds")
    if not np.all(np.isfinite(t)):
        raise ValueError("event_times must be finite")
    order = np.argsort(t, kind="stable")
    folds = np.empty(t.size, dtype=np.intp)
    for fold_id, segment in enumerate(np.array_split(order, n_splits)):
        folds[segment] = fold_id
    return folds


# ---------------------------------------------------------------------------
# 3-5. Vectorised LDA, out-of-fold predictions, balanced accuracy
# ---------------------------------------------------------------------------

def _lda_prepare(X_train: np.ndarray, X_test: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label-free part of an LDA fit: centred train/test and the total scatter.

    Centring on the training mean is a translation, which LDA is invariant to;
    it keeps ``total - between`` well-conditioned for features with a large
    mean. Split out so a permutation loop computes it once per fold.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError("X_train and X_test must be (n, n_units, p)")
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    Xt = X_test - mu
    total = np.einsum("nup,nuq->upq", Xc, Xc)
    return Xc, Xt, total


def _lda_solve(Xc: np.ndarray, total: np.ndarray, y_train: np.ndarray,
               Xt: np.ndarray, n_classes: int, ridge: float) -> np.ndarray:
    """Label-dependent part of an LDA fit + prediction, on prepared arrays."""
    n, _, p = Xc.shape
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    present = counts > 0
    onehot = np.zeros((n, n_classes), dtype=np.float64)
    onehot[np.arange(n), y_train] = 1.0

    sums = np.einsum("nk,nup->ukp", onehot, Xc)                    # (U, K, p)
    means = sums / np.where(present, counts, 1.0)[None, :, None]
    # Pooled within-class scatter = total scatter - between-class scatter.
    within = total - np.einsum("k,ukp,ukq->upq", counts, means, means)
    cov = within / max(n - int(present.sum()), 1)
    scale = np.einsum("upp->u", cov) / p
    reg = ridge * scale
    reg = np.where(reg > 0, reg, ridge)       # all-constant features: plain ridge
    cov = cov + reg[:, None, None] * np.eye(p)

    coef = np.linalg.solve(cov, np.swapaxes(means, 1, 2))          # (U, p, K) = S^-1 mu_k
    with np.errstate(divide="ignore"):
        log_prior = np.log(counts / n)                             # -inf for an absent class
    const = -0.5 * np.einsum("ukp,upk->uk", means, coef) + log_prior
    scores = np.einsum("mup,upk->umk", Xt, coef) + const[:, None, :]
    return np.argmax(scores, axis=2)


def _lda_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                     n_classes: int, ridge: float = 1e-6) -> np.ndarray:
    """Fit one LDA per unit and predict the test set, vectorised over units.

    ``X_train`` is ``(n_train, n_units, p)``, ``X_test`` is
    ``(n_test, n_units, p)``, ``y_train`` holds class indices in
    ``[0, n_classes)`` and is shared by every unit. Returns predicted class
    indices, ``(n_units, n_test)``.

    Classical LDA: class means, pooled within-class covariance
    ``S / (n_train - n_classes_present)``, priors = training class
    frequencies; ``ridge * mean(diag) * I`` is added to the covariance before
    solving; the discriminant is
    ``delta_k(x) = x' S^-1 mu_k - 0.5 mu_k' S^-1 mu_k + log(pi_k)`` and the
    prediction its argmax. A class absent from the training set has
    ``log(pi_k) = -inf`` and is never predicted.

    Assumptions: the usual LDA ones — within each class the features are
    roughly Gaussian with a covariance shared by the classes. Violations cost
    accuracy; they do not invalidate a permutation test built on the score,
    because observed and permuted scores come from the same classifier.
    """
    Xc, Xt, total = _lda_prepare(X_train, X_test)
    y_train = np.asarray(y_train, dtype=np.intp)
    if y_train.shape != (Xc.shape[0],):
        raise ValueError("y_train must be (n_train,)")
    return _lda_solve(Xc, total, y_train, Xt, int(n_classes), float(ridge))


def _fold_plans(X: np.ndarray, folds: np.ndarray) -> list:
    """Per fold: ``(train_idx, test_idx, Xc_train, Xc_test, total_scatter)``."""
    X = np.asarray(X, dtype=np.float64)
    folds = np.asarray(folds)
    if X.ndim != 3:
        raise ValueError("X must be (n_events, n_units, p)")
    if folds.shape != (X.shape[0],):
        raise ValueError("folds must hold one id per event")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values")
    fold_ids = np.unique(folds)
    if fold_ids.size < 2:
        raise ValueError("need at least 2 folds")
    plans = []
    for fold_id in fold_ids:
        test = np.flatnonzero(folds == fold_id)
        train = np.flatnonzero(folds != fold_id)
        plans.append((train, test) + _lda_prepare(X[train], X[test]))
    return plans


def _oof_from_plans(plans: list, y: np.ndarray, n_classes: int,
                    ridge: float) -> np.ndarray:
    n_events = sum(len(plan[1]) for plan in plans)
    n_units = plans[0][2].shape[1]
    pred = np.full((n_units, n_events), -1, dtype=np.intp)
    for train, test, Xc, Xt, total in plans:
        pred[:, test] = _lda_solve(Xc, total, y[train], Xt, n_classes, ridge)
    return pred


def lda_oof_predictions(X: np.ndarray, labels: np.ndarray, folds: np.ndarray,
                        ridge: float = 1e-6) -> np.ndarray:
    """Out-of-fold predicted class index per unit, ``(n_units, n_events)``.

    ``X`` is ``(n_events, n_units, p)``; ``labels`` may be strings (encoded by
    ``np.unique`` order); ``folds`` holds one fold id per event. Every event is
    predicted exactly once, by the model trained on all other folds. Loops over
    folds only.
    """
    classes, y = _encode_labels(labels)
    return _oof_from_plans(_fold_plans(X, folds), y, len(classes), float(ridge))


def balanced_accuracy(pred: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """Pooled balanced accuracy per unit, ``(n_units,)``.

    ``pred`` is ``(n_units, n_events)`` class indices, ``y`` the true class
    index per event. The score is the mean, over the classes present in ``y``,
    of that class's recall across *all* events (out-of-fold predictions pooled,
    not averaged per fold). Chance is ``1 / n_classes_present``.
    """
    pred = np.atleast_2d(np.asarray(pred))
    y = np.asarray(y)
    recalls = [(pred[:, y == k] == k).mean(axis=1)
               for k in range(int(n_classes)) if np.any(y == k)]
    if not recalls:
        return np.full(pred.shape[0], np.nan)
    return np.mean(recalls, axis=0)


def per_cell_scores(X: np.ndarray, labels: np.ndarray, folds: np.ndarray,
                    ridge: float = 1e-6) -> np.ndarray:
    """Cross-validated pooled balanced accuracy of each cell, ``(n_cells,)``."""
    classes, y = _encode_labels(labels)
    pred = _oof_from_plans(_fold_plans(X, folds), y, len(classes), float(ridge))
    return balanced_accuracy(pred, y, len(classes))


# ---------------------------------------------------------------------------
# 6. Label permutations
# ---------------------------------------------------------------------------

def _permute_within_blocks(labels: np.ndarray, block: np.ndarray, n_perm: int,
                           seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    n = labels.size
    rng = np.random.default_rng(seed)
    base = np.argsort(block, kind="stable")                 # slots, grouped by block
    # Sorting block + U(0,1) orders events by block, randomly within a block.
    keys = block[None, :].astype(np.float64) + rng.random((int(n_perm), n))
    order = np.argsort(keys, axis=1)
    out = np.empty((int(n_perm), n), dtype=labels.dtype)
    out[:, base] = labels[order]
    return out


def free_label_permutations(labels: np.ndarray, n_perm: int, seed: int = 0) -> np.ndarray:
    """``(n_perm, n_events)`` label vectors, each a free permutation of ``labels``.

    Assumptions: using these as a null assumes the events are exchangeable
    across the whole session — nothing but the tested effect ties a label to
    when its event happened. False when the classes are met at different times
    and anything else changes with time.
    """
    labels = np.asarray(labels)
    return _permute_within_blocks(labels, np.zeros(labels.size, dtype=np.int64),
                                  n_perm, seed)


def _block_index(event_times: np.ndarray, block_s: float) -> np.ndarray:
    t = np.asarray(event_times, dtype=np.float64).ravel()
    if not block_s > 0:
        raise ValueError(f"block_s must be positive, got {block_s!r}")
    if not np.all(np.isfinite(t)):
        raise ValueError("event_times must be finite")
    return np.floor((t - t.min()) / float(block_s)).astype(np.int64)


def block_label_permutations(labels: np.ndarray, event_times: np.ndarray,
                             block_s: float = 900.0, n_perm: int = 1000,
                             seed: int = 0) -> np.ndarray:
    """``(n_perm, n_events)`` label vectors permuted only within time blocks.

    Block index is ``floor((t - t.min()) / block_s)``; labels move only between
    events of the same block, so every block keeps its own class counts. With
    one block (``block_s`` larger than the session) this is exactly
    :func:`free_label_permutations` with the same seed.

    Assumptions: using these as a null assumes events are exchangeable *within
    a block* only. Everything slower than a block is preserved in the null and
    so cannot produce a rejection: rate drift, the changing partner mix, slow
    behavioural state. A confound that varies *within* a block is not
    controlled. A block with a single class cannot be permuted; see
    :func:`block_permutation_capacity`.
    """
    labels = np.asarray(labels)
    block = _block_index(event_times, block_s)
    if block.size != labels.size:
        raise ValueError("labels and event_times must have the same length")
    return _permute_within_blocks(labels, block, n_perm, seed)


def block_permutation_capacity(labels: np.ndarray, event_times: np.ndarray,
                               block_s: float = 900.0) -> Dict:
    """How much freedom a block-restricted label shuffle has on these events.

    The block-shuffle analogue of ``fdr_resolution``: check it before reading a
    non-rejection. Returns ``n_blocks``, ``n_mixed_blocks`` (blocks holding
    more than one class — the only ones a permutation can change),
    ``n_events_in_mixed_blocks``, ``frac_events_in_mixed_blocks`` and
    ``log10_n_distinct`` (log10 of the number of distinct relabellings, the
    product over blocks of the multinomial coefficient of its class counts).
    ``log10_n_distinct == 0`` means the only reachable labelling is the
    observed one, and the test returns p = 1 whatever the data.
    """
    classes, y = _encode_labels(labels)
    block = _block_index(event_times, block_s)
    if block.size != y.size:
        raise ValueError("labels and event_times must have the same length")
    n_mixed = 0
    n_events_mixed = 0
    log_distinct = 0.0
    block_ids = np.unique(block)
    for b in block_ids:
        counts = np.bincount(y[block == b], minlength=len(classes))
        if np.count_nonzero(counts) > 1:
            n_mixed += 1
            n_events_mixed += int(counts.sum())
        log_distinct += (math.lgamma(counts.sum() + 1)
                         - sum(math.lgamma(c + 1) for c in counts))
    return {
        "block_s": float(block_s),
        "n_blocks": int(block_ids.size),
        "n_mixed_blocks": int(n_mixed),
        "n_events": int(y.size),
        "n_events_in_mixed_blocks": int(n_events_mixed),
        "frac_events_in_mixed_blocks": float(n_events_mixed / y.size) if y.size else float("nan"),
        "log10_n_distinct": float(log_distinct / math.log(10.0)),
    }


# ---------------------------------------------------------------------------
# 6b. Two-visit designs (meet-and-greet): visit folds and a block-pairing null
# ---------------------------------------------------------------------------

def _two_visits(labels: np.ndarray, visit: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(classes, codes, visit_ids, in_second)`` after checking the design.

    Every class must occur in both visits, and there must be exactly two.
    """
    classes, y = _encode_labels(labels)
    visit = np.asarray(visit).ravel()
    if visit.shape != y.shape:
        raise ValueError("labels and visit must have the same length")
    visit_ids = np.unique(visit)
    if visit_ids.size != 2:
        raise ValueError(f"need exactly 2 visits, got {visit_ids.tolist()}")
    in_second = visit == visit_ids[1]
    missing = [str(c) for k, c in enumerate(classes)
               if not (np.any((y == k) & ~in_second) and np.any((y == k) & in_second))]
    if missing:
        raise ValueError(f"classes missing from one visit: {missing}")
    return classes, y, visit_ids, in_second


def visit_folds(visit: np.ndarray) -> np.ndarray:
    """Fold id per event = its visit (0 = first, 1 = second).

    For designs in which every partner is met in two separate visits (blocks)
    that are far apart in time: training on one visit and testing on the other
    asks whether a partner's signature *recurs*, and the classifier cannot
    learn what a stretch of time looks like and be tested on the same stretch.
    Pair it with :func:`block_pairing_permutations`, not with a within-block
    shuffle (when each block holds one partner that shuffle has no freedom).
    """
    visit = np.asarray(visit).ravel()
    ids = np.unique(visit)
    if ids.size != 2:
        raise ValueError(f"need exactly 2 visits, got {ids.tolist()}")
    return (visit == ids[1]).astype(np.intp)


def block_pairing_permutations(labels: np.ndarray, visit: np.ndarray,
                               n_perm: int = 1000, seed: int = 0) -> np.ndarray:
    """``(n_perm, n_events)`` label vectors that re-pair second-visit blocks.

    The design this is for: each class (partner) is met in exactly one block
    per visit, so a block is a ``(class, visit)`` pair. First-visit events
    keep their labels; in each relabelling the second-visit block of class
    ``k`` takes the label ``pi(k)`` of a random permutation ``pi`` of the
    classes. Every block stays whole and keeps its time, so drift, block-level
    state and the order of the blocks are all preserved in the null. Only the
    link "these two blocks are the same partner" is broken.

    Class counts are *not* preserved, because second-visit blocks differ in
    size. Pass ``require_rearrangement=False`` to :func:`label_permutation_test`.
    :func:`time_resolved_population_test` needs no flag.

    Assumptions: as a null this assumes that, without identity coding, the
    true pairing of first- and second-visit blocks is exchangeable with any
    other pairing. A confound that makes the two blocks of the same partner
    alike for another reason would violate it, for example the two visits of a
    partner sitting at similar points of a non-monotonic state or drift
    trajectory. Check the pairing's time structure (e.g. the rank correlation
    of the two visit orders) and decode time alone under the same null.
    There are ``n_classes!`` pairings. With 2 classes there are 2, the identity
    is one of them, and the test cannot reach p < 0.5 (see
    :func:`pairing_capacity`).
    """
    labels = np.asarray(labels)
    classes, y, _, in_second = _two_visits(labels, visit)
    rng = np.random.default_rng(seed)
    n_perm = int(n_perm)
    out = np.empty((n_perm, labels.size), dtype=classes.dtype)
    out[:] = classes[y][None, :]
    second = np.flatnonzero(in_second)
    for i in range(n_perm):
        pi = rng.permutation(len(classes))
        out[i, second] = classes[pi[y[second]]]
    return out


def pairing_capacity(labels: np.ndarray, visit: np.ndarray, n_perm: int = 1000,
                     alpha: float = 0.05) -> Dict:
    """How much freedom :func:`block_pairing_permutations` has.

    The analogue of :func:`block_permutation_capacity`. ``n_pairings`` is
    ``n_classes!``. The expected number of relabellings identical to the
    observed one is ``n_perm / n_pairings``, so ``p_floor_expected`` is about
    ``max(1 / n_pairings, 1 / (n_perm + 1))``. ``resolvable`` is
    ``p_floor_expected < alpha``.
    """
    classes, y, _, in_second = _two_visits(labels, visit)
    n_classes = len(classes)
    n_pairings = math.factorial(n_classes)
    floor = max(1.0 / n_pairings, 1.0 / (int(n_perm) + 1))
    return {
        "n_classes": int(n_classes),
        "n_pairings": int(n_pairings),
        "n_events_first_visit": int(np.sum(~in_second)),
        "n_events_second_visit": int(np.sum(in_second)),
        "p_floor_expected": float(floor),
        "resolvable": bool(floor < alpha),
    }


# ---------------------------------------------------------------------------
# 7. Label-permutation test
# ---------------------------------------------------------------------------

def _null_summary(observed_per_cell: np.ndarray, null_per_cell: np.ndarray) -> Dict:
    """Everything derived from an observed per-cell vector and its null matrix."""
    observed_score = float(np.mean(observed_per_cell))
    null_scores = null_per_cell.mean(axis=1)
    null_mean = float(np.mean(null_scores))
    null_sd = float(np.std(null_scores))
    effect = observed_score - null_mean
    thresholds = np.percentile(null_per_cell, 95.0, axis=0)
    n_above = int(np.sum(observed_per_cell > thresholds))
    null_n_above = np.sum(null_per_cell > thresholds[None, :], axis=1).astype(np.int64)
    return {
        "observed_per_cell": observed_per_cell,
        "observed_score": observed_score,
        "null_scores": null_scores,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "null_ci": np.percentile(null_scores, [2.5, 97.5]),
        "effect": float(effect),
        "z": float(effect / null_sd) if null_sd > 0 else float("nan"),
        "p_population": empirical_p_value(observed_score, null_scores),
        "p_per_cell": np.array([empirical_p_value(observed_per_cell[c], null_per_cell[:, c])
                                for c in range(observed_per_cell.size)]),
        "n_cells_above_null95": n_above,
        "null_n_cells_above_null95": null_n_above,
        "p_n_cells_above": empirical_p_value(float(n_above), null_n_above),
    }


def label_permutation_test(X: np.ndarray, labels: np.ndarray, folds: np.ndarray,
                           perms: np.ndarray, alpha: float = 0.05,
                           keep_null_per_cell: bool = True,
                           require_rearrangement: bool = True) -> Dict:
    """Population identity score against a label-permutation null.

    ``X`` is ``(n_events, n_cells, p)`` (:func:`event_features`), ``folds`` one
    fold id per event, and ``perms`` an ``(n_perm, n_events)`` array of
    relabelled label vectors from :func:`free_label_permutations` or
    :func:`block_label_permutations`. Each row is one relabelling applied to
    *every* cell; features and folds are untouched, so the null re-runs the
    identical cross-validated decode under each relabelling.

    Returns a dict with

    - ``observed_per_cell`` (n_cells,), ``observed_score`` (their mean — the
      population identity score);
    - ``null_scores`` (n_perm,), ``null_mean``, ``null_sd``, ``null_ci``
      (2.5 / 97.5 percentiles), ``effect`` (= observed_score - null_mean),
      ``z``;
    - ``p_population`` — add-one p of ``observed_score`` against
      ``null_scores``. One test, so no correction across cells;
    - ``p_per_cell`` (n_cells,) — each cell against its own null, add-one,
      **uncorrected and under-resolved for FDR** (module "Statistical notes");
    - ``null_per_cell`` (n_perm, n_cells) when ``keep_null_per_cell``;
    - ``n_cells_above_null95`` (cells whose observed score exceeds their own
      null 95th percentile), ``null_n_cells_above_null95`` (n_perm,) (the same
      count for each relabelling) and ``p_n_cells_above`` (add-one);
    - ``n_perm_identical_to_observed``, ``p_floor``, ``resolvable`` — a
      relabelling equal to the observed labelling reproduces the observed score
      exactly, so ``p_population`` cannot fall below
      ``(1 + n_identical) / (n_perm + 1)``. ``resolvable`` is
      ``p_floor < alpha``; when it is False a ``RuntimeWarning`` is raised and
      a non-rejection says nothing about the data;
    - ``n_perm``, ``n_events``, ``n_cells``, ``class_counts``, ``alpha``.

    Assumptions: the p-values are valid if, under the null hypothesis of no
    identity information, the observed labelling is exchangeable with the
    relabellings in ``perms``. What that means depends on the scheme passed in:

    - *free* permutations assume events are exchangeable across the whole
      session, i.e. label is independent of event time and of anything that
      varies with it. With partners confounded with time this is false and the
      test rejects for drift alone.
    - *block* permutations assume exchangeability only within a block, so
      anything slower than a block — drift, the changing partner mix — is
      preserved in the null and cannot cause a rejection. Structure faster
      than a block (bouts of one partner within a block, with rates that differ
      between bouts for other reasons) is still attributed to identity.

    ``require_rearrangement=False`` admits relabellings that change the
    class counts, i.e. :func:`block_pairing_permutations`, whose units are
    whole blocks rather than events. Its assumptions are in that function.

    In both cases events are treated as the exchangeable units; a relabelling
    is shared across cells, so the null of the cell-mean keeps the cells'
    noise correlations. The 95th-percentile threshold behind
    ``n_cells_above_null95`` is estimated from the same permutations it is then
    applied to, which makes a null draw marginally less likely to exceed it
    than a fresh one (of order ``1 / n_perm``); negligible at 1000
    permutations, not at 20.
    """
    classes, y = _encode_labels(labels)
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("need at least 2 classes")
    perms = np.asarray(perms)
    if perms.ndim != 2 or perms.shape[1] != y.size:
        raise ValueError("perms must be (n_perm, n_events)")
    if perms.shape[0] < 1:
        raise ValueError("perms is empty")
    perm_codes = _encode_with(classes, perms)
    if require_rearrangement and not np.array_equal(
            np.sort(perm_codes, axis=1), np.broadcast_to(np.sort(y), perm_codes.shape)):
        raise ValueError("every row of perms must be a rearrangement of labels")

    plans = _fold_plans(X, folds)
    n_perm = perm_codes.shape[0]
    n_cells = plans[0][2].shape[1]
    ridge = 1e-6

    observed = balanced_accuracy(_oof_from_plans(plans, y, n_classes, ridge), y, n_classes)
    null_per_cell = np.empty((n_perm, n_cells), dtype=np.float64)
    for i in range(n_perm):
        y_perm = perm_codes[i]
        null_per_cell[i] = balanced_accuracy(
            _oof_from_plans(plans, y_perm, n_classes, ridge), y_perm, n_classes)

    out = _null_summary(observed, null_per_cell)
    if keep_null_per_cell:
        out["null_per_cell"] = null_per_cell

    n_identical = int(np.sum(np.all(perm_codes == y[None, :], axis=1)))
    p_floor = (1 + n_identical) / (n_perm + 1)
    resolvable = bool(p_floor < alpha)
    if not resolvable:
        warnings.warn(
            f"Unresolvable permutation test: {n_identical}/{n_perm} relabellings equal the "
            f"observed labelling, so p cannot fall below {p_floor:.3g} (alpha={alpha}). "
            f"The permutation scheme has too little freedom on these events (blocks holding "
            f"one class?) or n_perm is too small; a non-rejection here is uninformative.",
            RuntimeWarning, stacklevel=2)
    out.update({
        "n_perm_identical_to_observed": n_identical,
        "p_floor": float(p_floor),
        "resolvable": resolvable,
        "alpha": float(alpha),
        "n_perm": int(n_perm),
        "n_events": int(y.size),
        "n_cells": int(n_cells),
        "class_counts": _class_counts(classes, y),
    })
    return out


# ---------------------------------------------------------------------------
# 8. Circular-shift test
# ---------------------------------------------------------------------------

def circular_shift_test(spike_times_list: Sequence[np.ndarray],
                        event_times: np.ndarray, labels: np.ndarray,
                        folds: np.ndarray, t_range: Tuple[float, float],
                        n_perm: int = 1000, min_shift_s: float = 60.0,
                        seed: int = 0, **feature_kwargs) -> Dict:
    """Population identity score against a circular shift of the event times.

    Null: every event time is moved by the same random offset, drawn uniformly
    from ``[min_shift_s, T - min_shift_s]``, and wrapped inside the usable
    range; features are recomputed at the shifted times (``feature_kwargs`` go
    to :func:`event_features`); labels and fold ids stay attached to their
    events. The usable range is ``t_range`` shrunk by the feature window (and
    the baseline window, if any) so that every shifted window lies inside
    ``t_range``; ``T`` is its length.

    ``t_range`` should be the span over which these events *could* have
    occurred (e.g. the scored or tracked period), not automatically the whole
    recording: shifting events into a period where the animal was in a
    different state compares against a different firing regime.

    Returns the keys of :func:`label_permutation_test` that apply
    (``observed_per_cell``, ``observed_score``, ``null_scores``, ``null_mean``,
    ``null_sd``, ``null_ci``, ``effect``, ``z``, ``p_population``,
    ``p_per_cell``, ``null_per_cell``, ``n_cells_above_null95``,
    ``null_n_cells_above_null95``, ``p_n_cells_above``, ``n_perm``,
    ``n_events``, ``n_cells``, ``class_counts``) plus ``offsets`` (n_perm,) and
    ``t_range_usable``.

    Assumptions: the null preserves the label sequence, the spacing between
    events (hence bout structure and the partner/time relation, up to the
    wrap) and each spike train's autocorrelation and cross-correlations; it
    breaks only the alignment between events and spikes. It is valid if the
    spike trains are stationary over the usable range, so that the shifted
    events sample the same firing statistics. A monotonic drift is only partly
    reproduced: after a shift of ``d`` the events before the wrap point still
    see a monotonic trend and those after it see it displaced, so a
    drift-driven score is lower in the null than in the data. This null is
    therefore **weaker against drift** than contiguous folds + a block label
    shuffle, and a rejection here does not rule drift out. Offsets below
    ``min_shift_s`` are excluded because they leave events inside the same
    response; all offsets are assumed equally likely a priori.
    """
    spikes = _sorted_spikes(spike_times_list)
    t = np.asarray(event_times, dtype=np.float64).ravel()
    classes, y = _encode_labels(labels)
    time_window = feature_kwargs.get("time_window", (-1.0, 2.0))
    baseline_window = feature_kwargs.get("baseline_window", None)
    kw = {
        "time_window": time_window,
        "time_bin_size": feature_kwargs.get("time_bin_size", 0.5),
        "baseline_window": baseline_window,
        "standardize": feature_kwargs.get("standardize", True),
    }
    unknown = set(feature_kwargs) - set(kw)
    if unknown:
        raise TypeError(f"unexpected feature keyword(s): {sorted(unknown)}")

    pads = [time_window[0], time_window[1], 0.0]
    if baseline_window is not None:
        pads += [baseline_window[0], baseline_window[1]]
    lo = float(t_range[0]) - min(pads)
    hi = float(t_range[1]) - max(pads)
    T = hi - lo
    if not T > 2.0 * min_shift_s:
        raise ValueError(
            f"usable range [{lo:.1f}, {hi:.1f}] s is too short for min_shift_s={min_shift_s}")
    if np.any(t < lo) or np.any(t > hi):
        raise ValueError(
            f"{int(np.sum((t < lo) | (t > hi)))} event(s) have a feature window outside "
            f"t_range={tuple(t_range)}; drop them first")

    rng = np.random.default_rng(seed)
    offsets = rng.uniform(min_shift_s, T - min_shift_s, size=int(n_perm))

    def _scores(times):
        X = _event_features_sorted(spikes, times, **kw)
        return balanced_accuracy(
            _oof_from_plans(_fold_plans(X, folds), y, len(classes), 1e-6), y, len(classes))

    observed = _scores(t)
    null_per_cell = np.empty((int(n_perm), len(spikes)), dtype=np.float64)
    for i, offset in enumerate(offsets):
        null_per_cell[i] = _scores(lo + np.mod(t - lo + offset, T))

    out = _null_summary(observed, null_per_cell)
    out.update({
        "null_per_cell": null_per_cell,
        "offsets": offsets,
        "t_range_usable": (lo, hi),
        "n_perm": int(n_perm),
        "n_events": int(t.size),
        "n_cells": int(len(spikes)),
        "class_counts": _class_counts(classes, y),
    })
    return out


# ---------------------------------------------------------------------------
# 9. Covariate matching
# ---------------------------------------------------------------------------

def _smd(covariates: np.ndarray, in_a: np.ndarray, in_b: np.ndarray) -> np.ndarray:
    """Standardised mean difference per covariate (pooled sd, ddof=1)."""
    a, b = covariates[in_a], covariates[in_b]
    if len(a) < 2 or len(b) < 2:
        return np.full(covariates.shape[1], np.nan)
    pooled = np.sqrt(0.5 * (a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)))
    diff = a.mean(axis=0) - b.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pooled > 0, diff / pooled, np.where(diff == 0, 0.0, np.nan))


def match_events(covariates: np.ndarray, labels: np.ndarray,
                 caliper: float = 1.0) -> Dict:
    """Optimal 1:1 matching of the two classes' events on covariates.

    ``covariates`` is ``(n_events, n_cov)`` (e.g. focal x, y, speed before the
    event, in pixels and pixels/s). Events with any non-finite covariate are
    excluded. The rest are z-scored per covariate (pooled over both classes),
    matched one-to-one between the classes by
    ``scipy.optimize.linear_sum_assignment`` on Euclidean distance (minimum
    total distance; every event of the smaller class gets a partner), and
    pairs further apart than ``caliper`` (in those z units) are dropped.
    Deterministic.

    Returns ``index`` (sorted indices of the kept events), ``n_pairs``,
    ``pairs`` (n_pairs, 2) (class-0 event, class-1 event), ``pair_distance``,
    ``smd_before`` / ``smd_after`` (standardised mean difference per covariate,
    class 0 minus class 1, over the finite-covariate events before matching and
    the kept events after), ``n_excluded_nan`` and ``classes``.

    Assumptions: matching balances only the covariates given. Decoding on the
    matched subset controls for identity being readable from *those* variables
    (where the focal animal was, how fast it moved) and nothing else; time in
    session is controlled only if it is passed as a covariate. The assignment
    is optimal before the caliper is applied, not after, so a pair dropped by
    the caliper is not re-matched.
    """
    from scipy.optimize import linear_sum_assignment

    C = np.asarray(covariates, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    classes, y = _encode_labels(labels)
    if len(classes) != 2:
        raise ValueError(f"match_events needs exactly two classes, got {len(classes)}")
    if C.shape[0] != y.size:
        raise ValueError("covariates and labels must have the same length")

    valid = np.all(np.isfinite(C), axis=1)
    idx_a = np.flatnonzero(valid & (y == 0))
    idx_b = np.flatnonzero(valid & (y == 1))
    empty = {
        "index": np.empty(0, dtype=np.intp), "n_pairs": 0,
        "pairs": np.empty((0, 2), dtype=np.intp), "pair_distance": np.empty(0),
        "smd_before": _smd(C, idx_a, idx_b),
        "smd_after": np.full(C.shape[1], np.nan),
        "n_excluded_nan": int(np.sum(~valid)), "classes": classes,
    }
    if idx_a.size == 0 or idx_b.size == 0:
        return empty

    Z = standardize_features(C[valid])
    z_full = np.full(C.shape, np.nan)
    z_full[valid] = Z
    diff = z_full[idx_a][:, None, :] - z_full[idx_b][None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    rows, cols = linear_sum_assignment(dist)
    keep = dist[rows, cols] <= caliper
    pairs = np.column_stack([idx_a[rows[keep]], idx_b[cols[keep]]]).astype(np.intp)
    if pairs.shape[0] == 0:
        return empty

    return {
        "index": np.sort(pairs.ravel()),
        "n_pairs": int(pairs.shape[0]),
        "pairs": pairs,
        "pair_distance": dist[rows[keep], cols[keep]],
        "smd_before": _smd(C, idx_a, idx_b),
        "smd_after": _smd(C, pairs[:, 0], pairs[:, 1]),
        "n_excluded_nan": int(np.sum(~valid)),
        "classes": classes,
    }


# ---------------------------------------------------------------------------
# 10. Time-resolved population test
# ---------------------------------------------------------------------------

def _window_rates(spikes_sorted: Sequence[np.ndarray], event_times: np.ndarray,
                  t_centers: np.ndarray, win_s: float) -> np.ndarray:
    """``(n_events, n_cells, n_t)`` rate (Hz) in ``[t + c - win/2, t + c + win/2)``."""
    starts = event_times[:, None] + (t_centers - 0.5 * win_s)[None, :]
    ends = starts + win_s
    R = np.empty((event_times.size, len(spikes_sorted), t_centers.size), dtype=np.float64)
    for ci, st in enumerate(spikes_sorted):
        R[:, ci, :] = (np.searchsorted(st, ends, side="left")
                       - np.searchsorted(st, starts, side="left")) / win_s
    return R


def _pca_project(train: np.ndarray, test: np.ndarray, n_components: int
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Z-score with training statistics, PCA fit on training only; zero-padded.

    Returns ``(train_scores, test_scores)``, each ``(n, n_components)``; when
    the training rank is below ``n_components`` the missing columns are 0.
    """
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    flat = sd <= 1e-12 * np.maximum(1.0, np.abs(mu))
    sd = np.where(flat, 1.0, sd)
    Ztr = (train - mu) / sd
    Zte = (test - mu) / sd
    Ztr[:, flat] = 0.0
    Zte[:, flat] = 0.0
    try:
        _, s, vt = np.linalg.svd(Ztr - Ztr.mean(axis=0), full_matrices=False)
    except np.linalg.LinAlgError:
        # numpy 1.26's bundled LAPACK can fail to converge on a finite, well-conditioned
        # matrix (first seen 2026-12-09: rat4679 20260929, group time course, 1 s windows,
        # 192 x 576); scipy's gesvd does not. Only reached where numpy raises, so no result
        # that numpy computed changes.
        import scipy.linalg
        _, s, vt = scipy.linalg.svd(Ztr - Ztr.mean(axis=0), full_matrices=False,
                                    lapack_driver="gesvd")
    tol = s[0] * max(Ztr.shape) * np.finfo(np.float64).eps if s.size else 0.0
    k = int(min(n_components, np.sum(s > tol)))
    out_tr = np.zeros((train.shape[0], n_components))
    out_te = np.zeros((test.shape[0], n_components))
    if k > 0:
        out_tr[:, :k] = Ztr @ vt[:k].T
        out_te[:, :k] = Zte @ vt[:k].T
    return out_tr, out_te


def time_resolved_population_test(spike_times_list: Sequence[np.ndarray],
                                  event_times: np.ndarray, labels: np.ndarray,
                                  folds: np.ndarray, perms: np.ndarray,
                                  t_centers: np.ndarray, win_s: float = 0.5,
                                  n_components: int = 10,
                                  ridge: float = 1e-6) -> Dict:
    """Population decoding of identity per time window, with a max-statistic null.

    For each window centre ``c`` the features are every cell's rate (Hz) in
    ``[t + c - win_s/2, t + c + win_s/2)``. Within each training fold the rates
    are z-scored per cell with training statistics and reduced by a PCA (SVD)
    fitted on the training fold only, to ``min(n_components, rank)``
    components; both steps are label-free, so they are computed once per fold
    and reused by every permutation. One LDA per window is then fitted on the
    training fold and the score is the pooled out-of-fold balanced accuracy.

    ``perms`` is an ``(n_perm, n_events)`` array of relabelled label vectors
    (:func:`free_label_permutations` / :func:`block_label_permutations`); the
    same relabelling is applied to every window.

    Returns ``t_centers``, ``observed`` (n_t,), ``null`` (n_perm, n_t),
    ``null_mean`` (n_t,), ``null_ci`` (2, n_t) (2.5 / 97.5 percentiles),
    ``p_pointwise`` (n_t,) (each window against its own null, add-one,
    uncorrected), ``p_max`` (n_t,) (each window against the null distribution
    of the per-permutation maximum over windows, add-one) and ``n_perm``.

    Assumptions: ``p_max`` controls the family-wise error rate across windows
    in the strong sense, *given* that the permutation scheme's exchangeability
    holds (see :func:`label_permutation_test` for what free and block
    permutations each assume) — the maximum over windows is computed from the
    same relabelling for every window, so the dependence between overlapping
    windows is carried into the null. It is conservative for windows whose own
    null is narrower than the widest one. ``p_pointwise`` controls nothing
    across windows and must not be used to pick "the significant window".
    Choosing ``win_s``, ``n_components`` or the range of ``t_centers`` after
    seeing the curve is a forking path the max-statistic does not cover.
    """
    spikes = _sorted_spikes(spike_times_list)
    t = np.asarray(event_times, dtype=np.float64).ravel()
    t_centers = np.atleast_1d(np.asarray(t_centers, dtype=np.float64))
    folds = np.asarray(folds)
    classes, y = _encode_labels(labels)
    n_classes = len(classes)
    perm_codes = _encode_with(classes, np.asarray(perms))
    if perm_codes.ndim != 2 or perm_codes.shape[1] != y.size:
        raise ValueError("perms must be (n_perm, n_events)")
    n_components = int(n_components)
    n_t = t_centers.size

    R = _window_rates(spikes, t, t_centers, float(win_s))
    fold_ids = np.unique(folds)
    if fold_ids.size < 2:
        raise ValueError("need at least 2 folds")
    plans = []
    for fold_id in fold_ids:
        test = np.flatnonzero(folds == fold_id)
        train = np.flatnonzero(folds != fold_id)
        Ztr = np.empty((train.size, n_t, n_components))
        Zte = np.empty((test.size, n_t, n_components))
        for w in range(n_t):
            Ztr[:, w, :], Zte[:, w, :] = _pca_project(R[train, :, w], R[test, :, w],
                                                      n_components)
        plans.append((train, test) + _lda_prepare(Ztr, Zte))

    def _score(codes):
        return balanced_accuracy(_oof_from_plans(plans, codes, n_classes, float(ridge)),
                                 codes, n_classes)

    observed = _score(y)
    n_perm = perm_codes.shape[0]
    null = np.empty((n_perm, n_t), dtype=np.float64)
    for i in range(n_perm):
        null[i] = _score(perm_codes[i])
    null_max = null.max(axis=1)

    return {
        "t_centers": t_centers,
        "observed": observed,
        "null": null,
        "null_mean": null.mean(axis=0),
        "null_ci": np.percentile(null, [2.5, 97.5], axis=0),
        "p_pointwise": np.array([empirical_p_value(observed[w], null[:, w])
                                 for w in range(n_t)]),
        "p_max": np.array([empirical_p_value(observed[w], null_max) for w in range(n_t)]),
        "n_perm": int(n_perm),
        "win_s": float(win_s),
        "n_components": n_components,
        "n_events": int(y.size),
        "n_cells": int(len(spikes)),
        "class_counts": _class_counts(classes, y),
    }


# ---------------------------------------------------------------------------
# 11. Power by subsampling
# ---------------------------------------------------------------------------

def subsample_power(X: np.ndarray, labels: np.ndarray, event_times: np.ndarray,
                    n_per_class_grid: Sequence[int], n_repeats: int = 100,
                    n_perm: int = 200, block_s: float = 900.0, n_splits: int = 5,
                    alpha: float = 0.05, seed: int = 0) -> Dict:
    """Rejection rate of the frozen test as a function of events per class.

    For each ``n`` in ``n_per_class_grid`` and each of ``n_repeats`` repeats:
    draw ``n`` events per class without replacement, build
    :func:`time_block_folds` on the subset, and run
    :func:`block_label_permutations` + :func:`label_permutation_test` on it.
    Grid values larger than the smallest class are skipped (listed in
    ``skipped``).

    Returns ``n_per_class_grid`` (the values actually run), and, indexed
    ``[i_grid, i_repeat]``, ``scores`` (population identity score),
    ``effects`` (score minus null mean) and ``p_values``; ``power``
    (n_grid,) is the fraction of repeats with ``p < alpha``; ``resolvable``
    (n_grid, n_repeats) flags repeats whose block shuffle could have rejected
    at all.

    Assumptions: this estimates the power of *this dataset's* effect at smaller
    n, by resampling the events that exist. It is not a power analysis for a
    new session: repeats share events (heavily, near the full n), so the
    spread across repeats understates sampling variability and ``power`` near
    the full n is close to an indicator of the full-data result. Features are
    not re-standardised per subsample (label-free, so no leak). An unresolvable
    repeat (``resolvable`` False — the subset left no block with both classes)
    counts as a non-rejection, which is how the frozen test would behave.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    t = np.asarray(event_times, dtype=np.float64).ravel()
    classes, y = _encode_labels(labels)
    members = [np.flatnonzero(y == k) for k in range(len(classes))]
    n_min = min(len(m) for m in members)
    grid = [int(n) for n in n_per_class_grid]
    used = [n for n in grid if n <= n_min and n >= 1]
    skipped = [n for n in grid if n not in used]

    rng = np.random.default_rng(seed)
    shape = (len(used), int(n_repeats))
    scores = np.full(shape, np.nan)
    effects = np.full(shape, np.nan)
    p_values = np.full(shape, np.nan)
    resolvable = np.zeros(shape, dtype=bool)
    for gi, n in enumerate(used):
        for ri in range(int(n_repeats)):
            sub = np.sort(np.concatenate([rng.choice(m, size=n, replace=False)
                                          for m in members]))
            perm_seed = int(rng.integers(0, 2 ** 31 - 1))
            folds = time_block_folds(t[sub], n_splits)
            perms = block_label_permutations(labels[sub], t[sub], block_s, n_perm,
                                             seed=perm_seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # reported via `resolvable`
                res = label_permutation_test(X[sub], labels[sub], folds, perms,
                                             alpha=alpha, keep_null_per_cell=False)
            scores[gi, ri] = res["observed_score"]
            effects[gi, ri] = res["effect"]
            p_values[gi, ri] = res["p_population"]
            resolvable[gi, ri] = res["resolvable"]

    return {
        "n_per_class_grid": np.asarray(used, dtype=np.int64),
        "skipped": skipped,
        "scores": scores,
        "effects": effects,
        "p_values": p_values,
        "power": (np.mean(p_values < alpha, axis=1) if len(used)
                  else np.empty(0, dtype=np.float64)),
        "resolvable": resolvable,
        "n_repeats": int(n_repeats),
        "n_perm": int(n_perm),
        "block_s": float(block_s),
        "n_splits": int(n_splits),
        "alpha": float(alpha),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 12. Proximity-defined encounters
# ---------------------------------------------------------------------------

def proximity_encounters(t: np.ndarray, dist: np.ndarray, enter: float, exit: float,
                         min_apart_s: float = 5.0) -> Dict:
    """Encounter onsets/offsets from a distance trace, with hysteresis.

    ``t`` are sorted sample times (s) and ``dist`` the distance between two
    animals at those samples (pixels; NaN = unknown). An encounter **starts**
    at the first sample with ``dist < enter`` after the pair has been
    continuously known-and-apart (``dist > exit``) for at least
    ``min_apart_s``, and **ends** at the next sample with ``dist > exit`` (or
    at the last sample). Requires ``exit >= enter``.

    Details that the one-line rule leaves open:

    - Once the pair has been apart for ``min_apart_s`` the detector is *armed*
      and stays armed while the distance passes through the band
      ``enter <= dist <= exit`` on the way in.
    - A NaN sample resets the apart timer **and** disarms: what happened during
      a tracking gap is unknown, so an approach interrupted by a gap does not
      start an encounter. NaN samples never start or end one (an encounter in
      progress continues across a gap).
    - A close approach while not armed (pair already together at the start, or
      re-approaching after a separation shorter than ``min_apart_s``) is not an
      encounter; the pair must separate for ``min_apart_s`` again first.

    Returns ``{'onset': array, 'offset': array}`` (seconds, same length).
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if t.shape != dist.shape:
        raise ValueError("t and dist must have the same length")
    if not exit >= enter:
        raise ValueError(f"exit ({exit}) must be >= enter ({enter})")
    if t.size > 1 and np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted")

    onsets, offsets = [], []
    in_encounter = False
    armed = False
    apart_since = None
    for ti, d in zip(t.tolist(), dist.tolist()):
        if d != d:                                   # NaN
            if not in_encounter:
                apart_since = None
                armed = False
            continue
        if in_encounter:
            if d <= exit:
                continue
            offsets.append(ti)
            in_encounter = False              # this sample also starts the apart run
        if d > exit:
            if apart_since is None:
                apart_since = ti
            if ti - apart_since >= min_apart_s:
                armed = True
        else:
            apart_since = None
            if d < enter and armed:
                onsets.append(ti)
                in_encounter = True
                armed = False
    if in_encounter:
        offsets.append(float(t[-1]))
    return {"onset": np.asarray(onsets, dtype=np.float64),
            "offset": np.asarray(offsets, dtype=np.float64)}
