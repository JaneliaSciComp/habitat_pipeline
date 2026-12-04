"""
IMU-only movement baseline for the event decoders.

Spikes in a freely moving rat track its movement, and movement can differ
between event classes: a fight with one opponent may involve more head
turning than a fight with another. A neural decoder can then "decode the
opponent" through motor signals alone. This module answers the matching
control question: **how well does headstage movement alone decode the same
labels, on the same events, with the same folds?**

:func:`imu_baseline_decode` builds event-aligned IMU features with
:func:`ingestion.imu_import.imu_event_features`. It uses the same window and
bin grid as the firing-rate features, flattens and standardises them, and
scores LDA through ``_lda_decoding._cv_lda_accuracy``. That is the same
seeded, shuffled stratified split the neural decoders use (this module builds
no splitter of its own), so when no event is dropped the two accuracies are
paired fold for fold.
Reading the result:

- IMU accuracy near its majority-class baseline: movement (as these features
  see it) does not separate the classes, and neural decoding is not
  explained by gross movement.
- IMU accuracy comparable to neural accuracy: the neural result may be
  movement. Do not report it as identity coding without a control that
  regresses movement out.

Events whose window overlaps an IMU gap or falls outside the IMU recording
are dropped **from the baseline only**. The neural event set is never
changed. ``n_events_dropped_no_imu`` says how many were dropped, and
``paired_with_neural`` is False when any were.

The result is one test. Its optional permutation p-value uses the add-one
form (``empirical_p_value``).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from analysis._common._stats_utils import empirical_p_value, majority_class_baseline
from analysis.event_decoding._lda_decoding import _cv_lda_accuracy
from ingestion.imu_import import DEFAULT_EVENT_FEATURES, imu_event_features


def imu_baseline_decode(imu,
                        event_times: np.ndarray,
                        labels: np.ndarray,
                        time_window: Tuple[float, float],
                        time_bin_size: float,
                        cv_folds=5,
                        features: Sequence[str] = DEFAULT_EVENT_FEATURES,
                        gravity_window_sec: float = 2.0,
                        n_shuffles: int = 0,
                        seed: int = 0) -> Dict:
    """Decode *labels* from event-aligned IMU features alone.

    Parameters mirror the neural decoders (``time_window``, ``time_bin_size``,
    ``cv_folds``). ``imu`` is an :class:`ingestion.imu_import.HeadstageImuData`
    on the ephys clock, and ``event_times`` are ephys seconds, the same
    array the neural decode used.

    Returns a dict with ``status`` (``'success'`` or ``'failed'`` + ``error``),
    ``accuracy_mean``/``accuracy_std``/``fold_accuracies``,
    ``balanced_accuracy_mean``, ``baseline_accuracy`` (majority class on the
    events used), ``n_events_used``, ``n_events_dropped_no_imu``,
    ``paired_with_neural``, ``class_counts``, ``features``,
    ``n_features_total``, ``p_value`` (``None`` unless ``n_shuffles > 0``) and
    ``n_shuffles``.
    """
    event_times = np.asarray(event_times, dtype=np.float64)
    labels = np.asarray(labels)
    base = {
        'features': list(features),
        'time_window': tuple(time_window),
        'time_bin_size': time_bin_size,
        'gravity_window_sec': gravity_window_sec,
        'n_shuffles': int(n_shuffles),
        'p_value': None,
        'imu_recording': f"{getattr(imu, 'animal_id', '?')}/{getattr(imu, 'recording_id', '?')}",
    }
    if len(event_times) != len(labels):
        return {**base, 'status': 'failed', 'error': 'event_times and labels differ in length'}

    X, valid = imu_event_features(imu, event_times, time_window, time_bin_size,
                                  features=features, gravity_window_sec=gravity_window_sec)
    n_dropped = int(np.sum(~valid))
    X = X[valid].reshape(int(valid.sum()), -1)
    y = labels[valid]
    base.update({
        'n_events_used': int(len(y)),
        'n_events_dropped_no_imu': n_dropped,
        'paired_with_neural': n_dropped == 0,
        'n_features_total': int(X.shape[1]) if X.ndim == 2 else 0,
    })

    classes, counts = np.unique(y, return_counts=True)
    base['class_counts'] = {str(c): int(n) for c, n in zip(classes, counts)}
    if len(classes) < 2 or counts.min() < 2:
        return {**base, 'status': 'failed',
                'error': f'Too few events with IMU coverage to cross-validate: {base["class_counts"]}'}

    Xs = StandardScaler().fit_transform(X)
    scores = _cv_lda_accuracy(Xs, y, counts, cv_folds)
    balanced = _cv_lda_accuracy(Xs, y, counts, cv_folds, scoring='balanced_accuracy')
    accuracy = float(np.mean(scores))

    p_value: Optional[float] = None
    if n_shuffles > 0:
        rng = np.random.default_rng(seed)
        null = np.array([np.mean(_cv_lda_accuracy(Xs, rng.permutation(y), counts, cv_folds))
                         for _ in range(int(n_shuffles))])
        p_value = empirical_p_value(accuracy, null)

    return {
        **base,
        'status': 'success',
        'accuracy_mean': accuracy,
        'accuracy_std': float(np.std(scores)),
        'fold_accuracies': np.asarray(scores),
        'balanced_accuracy_mean': float(np.mean(balanced)),
        'baseline_accuracy': majority_class_baseline(y),
        'p_value': p_value,
    }


def print_imu_baseline_block(results: Dict) -> None:
    """Print the IMU-only baseline (if any) next to the neural accuracy."""
    imu = results.get('imu_baseline')
    if not imu:
        return
    print(f"\n--- IMU-only movement baseline ({imu.get('imu_recording')}, "
          f"features: {', '.join(imu['features'])}) ---")
    if imu.get('status') != 'success':
        print(f"IMU baseline failed: {imu.get('error')}")
        return
    print(f"IMU accuracy: {imu['accuracy_mean']:.1%} ± {imu['accuracy_std']:.1%} "
          f"(majority-class baseline {imu['baseline_accuracy']:.1%}; "
          f"balanced {imu['balanced_accuracy_mean']:.1%})")
    if imu['p_value'] is not None:
        print(f"IMU permutation p = {imu['p_value']:.4f} ({imu['n_shuffles']} shuffles)")
    print(f"Events used: {imu['n_events_used']} "
          f"(dropped for missing IMU: {imu['n_events_dropped_no_imu']}; "
          f"paired with neural folds: {imu['paired_with_neural']})")
