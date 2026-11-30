#!/usr/bin/env python3
"""
Partner-identity decoding controls: loading wrapper + the frozen pipeline.

Thin I/O layer over :mod:`analysis.identity_controls.identity_controls` (read
that module's docstring for the statistics). Three entry points:

- :func:`load_identity_session` — holdout gate, then load one animal-recording
  exactly as the published per-cell decode does and return plain arrays
  (spike times, event times, partner labels) for the core.
- :func:`load_focal_covariates` — the focal animal's position and speed before
  each event, from the APT tracking chunks, for
  :func:`~analysis.identity_controls.identity_controls.match_events`.
- :func:`run_identity_controls` — the frozen per-animal-recording pipeline:
  published features, time-contiguous folds, block label shuffle.

Cell and event selection are the same as
``analysis.event_decoding.decode_opponent_identity.decode_opponent_identity_population``
(quality cells, ``quality_ephys_window``, ``extract_opponent_labels``, the
padded-window re-check, the min-events re-check, then the top-N opponents),
via :func:`select_identity_events`;
``tests/test_identity_controls.py::TestSelectionMatchesPublished`` compares the
two on the same inputs.

Statistical notes
-----------------
* The pipeline's one test per animal-recording is ``observed_score`` (mean over
  cells of the pooled out-of-fold balanced accuracy, contiguous folds) against
  a block label shuffle; its p-value is
  ``significance_population['p_population']``. Assumes events are exchangeable
  within a ``block_s`` block.
* ``behavioral_summary['block_capacity']`` and
  ``significance_population['resolvable']`` say whether that shuffle could have
  rejected at all on these events. Read them before a non-rejection.
* ``significance_resolution`` is ``fdr_resolution(n_cells, n_shuffles, alpha)``
  for the per-cell p-values, which are descriptive only.
* Sample sizes are reported with the event file's row count
  (``n_event_rows``), because the canonical scoring of a session has been
  replaced before (CLAUDE.md, ``HZ-DATA-007``).

Usage::

    python -m analysis.identity_controls.run_identity_controls \\
        --animal_id 631 --session_id 20251216 --n_shuffles 1000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis._common._stats_utils import fdr_resolution  # noqa: E402
from analysis.identity_controls.identity_controls import (  # noqa: E402
    ANALYSIS_TITLE,
    CLASS_LABEL,
    block_label_permutations,
    block_permutation_capacity,
    event_features,
    label_permutation_test,
    per_cell_scores,
    standardize_features,
    time_block_folds,
)

logger = logging.getLogger(__name__)

#: Level of the single population test, and of the per-cell resolution report.
#: A constant, not a knob: the pipeline is meant to be run one way.
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Selection (no I/O: takes loaded objects)
# ---------------------------------------------------------------------------

def select_identity_events(ks_data, behavior_data, animal_id: str, *,
                           behavior_type: Optional[Union[str, Iterable[str]]] = 'EC',
                           max_opponents: Optional[int] = 2,
                           min_events_per_class: int = 5,
                           time_window: Tuple[float, float] = (-1.0, 2.0),
                           baseline_window: Optional[Tuple[float, float]] = None,
                           quality_thresholds: Optional[Dict] = None) -> Dict:
    """Cells, events and partner labels, selected as the published decode does.

    Mirrors ``decode_opponent_identity_population`` with
    ``use_quality_cells=True``, ``alignment='start'``,
    ``label_mode='opponent'``, ``restrict_to_ephys_range=True``, step for step
    and in the same order:

    1. quality cells and their ``quality_ephys_window``;
    2. ``extract_opponent_labels`` restricted to that window;
    3. drop events whose padded analysis window leaves the window (here the
       padding also covers ``baseline_window`` when one is given);
    4. re-apply ``min_events_per_class`` to what is left;
    5. keep the top ``max_opponents`` opponents by surviving event count.

    ``behavior_data`` must already be on the ephys clock (``HZ-API-002``).
    Raises ``ValueError`` when nothing usable is left.
    """
    from ingestion.kilosort_data_import import DEFAULT_QUALITY_THRESHOLDS

    thresholds = (dict(DEFAULT_QUALITY_THRESHOLDS) if quality_thresholds is None
                  else quality_thresholds)
    cluster_ids, spike_times_list = ks_data.get_filtered_cells_spike_times(**thresholds)
    if len(cluster_ids) == 0:
        raise ValueError('No cells selected')
    ephys_lo, ephys_hi = ks_data.quality_ephys_window(**thresholds)
    if ephys_lo == 0.0 and ephys_hi == 0.0:
        raise ValueError('Selected cells have no spikes')
    ephys_time_range = (float(ephys_lo), float(ephys_hi))

    starts, ends, labels = behavior_data.extract_opponent_labels(
        animal_id, behavior_type, min_events_per_class,
        ephys_time_range=ephys_time_range,
    )
    if len(starts) == 0:
        raise ValueError(f"No events found for behavior type {behavior_type!r}")
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    labels = np.asarray(labels)

    pad_lo, pad_hi = float(time_window[0]), float(time_window[1])
    if baseline_window is not None:
        pad_lo = min(pad_lo, float(baseline_window[0]))
        pad_hi = max(pad_hi, float(baseline_window[1]))
    in_range = (starts + pad_lo >= ephys_lo) & (starts + pad_hi <= ephys_hi)
    n_dropped = int(np.sum(~in_range))
    starts, ends, labels = starts[in_range], ends[in_range], labels[in_range]
    if len(starts) == 0:
        raise ValueError('No events within ephys time range')

    if min_events_per_class > 1:
        unique_after, counts_after = np.unique(labels, return_counts=True)
        keep = np.isin(labels, unique_after[counts_after >= min_events_per_class])
        starts, ends, labels = starts[keep], ends[keep], labels[keep]
    if len(np.unique(labels)) < 2:
        raise ValueError('Fewer than 2 classes remain after ephys-range filtering')

    if max_opponents is not None:
        # Same expression as the published function, ties included.
        unique_opps, counts = np.unique(labels, return_counts=True)
        top = unique_opps[np.argsort(counts)[::-1][:max_opponents]]
        keep = np.isin(labels, top)
        starts, ends, labels = starts[keep], ends[keep], labels[keep]

    classes, counts = np.unique(labels, return_counts=True)
    return {
        'cluster_ids': list(cluster_ids),
        'spike_times_list': list(spike_times_list),
        'event_times': starts,
        'event_end_times': ends,
        'labels': labels,
        'ephys_time_range': ephys_time_range,
        'class_counts': {str(c): int(n) for c, n in zip(classes, counts)},
        'n_events_dropped_outside_ephys_range': n_dropped,
        'quality_thresholds': thresholds,
    }


def _count_csv_rows(path) -> int:
    """Data rows in a CSV (lines minus the header)."""
    with open(path, 'rb') as fh:
        return max(sum(1 for line in fh if line.strip()) - 1, 0)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_identity_session(animal_id: str, session_id: str, *,
                          config_path: Optional[str] = None,
                          events_file: Optional[str] = None,
                          behavior_type: Optional[Union[str, Iterable[str]]] = 'EC',
                          max_opponents: Optional[int] = 2,
                          min_events_per_class: int = 5,
                          time_window: Tuple[float, float] = (-1.0, 2.0),
                          baseline_window: Optional[Tuple[float, float]] = None,
                          quality_thresholds: Optional[Dict] = None,
                          multi_animal: bool = False,
                          purpose: str = 'exploratory',
                          hypothesis_id: Optional[int] = None) -> Dict:
    """Holdout gate, then load one animal-recording into plain arrays.

    The first thing this does is ``LabNotebook().assert_not_held_out(...)``,
    before any ``DataStorageManager`` exists; ``HoldoutViolation`` and
    ``HoldoutIndeterminate`` propagate (they are not turned into a
    ``'failed'`` dict). Pass ``multi_animal=True`` if the caller will go on to
    read a partner's tracking (proximity events), so an animal-scoped
    reservation is honoured.

    Loading then follows the published run
    (``plot_decoding_accuracy_violins.run_group``): the cohort's config from
    ``resolve_cohort_config`` (so cohort 9 and its Greyware sync work),
    ``load_kilosort_data(dsm.get_kilosort_path())``, the date-resolved
    canonical event file — or, with ``events_file``, the explicit CSV read by
    ``load_events_override`` (the documented ``HZ-DATA-007`` exception; how
    the FERAL dyadic events are read) — then ``DataSyncManager(dsm,
    dio_channel=1)`` and ``synchronize_with_ephys`` *before* any label
    extraction (``HZ-API-002``). Selection is :func:`select_identity_events`.

    Returns ``{'status': 'success', 'animal_id', 'session_id',
    'recording_id', 'cluster_ids', 'spike_times_list', 'event_times',
    'event_end_times', 'labels', 'ephys_time_range', 'class_counts',
    'events_file' (path actually read), 'n_event_rows' (rows in that file),
    'n_event_rows_on_date' (rows loaded after the per-date cut of a multi-day
    file), 'n_events_dropped_outside_ephys_range', 'quality_thresholds',
    'config_path', 'dsm', 'sync'}``; any failure after the gate returns
    ``{'error': str(e), 'status': 'failed'}``.

    Note: importing ``plot_decoding_accuracy_violins`` selects matplotlib's
    ``Agg`` backend as a side effect.
    """
    from database.lab_notebook import LabNotebook

    LabNotebook().assert_not_held_out(
        session_id, animal_id, purpose=purpose, hypothesis_id=hypothesis_id,
        multi_animal=multi_animal,
    )

    try:
        from analysis.event_decoding.plot_decoding_accuracy_violins import (
            load_events_override,
            resolve_cohort_config,
        )
        from ingestion.data_paths import DataStorageManager
        from ingestion.ephys_sync import DataSyncManager
        from ingestion.kilosort_data_import import load_kilosort_data
        from video.behavioral_events import load_behavioral_events

        resolved_config = resolve_cohort_config(session_id, config_path)
        dsm = DataStorageManager(animal_id, session_id, config_path=resolved_config)
        ks_data = load_kilosort_data(dsm.get_kilosort_path())

        if events_file:
            behavior_data = load_events_override(str(events_file), dsm.session_id)
            events_path = str(events_file)
            n_event_rows = _count_csv_rows(events_file)
        else:
            behavior_data = load_behavioral_events(
                dsm.get_behavioral_event_files(), session_id=dsm.session_id)
            files = [str(f) for f in behavior_data.event_files]
            events_path = files[0] if len(files) == 1 else files
            n_event_rows = int(len(behavior_data.events_data))
        n_event_rows_on_date = int(len(behavior_data.events_data))

        # Sync before any label extraction (HZ-API-002).
        sync = DataSyncManager(dsm, dio_channel=1)
        if not behavior_data.synchronize_with_ephys(sync, create_new_columns=True):
            raise RuntimeError('Could not synchronize behavioural events with the ephys clock')

        selected = select_identity_events(
            ks_data, behavior_data, animal_id,
            behavior_type=behavior_type, max_opponents=max_opponents,
            min_events_per_class=min_events_per_class, time_window=time_window,
            baseline_window=baseline_window, quality_thresholds=quality_thresholds,
        )
    except Exception as e:
        logger.exception("load_identity_session failed for %s/%s", animal_id, session_id)
        return {'error': str(e), 'status': 'failed'}

    out = {
        'status': 'success',
        'animal_id': animal_id,
        'session_id': session_id,
        'recording_id': dsm.recording_id,
        'events_file': events_path,
        'n_event_rows': int(n_event_rows),
        'n_event_rows_on_date': n_event_rows_on_date,
        'config_path': resolved_config,
        'dsm': dsm,
        'sync': sync,
    }
    out.update(selected)
    return out


def _mean_in_windows(t: np.ndarray, values: np.ndarray, starts: np.ndarray,
                     ends: np.ndarray) -> np.ndarray:
    """Mean of ``values`` over samples with ``starts <= t < ends``; NaN if none.

    ``t`` must be sorted; ``values`` is ``(n_samples, n_columns)``.
    """
    lo = np.searchsorted(t, starts, side='left')
    hi = np.searchsorted(t, ends, side='left')
    csum = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    n = (hi - lo).astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (csum[hi] - csum[lo]) / n[:, None]
    out[n == 0] = np.nan
    return out


def load_focal_covariates(dsm, sync, animal: str, event_times: np.ndarray,
                          pre_window: Tuple[float, float] = (-1.0, 0.0)):
    """Focal position and speed before each event, from the APT tracking chunks.

    Returns a ``pandas.DataFrame`` with one row per event and columns ``x``,
    ``y`` (pixels) and ``speed`` (pixels/s): the mean over the tracked frames
    in ``[t + pre_window[0], t + pre_window[1])``, NaN where no tracked frame
    falls in that window.

    Only APT chunks are used (``is_apt_format``), so every value is in the one
    APT pixel space; the manual mask-metrics file is tracked on a differently
    sized frame and is skipped. No ``pixels_per_cm`` is applied — the config's
    value was calibrated on the other frame (CLAUDE.md). Every chunk goes
    through ``resolve_tracking_on_ephys_clock``, the only tracking<->ephys
    conversion; chunks with no frame timestamps, or with no frame inside the
    events' span, are skipped. ``df.attrs['tracking_files']`` lists what was
    used and ``df.attrs['units']`` is ``'pixels'``.
    """
    import pandas as pd

    from ingestion._conventions import canonical_rat_id
    from video.tracking_import import (
        is_apt_format,
        load_tracking_data,
        resolve_tracking_on_ephys_clock,
    )

    event_times = np.asarray(event_times, dtype=np.float64).ravel()
    columns = ['x', 'y', 'speed']
    out = pd.DataFrame(np.full((event_times.size, 3), np.nan), columns=columns)
    out.attrs['units'] = 'pixels'
    out.attrs['tracking_files'] = []
    if event_times.size == 0:
        return out

    focal = canonical_rat_id(str(animal))
    t_lo = float(np.min(event_times) + pre_window[0])
    t_hi = float(np.max(event_times) + pre_window[1])
    frames = []
    for path in dsm.get_tracking_files():
        tracking = load_tracking_data(path)
        if not is_apt_format(tracking.tracking_format):
            continue
        if tracking.timestamps is None or len(tracking.timestamps) == 0:
            logger.warning("Skipping %s: no frame timestamps", path)
            continue
        resolved = resolve_tracking_on_ephys_clock(
            tracking, sync, [focal], t_start_ephys=t_lo, t_end_ephys=t_hi)
        df = resolved.get(focal)
        if df is None or len(df) == 0:
            continue                       # does not overlap the events' span
        frames.append(df[['t'] + columns])
        out.attrs['tracking_files'].append({
            'file': str(path), 'format': tracking.tracking_format,
            'timestamp_source': getattr(tracking, 'timestamp_source', None),
            'n_frames': int(len(df)),
        })
    if not frames:
        return out

    track = pd.concat(frames).sort_values('t').drop_duplicates('t')
    means = _mean_in_windows(
        track['t'].to_numpy(dtype=np.float64),
        track[columns].to_numpy(dtype=np.float64),
        event_times + pre_window[0], event_times + pre_window[1])
    out[columns] = means
    return out


# ---------------------------------------------------------------------------
# The frozen pipeline
# ---------------------------------------------------------------------------

def run_identity_controls(animal_id: str, session_id: str, *,
                          config_path: Optional[str] = None,
                          events_file: Optional[str] = None,
                          behavior_type: Optional[Union[str, Iterable[str]]] = 'EC',
                          max_opponents: Optional[int] = 2,
                          min_events_per_class: int = 5,
                          time_window: Tuple[float, float] = (-1.0, 2.0),
                          time_bin_size: float = 0.5,
                          n_splits: int = 5,
                          block_s: float = 900.0,
                          n_shuffles: int = 0,
                          seed: int = 0,
                          purpose: str = 'exploratory',
                          hypothesis_id: Optional[int] = None) -> Dict:
    """The frozen partner-identity control for one animal-recording.

    Published features (no baseline), :func:`time_block_folds`, and — when
    ``n_shuffles > 0`` — :func:`block_label_permutations` +
    :func:`label_permutation_test`. ``n_shuffles=0`` (the default) computes the
    observed score only.

    Cells with no spike in any event window are dropped before scoring, as the
    published decode drops its ``'no_spikes'`` cells; the count is in
    ``behavioral_summary['n_cells_dropped_no_spikes']``.

    Returns ``status``, ``parameters`` (every knob, plus ``alpha``,
    ``class_label`` and ``analysis_title``), ``behavioral_summary``
    (``n_events``, ``class_counts``, ``unique_classes``, ``events_file``,
    ``n_event_rows``, ``ephys_time_range``, ``n_cells``, ``block_capacity``,
    ...), ``observed_score``, ``observed_per_cell``, ``cluster_ids``,
    ``event_times``, ``labels``, ``folds``, ``significance_population`` (the
    :func:`label_permutation_test` dict; ``None`` when off) and
    ``significance_resolution`` (``fdr_resolution(n_cells, n_shuffles, alpha)``
    for the per-cell p-values; ``None`` when off). Failure returns
    ``{'error': str(e), 'status': 'failed'}``; a held-out target raises.

    Assumptions: the population p-value assumes events are exchangeable within
    a ``block_s`` block (see :func:`label_permutation_test`). It is one test
    per animal-recording; running several animal-recordings is a family whose
    size must come from the lab notebook, not from this function.
    """
    session = load_identity_session(
        animal_id, session_id, config_path=config_path, events_file=events_file,
        behavior_type=behavior_type, max_opponents=max_opponents,
        min_events_per_class=min_events_per_class, time_window=time_window,
        baseline_window=None, purpose=purpose, hypothesis_id=hypothesis_id,
    )
    if session.get('status') != 'success':
        return session

    try:
        return _run_on_arrays(
            session, time_window=time_window, time_bin_size=time_bin_size,
            n_splits=n_splits, block_s=block_s, n_shuffles=n_shuffles, seed=seed,
            parameters={
                'animal_id': animal_id, 'session_id': session_id,
                'config_path': config_path, 'events_file': events_file,
                'behavior_type': behavior_type, 'max_opponents': max_opponents,
                'min_events_per_class': min_events_per_class,
                'time_window': tuple(time_window), 'time_bin_size': time_bin_size,
                'n_splits': int(n_splits), 'block_s': float(block_s),
                'n_shuffles': int(n_shuffles), 'seed': int(seed),
                'purpose': purpose, 'hypothesis_id': hypothesis_id,
                'alpha': ALPHA,
                'class_label': CLASS_LABEL, 'analysis_title': ANALYSIS_TITLE,
            })
    except Exception as e:
        logger.exception("run_identity_controls failed for %s/%s", animal_id, session_id)
        return {'error': str(e), 'status': 'failed'}


def _run_on_arrays(session: Dict, *, time_window, time_bin_size, n_splits, block_s,
                   n_shuffles, seed, parameters: Dict) -> Dict:
    """The pipeline proper, on a :func:`load_identity_session`-shaped dict."""
    event_times = np.asarray(session['event_times'], dtype=np.float64)
    labels = np.asarray(session['labels'])
    cluster_ids = list(session['cluster_ids'])

    raw = event_features(session['spike_times_list'], event_times,
                         time_window=tuple(time_window), time_bin_size=time_bin_size,
                         baseline_window=None, standardize=False)
    active = np.any(raw != 0, axis=(0, 2))
    if not np.any(active):
        raise ValueError('No cell has a spike in any event window')
    X = standardize_features(raw[:, active, :])
    kept_ids = [cid for cid, keep in zip(cluster_ids, active) if keep]

    folds = time_block_folds(event_times, n_splits)
    observed_per_cell = per_cell_scores(X, labels, folds)

    significance_population = None
    significance_resolution = None
    if n_shuffles > 0:
        perms = block_label_permutations(labels, event_times, block_s=block_s,
                                         n_perm=n_shuffles, seed=seed)
        significance_population = label_permutation_test(
            X, labels, folds, perms, alpha=ALPHA, keep_null_per_cell=True)
        significance_resolution = fdr_resolution(len(kept_ids), n_shuffles, ALPHA)

    classes, counts = np.unique(labels, return_counts=True)
    return {
        'status': 'success',
        'parameters': parameters,
        'behavioral_summary': {
            'n_events': int(event_times.size),
            'unique_classes': classes,
            'class_counts': {str(c): int(n) for c, n in zip(classes, counts)},
            'events_file': session.get('events_file'),
            'n_event_rows': session.get('n_event_rows'),
            'n_event_rows_on_date': session.get('n_event_rows_on_date'),
            'ephys_time_range': session.get('ephys_time_range'),
            'event_time_range': (float(event_times.min()), float(event_times.max())),
            'n_events_dropped_outside_ephys_range':
                session.get('n_events_dropped_outside_ephys_range'),
            'n_cells': int(len(kept_ids)),
            'n_cells_dropped_no_spikes': int(np.sum(~active)),
            'recording_id': session.get('recording_id'),
            'fold_class_counts': [
                {str(c): int(np.sum((folds == f) & (labels == c))) for c in classes}
                for f in np.unique(folds)],
            'block_capacity': block_permutation_capacity(labels, event_times, block_s),
        },
        'observed_score': float(np.mean(observed_per_cell)),
        'observed_per_cell': observed_per_cell,
        'cluster_ids': kept_ids,
        'event_times': event_times,
        'labels': labels,
        'folds': folds,
        'significance_population': significance_population,
        'significance_resolution': significance_resolution,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_summary(results: Dict) -> None:
    """Plain-ASCII summary of a :func:`run_identity_controls` result."""
    if results.get('status') != 'success':
        print(f"FAILED: {results.get('error', 'unknown error')}")
        return
    p = results['parameters']
    b = results['behavioral_summary']
    print(f"\n=== {p['analysis_title']}: {p['animal_id']} / "
          f"{b.get('recording_id') or p['session_id']} ===")
    print(f"events file: {b['events_file']} ({b['n_event_rows']} rows)")
    print(f"events used: {b['n_events']} {p['behavior_type']} "
          f"({', '.join(f'{k}: {v}' for k, v in b['class_counts'].items())})")
    print(f"cells: {b['n_cells']} (dropped, no spikes: {b['n_cells_dropped_no_spikes']})")
    print(f"folds: {p['n_splits']} time-contiguous; class counts per fold: "
          f"{b['fold_class_counts']}")
    cap = b['block_capacity']
    print(f"block shuffle ({cap['block_s']:.0f} s): {cap['n_mixed_blocks']}/{cap['n_blocks']} "
          f"blocks hold both classes, {cap['n_events_in_mixed_blocks']}/{cap['n_events']} "
          f"events can move, 10^{cap['log10_n_distinct']:.1f} distinct relabellings")
    n_classes = len(b['class_counts'])
    print(f"population identity score (mean balanced accuracy): "
          f"{results['observed_score']:.4f} (chance {1.0 / n_classes:.3f})")
    sig = results.get('significance_population')
    if sig is None:
        print("no permutation test (n_shuffles=0)")
        return
    print(f"block-shuffle null: {sig['null_mean']:.4f} +/- {sig['null_sd']:.4f} "
          f"(95% [{sig['null_ci'][0]:.4f}, {sig['null_ci'][1]:.4f}]), "
          f"effect {sig['effect']:+.4f}, z {sig['z']:.2f}")
    print(f"p_population = {sig['p_population']:.4g} "
          f"({sig['n_perm']} permutations, floor {sig['p_floor']:.4g})")
    if not sig['resolvable']:
        print("  [!] UNRESOLVABLE: the block shuffle could not have rejected on these "
              "events; this p-value says nothing about the data.")
    print(f"cells above their own null 95th percentile: {sig['n_cells_above_null95']}"
          f"/{sig['n_cells']} (p = {sig['p_n_cells_above']:.4g})")
    res = results.get('significance_resolution')
    if res is not None and not res['resolvable']:
        print(f"per-cell p-values are descriptive only: {res['n_tests']} cells x "
              f"{res['n_shuffles']} shuffles gives a best achievable q of "
              f"{res['best_achievable_q']:.2f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='Partner-identity decoding controls (time-contiguous folds, '
                    'block label shuffle) for one animal-recording.')
    parser.add_argument('--animal_id', type=str, required=True)
    parser.add_argument('--session_id', type=str, required=True)
    parser.add_argument('--n_shuffles', type=int, default=0,
                        help='Block label permutations (0 = observed score only).')
    parser.add_argument('--events_file', type=str, default=None,
                        help='Explicit events CSV instead of the date-resolved canonical '
                             'file (e.g. results/feral_import/feral_dyadic_events.csv).')
    parser.add_argument('--config_path', type=str, default=None)
    parser.add_argument('--block_s', type=float, default=900.0)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    results = run_identity_controls(
        args.animal_id, args.session_id, config_path=args.config_path,
        events_file=args.events_file, block_s=args.block_s,
        n_shuffles=args.n_shuffles, seed=args.seed,
    )
    print_summary(results)
    return 0 if results.get('status') == 'success' else 1


if __name__ == '__main__':
    sys.exit(main())
