#!/usr/bin/env python3
"""
Opponent Identity Decoding from Single Cell Ephys Activity

Decodes which opponent animal was involved in each behavioral event from
single-cell ephys activity using cross-validated LDA. The shared core
(spike alignment, feature extraction, LDA/CV, cell selection) lives in
``analysis/event_decoding/_lda_decoding.py``; the shared plots live in
``analysis/event_decoding/decoding_plots.py``. This module is the opponent-flavored wrapper.

Usage:
    from analysis.event_decoding.decode_opponent_identity import decode_opponent_identity_population
    from ingestion.kilosort_data_import import load_kilosort_data
    from video.behavioral_events import load_behavioral_events
    from ingestion.data_paths import DataStorageManager

    data_manager = DataStorageManager("631", "20251216", auto_load=True)
    ks_data = load_kilosort_data(data_manager)
    behavior_data = load_behavioral_events(
        data_manager.get_behavioral_event_files(),
        session_id=data_manager.session_id,
    )

    results = decode_opponent_identity_population(
        ks_data=ks_data,
        behavior_data=behavior_data,
        animal_of_interest="631",
        behavior_type='F',
        use_quality_cells=True,
        alignment='start',
        time_window=(-0.5, 1.0),
        time_bin_size=0.1,
        cv_folds=5,
    )
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from analysis.event_decoding._lda_decoding import (
    align_spikes_to_events,
    compute_population_significance,
    extract_firing_rate_features,
    print_baseline_block,
    print_significance_block,
    run_population_per_cell_decode,
    run_time_resolved_population_decode,
    single_cell_lda_decode,
)
from analysis._common._stats_utils import majority_class_baseline
from analysis.event_decoding._imu_baseline import imu_baseline_decode, print_imu_baseline_block
from ingestion.imu_import import DEFAULT_EVENT_FEATURES as _DEFAULT_IMU_FEATURES
from ingestion import kilosort_data_import as _kilosort_data_import

DEFAULT_QUALITY_THRESHOLDS = getattr(
    _kilosort_data_import,
    'DEFAULT_QUALITY_THRESHOLDS',
    {
        'min_firing_rate': 0.5,
        'min_presence_ratio': 0.8,
        'max_cv_isi': 5.0,
    },
)
from analysis.event_decoding.decoding_plots import (
    plot_best_cells_decoding,
    plot_decoding_accuracy_distribution,
    plot_decoding_summary,
    plot_time_resolved_decoding,
    plot_top_cells_firing_rates,
    plot_top_cells_rasters,
)


_CLASS_LABEL = 'Opponent'
_ANALYSIS_TITLE = 'Opponent Identity Decoding'


def decode_opponent_identity_single_cell(spike_times: np.ndarray,
                                         event_times: np.ndarray,
                                         opponent_labels: np.ndarray,
                                         alignment: str = 'start',
                                         time_window: Tuple[float, float] = (-1.0, 2.0),
                                         time_bin_size: float = 0.5,
                                         cv_folds: int = 5,
                                         min_events_per_class: int = 5,
                                         selected_opponents: Optional[List[str]] = None) -> Dict:
    """Decode opponent identity from single-cell activity using cross-validated LDA.

    Thin wrapper around ``single_cell_lda_decode``; applies an optional
    ``selected_opponents`` filter first. Result dict keys are unchanged.
    """
    if selected_opponents is not None:
        mask = np.isin(opponent_labels, selected_opponents)
        event_times = event_times[mask]
        opponent_labels = opponent_labels[mask]

    return single_cell_lda_decode(
        spike_times=spike_times,
        event_times=event_times,
        labels=opponent_labels,
        time_window=time_window,
        time_bin_size=time_bin_size,
        cv_folds=cv_folds,
        min_events_per_class=min_events_per_class,
    )


def _extract_labels(behavior_data,
                    animal_of_interest: str,
                    behavior_type: Optional[Union[str, Iterable[str]]],
                    min_events_per_class: int,
                    label_mode: str,
                    ephys_time_range: Optional[Tuple[float, float]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if label_mode == 'group':
        return behavior_data.extract_group_labels(
            animal_of_interest, behavior_type, min_events_per_class,
            ephys_time_range=ephys_time_range,
        )
    return behavior_data.extract_opponent_labels(
        animal_of_interest, behavior_type, min_events_per_class,
        ephys_time_range=ephys_time_range,
    )


def decode_opponent_identity_population(ks_data,
                                        behavior_data,
                                        animal_of_interest: str,
                                        behavior_type: Optional[Union[str, Iterable[str]]] = None,
                                        use_quality_cells: bool = True,
                                        quality_thresholds: Optional[Dict] = None,
                                        alignment: str = 'start',
                                        time_window: Tuple[float, float] = (-1.0, 2.0),
                                        time_bin_size: float = 0.5,
                                        cv_folds: int = 5,
                                        min_events_per_class: int = 5,
                                        selected_opponents: Optional[List[str]] = None,
                                        max_opponents: Optional[int] = None,
                                        label_mode: str = 'opponent',
                                        n_shuffles: int = 0,
                                        alpha: float = 0.05,
                                        seed: int = 0,
                                        null_mode: str = 'per_cell',
                                        restrict_to_ephys_range: bool = True,
                                        imu_data=None,
                                        imu_features: Tuple[str, ...] = _DEFAULT_IMU_FEATURES) -> Dict:
    """Decode opponent identity across the population (per-cell LDA).

    ``behavior_type`` may be a single abbreviation (``'EC'``), a list of
    them (``['EC', 'F']`` — any matching event is kept), or ``None`` for
    every type; passed straight through to ``extract_opponent_labels`` /
    ``extract_group_labels``.

    ``n_shuffles`` (default 0, i.e. off) opts into the rigor layer: a
    label-permutation significance test + Benjamini-Hochberg FDR correction
    across cells (see ``analysis.event_decoding._lda_decoding.compute_population_significance``).
    When enabled it populates three keys — ``significance`` (per-cell dict),
    ``significance_population`` (the single well-resolved population-level
    test, the right headline when events are few), and
    ``significance_resolution`` (**check ``resolvable`` before reading a null
    per-cell result as biology**). ``null_mode='pooled'`` trades a shared-null
    assumption for ~n_cells better p-value resolution at the same compute.
    When off, all three are ``None`` and every other key is unchanged.

    ``restrict_to_ephys_range`` (default ``True``) drops any event whose
    ``time_window`` around it falls partly or fully outside
    ``[min, max]`` of the selected cells' own spike times. A behavioral
    event can be timestamped well past the point where the selected cells
    stop firing (e.g. a stale cached ``duration_seconds`` reports a longer
    window than the cells actually have data for — see the
    ``duration_disagrees_with_window`` gotcha in CLAUDE.md); decoding such
    an event pulls all-zero features regardless of the true label. Set to
    ``False`` to reproduce the old behavior of decoding every event
    ``_extract_labels`` returns.

    ``imu_data`` (a ``HeadstageImuData`` from ``ingestion.imu_import``, default
    ``None``) opts into the movement-confound control. The same final events
    and labels are decoded from event-aligned IMU features alone (window, bin
    grid and CV folds as the neural decode; see
    ``analysis.event_decoding._imu_baseline``), and the result goes under
    ``imu_baseline``. It uses ``n_shuffles`` for its own single permutation
    test. When off, ``imu_baseline`` is ``None`` and nothing else changes.
    """
    if label_mode not in ('opponent', 'group'):
        raise ValueError(f"label_mode must be 'opponent' or 'group', got {label_mode!r}")

    # Cell selection happens first so the ephys window it implies can be
    # passed into label extraction below (an opponent with too few in-range
    # events is then excluded right away, before selected_opponents/
    # max_opponents ever sees it).
    if use_quality_cells:
        quality_thresholds = dict(DEFAULT_QUALITY_THRESHOLDS) if quality_thresholds is None else quality_thresholds
        selected_cluster_ids, spike_times_list = ks_data.get_filtered_cells_spike_times(**quality_thresholds)
        print(f"Using {len(selected_cluster_ids)} quality-filtered cells")
    else:
        selected_cluster_ids = list(ks_data.ks_ids)
        spike_times_list = list(ks_data.spike_times_by_cell)
        print(f"Using all {len(selected_cluster_ids)} cells")

    if len(selected_cluster_ids) == 0:
        print("No cells selected for analysis")
        return {'error': 'No cells selected', 'status': 'failed'}

    ephys_time_range = None
    if restrict_to_ephys_range:
        if use_quality_cells:
            ephys_lo, ephys_hi = ks_data.quality_ephys_window(**quality_thresholds)
        else:
            ephys_lo, ephys_hi = ks_data.ephys_window
        if ephys_lo == 0.0 and ephys_hi == 0.0:
            print("Selected cells have no spikes")
            return {'error': 'Selected cells have no spikes', 'status': 'failed'}
        ephys_time_range = (float(ephys_lo), float(ephys_hi))
        print(f"Selected cells' spike time range: [{ephys_lo:.1f}, {ephys_hi:.1f}]s")

    try:
        event_start_times, event_end_times, opponent_labels = _extract_labels(
            behavior_data, animal_of_interest, behavior_type,
            min_events_per_class, label_mode, ephys_time_range=ephys_time_range,
        )
        if len(event_start_times) == 0:
            raise ValueError(f"No events found for behavior type {behavior_type!r}")
        print(f"Found {len(event_start_times)} behavioral events")
    except Exception as e:
        print(f"Error extracting behavioral events: {e}")
        return {'error': str(e), 'status': 'failed'}

    if alignment == 'start':
        event_times = event_start_times
    elif alignment == 'end':
        event_times = event_end_times
    else:
        raise ValueError("alignment must be 'start' or 'end'")

    if selected_opponents is not None:
        mask = np.isin(opponent_labels, selected_opponents)
        event_times = event_times[mask]
        opponent_labels = opponent_labels[mask]

    # The ephys_time_range filter above only checks each event's own
    # (ts_start_ephys, ts_end_ephys) span; it doesn't know about
    # time_window. An event whose own span is in range can still pull an
    # analysis window that sticks out past the selected cells' spikes, so
    # re-check here against the padded window actually used for features.
    n_events_dropped_outside_ephys_range = 0
    if restrict_to_ephys_range:
        ephys_lo, ephys_hi = ephys_time_range
        window_start = event_times + time_window[0]
        window_end = event_times + time_window[1]
        in_range = (window_start >= ephys_lo) & (window_end <= ephys_hi)
        n_events_dropped_outside_ephys_range = int(np.sum(~in_range))
        if n_events_dropped_outside_ephys_range > 0:
            print(f"Dropping {n_events_dropped_outside_ephys_range}/{len(event_times)} events "
                  f"whose ({time_window[0]:+.1f}, {time_window[1]:+.1f})s analysis window falls "
                  f"outside the selected cells' spike time range "
                  f"[{ephys_lo:.1f}, {ephys_hi:.1f}]s")
        event_times = event_times[in_range]
        opponent_labels = opponent_labels[in_range]

        if len(event_times) == 0:
            print("No events remain within the selected cells' ephys time range")
            return {'error': 'No events within ephys time range', 'status': 'failed'}

        # Dropping events can push a class below min_events_per_class even
        # though _extract_labels already enforced that threshold on the
        # pre-filter counts; re-apply it so every remaining class still
        # clears it (otherwise every cell fails single_cell_lda_decode's
        # own check and the run silently decodes 0/N cells).
        if min_events_per_class > 1:
            unique_after, counts_after = np.unique(opponent_labels, return_counts=True)
            valid_after = unique_after[counts_after >= min_events_per_class]
            if len(valid_after) < len(unique_after):
                dropped = sorted(set(unique_after) - set(valid_after))
                print(f"Dropping classes below min_events_per_class={min_events_per_class} "
                      f"after ephys-range filtering: {dropped}")
            keep = np.isin(opponent_labels, valid_after)
            event_times = event_times[keep]
            opponent_labels = opponent_labels[keep]

        if len(np.unique(opponent_labels)) < 2:
            print("Fewer than 2 classes remain after ephys-range filtering")
            return {'error': 'Fewer than 2 classes remain after ephys-range filtering', 'status': 'failed'}

    # max_opponents picks the top-N opponents by count; it runs last so
    # that count reflects the fully ephys-range-filtered events, not the
    # raw pre-filter counts (an opponent that looks well-represented before
    # filtering can end up with very few — or zero — surviving events).
    if max_opponents is not None:
        unique_opps, counts = np.unique(opponent_labels, return_counts=True)
        top_opponents = unique_opps[np.argsort(counts)[::-1][:max_opponents]]
        mask = np.isin(opponent_labels, top_opponents)
        event_times = event_times[mask]
        opponent_labels = opponent_labels[mask]

    cell_results, successful_cluster_ids, accuracies = run_population_per_cell_decode(
        spike_times_list=spike_times_list,
        cluster_ids=selected_cluster_ids,
        event_times=event_times,
        labels=opponent_labels,
        time_window=time_window,
        time_bin_size=time_bin_size,
        cv_folds=cv_folds,
        min_events_per_class=min_events_per_class,
    )

    significance = None
    significance_population = None
    significance_resolution = None
    if n_shuffles > 0 and successful_cluster_ids:
        print(f"Computing label-permutation significance ({n_shuffles} shuffles, "
              f"null_mode={null_mode})...")
        sig = compute_population_significance(
            spike_times_list=spike_times_list,
            cluster_ids=selected_cluster_ids,
            event_times=event_times,
            labels=opponent_labels,
            successful_cluster_ids=successful_cluster_ids,
            time_window=time_window,
            time_bin_size=time_bin_size,
            cv_folds=cv_folds,
            n_shuffles=n_shuffles,
            alpha=alpha,
            seed=seed,
            null_mode=null_mode,
        )
        significance = sig['per_cell']
        significance_population = sig['population']
        significance_resolution = sig['resolution']

    imu_baseline = None
    if imu_data is not None:
        imu_baseline = imu_baseline_decode(
            imu_data, event_times, opponent_labels, time_window, time_bin_size,
            cv_folds=cv_folds, features=imu_features, n_shuffles=n_shuffles, seed=seed,
        )

    n_total = len(selected_cluster_ids)
    baseline_accuracy = majority_class_baseline(opponent_labels)
    balanced = [r['balanced_accuracy'] for r in cell_results.values()
                if r.get('status') == 'success' and np.isfinite(r.get('balanced_accuracy', np.nan))]
    return {
        'cell_results': cell_results,
        'successful_cells': successful_cluster_ids,
        'n_successful_cells': len(successful_cluster_ids),
        'n_total_cells': n_total,
        'success_rate': len(successful_cluster_ids) / n_total if n_total > 0 else 0,
        'population_accuracy_mean': float(np.mean(accuracies)) if accuracies else np.nan,
        'population_accuracy_std': float(np.std(accuracies)) if accuracies else np.nan,
        'population_accuracy_median': float(np.median(accuracies)) if accuracies else np.nan,
        'best_cell_accuracy': float(np.max(accuracies)) if accuracies else np.nan,
        'best_cell_id': successful_cluster_ids[int(np.argmax(accuracies))] if accuracies else None,
        'population_baseline_accuracy': baseline_accuracy,
        'population_balanced_accuracy_mean': float(np.mean(balanced)) if balanced else np.nan,
        'event_times': event_times,
        'labels': opponent_labels,
        'significance': significance,
        'significance_population': significance_population,
        'significance_resolution': significance_resolution,
        'imu_baseline': imu_baseline,
        'parameters': {
            'animal_of_interest': animal_of_interest,
            'behavior_type': behavior_type,
            'use_quality_cells': use_quality_cells,
            'quality_thresholds': quality_thresholds,
            'alignment': alignment,
            'time_window': time_window,
            'time_bin_size': time_bin_size,
            'cv_folds': cv_folds,
            'min_events_per_class': min_events_per_class,
            'max_opponents': max_opponents,
            'label_mode': label_mode,
            'n_shuffles': n_shuffles,
            'alpha': alpha,
            'null_mode': null_mode,
            'restrict_to_ephys_range': restrict_to_ephys_range,
            'ephys_time_range': ephys_time_range,
            'n_events_dropped_outside_ephys_range': n_events_dropped_outside_ephys_range,
            'imu_features': list(imu_features) if imu_data is not None else None,
            'class_label': _CLASS_LABEL,
            'analysis_title': _ANALYSIS_TITLE,
        },
        'behavioral_summary': {
            'n_events': len(event_times),
            'unique_classes': np.unique(opponent_labels),
            'class_counts': dict(zip(*np.unique(opponent_labels, return_counts=True))),
        },
        'status': 'success',
    }


def decode_opponent_identity_time_resolved(ks_data,
                                           behavior_data,
                                           animal_of_interest: str,
                                           behavior_type: Optional[str] = None,
                                           use_quality_cells: bool = True,
                                           quality_thresholds: Optional[Dict] = None,
                                           alignment: str = 'start',
                                           time_window: Tuple[float, float] = (-1.0, 2.0),
                                           time_bin_size: float = 0.5,
                                           time_bin_step: Optional[float] = None,
                                           cv_folds: int = 5,
                                           min_events_per_class: int = 5,
                                           n_shuffles: int = 0,
                                           selected_opponents: Optional[List[str]] = None,
                                           label_mode: str = 'opponent',
                                           restrict_to_ephys_range: bool = True,
                                           imu_data=None,
                                           imu_features: Tuple[str, ...] = _DEFAULT_IMU_FEATURES) -> Dict:
    """Population (multi-cell) LDA decoding of opponent identity per time bin.

    ``restrict_to_ephys_range`` behaves as in
    ``decode_opponent_identity_population`` (see that docstring): drops
    events outside the selected cells' spike time range, first via
    ``ephys_time_range`` passed into label extraction, then again against
    the padded ``time_window`` actually used for features.

    ``imu_data`` adds an ``imu_baseline`` key exactly as in
    ``decode_opponent_identity_population``: one whole-window IMU-only
    decode, not a per-bin one.
    """
    if label_mode not in ('opponent', 'group'):
        return {'error': f"label_mode must be 'opponent' or 'group', got {label_mode!r}",
                'status': 'failed'}

    if use_quality_cells:
        thresholds = dict(DEFAULT_QUALITY_THRESHOLDS) if quality_thresholds is None else quality_thresholds
        selected_cluster_ids, spike_times_list = ks_data.get_filtered_cells_spike_times(**thresholds)
    else:
        selected_cluster_ids = list(ks_data.ks_ids)
        spike_times_list = list(ks_data.spike_times_by_cell)
    if len(selected_cluster_ids) == 0:
        return {'error': 'No cells selected', 'status': 'failed'}

    ephys_time_range = None
    if restrict_to_ephys_range:
        if use_quality_cells:
            ephys_lo, ephys_hi = ks_data.quality_ephys_window(**thresholds)
        else:
            ephys_lo, ephys_hi = ks_data.ephys_window
        if ephys_lo == 0.0 and ephys_hi == 0.0:
            return {'error': 'Selected cells have no spikes', 'status': 'failed'}
        ephys_time_range = (float(ephys_lo), float(ephys_hi))

    try:
        event_start_times, event_end_times, opponent_labels = _extract_labels(
            behavior_data, animal_of_interest, behavior_type,
            min_events_per_class, label_mode, ephys_time_range=ephys_time_range,
        )
        if len(event_start_times) == 0:
            raise ValueError(f"No events found for behavior type '{behavior_type}'")
    except Exception as e:
        return {'error': str(e), 'status': 'failed'}

    if alignment == 'start':
        event_times = event_start_times
    elif alignment == 'end':
        event_times = event_end_times
    else:
        raise ValueError("alignment must be 'start' or 'end'")

    if selected_opponents is not None:
        mask = np.isin(opponent_labels, selected_opponents)
        event_times = event_times[mask]
        opponent_labels = opponent_labels[mask]

    n_events_dropped_outside_ephys_range = 0
    if restrict_to_ephys_range:
        ephys_lo, ephys_hi = ephys_time_range
        window_start = event_times + time_window[0]
        window_end = event_times + time_window[1]
        in_range = (window_start >= ephys_lo) & (window_end <= ephys_hi)
        n_events_dropped_outside_ephys_range = int(np.sum(~in_range))
        event_times = event_times[in_range]
        opponent_labels = opponent_labels[in_range]

        if len(event_times) == 0:
            return {'error': 'No events within ephys time range', 'status': 'failed'}

        if min_events_per_class > 1:
            unique_after, counts_after = np.unique(opponent_labels, return_counts=True)
            valid_after = unique_after[counts_after >= min_events_per_class]
            keep = np.isin(opponent_labels, valid_after)
            event_times = event_times[keep]
            opponent_labels = opponent_labels[keep]

        if len(np.unique(opponent_labels)) < 2:
            return {'error': 'Fewer than 2 classes remain after ephys-range filtering', 'status': 'failed'}

    core = run_time_resolved_population_decode(
        spike_times_list=spike_times_list,
        cluster_ids=selected_cluster_ids,
        event_times=event_times,
        labels=opponent_labels,
        time_window=time_window,
        time_bin_size=time_bin_size,
        time_bin_step=time_bin_step,
        cv_folds=cv_folds,
        n_shuffles=n_shuffles,
    )
    if core.get('status') != 'success':
        return core

    core['event_times'] = event_times
    core['labels'] = opponent_labels
    core['imu_baseline'] = None
    if imu_data is not None:
        core['imu_baseline'] = imu_baseline_decode(
            imu_data, event_times, opponent_labels, time_window, time_bin_size,
            cv_folds=cv_folds, features=imu_features, n_shuffles=n_shuffles,
        )
    core['parameters'] = {
        'animal_of_interest': animal_of_interest,
        'behavior_type': behavior_type,
        'use_quality_cells': use_quality_cells,
        'alignment': alignment,
        'time_window': time_window,
        'time_bin_size': time_bin_size,
        'time_bin_step': core.pop('time_bin_step'),
        'cv_folds': cv_folds,
        'min_events_per_class': min_events_per_class,
        'n_shuffles': n_shuffles,
        'label_mode': label_mode,
        'restrict_to_ephys_range': restrict_to_ephys_range,
        'ephys_time_range': ephys_time_range,
        'n_events_dropped_outside_ephys_range': n_events_dropped_outside_ephys_range,
        'imu_features': list(imu_features) if imu_data is not None else None,
        'class_label': _CLASS_LABEL,
        'analysis_title': _ANALYSIS_TITLE,
    }
    return core


# Command line interface

def main():
    """Command line interface for opponent identity decoding."""
    parser = argparse.ArgumentParser(description='Decode opponent identity from ephys activity')
    parser.add_argument('--animal_id', type=str, required=True, help='Animal identifier')
    parser.add_argument('--session_id', type=str, required=True, help='Session identifier')
    parser.add_argument('--behavior_type', type=str, nargs='+', default=['F'],
                        help='Behavior type(s) to analyze (one or more, e.g. --behavior_type EC F)')
    parser.add_argument('--alignment', type=str, default='start', choices=['start', 'end'],
                        help='Event alignment point')
    parser.add_argument('--time_window', type=float, nargs=2, default=[-0.5, 1.0],
                        help='Time window around events (start end)')
    parser.add_argument('--time_bin_size', type=float, default=0.1, help='Time bin size in seconds')
    parser.add_argument('--cv_folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--use_quality_cells', action='store_true', help='Filter by cell quality')
    parser.add_argument('--n_shuffles', type=int, default=0,
                        help='Label-permutation shuffles for the rigor-layer significance test '
                             '(0 = off, the default; e.g. 200 for a real significance pass)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='FDR threshold for the rigor-layer significance test')
    parser.add_argument('--null_mode', type=str, default='per_cell',
                        choices=['per_cell', 'pooled'],
                        help="Per-cell null (exact, resolution-limited) vs pooled across cells "
                             "(~n_cells better p-value resolution at the same compute, assumes "
                             "cells share a null)")
    parser.add_argument('--max_opponents', type=int, default=None,
                        help='Keep only the top N opponents by event count (applied after '
                             'behavior_type and min_events_per_class filters)')
    parser.add_argument('--config_path', type=str, default=None,
                        help='Cohort config (default: config/default_paths.json, cohort 7); '
                             'e.g. config/cohort9_paths.json')
    parser.add_argument('--imu', action='store_true',
                        help='Also decode from headstage IMU alone (movement-confound baseline)')
    parser.add_argument('--imu_features', type=str, nargs='+', default=list(_DEFAULT_IMU_FEATURES),
                        help='IMU features for the --imu baseline (see ingestion.imu_import.FEATURE_NAMES)')
    parser.add_argument('--save_plots', action='store_true', help='Save plots to files')
    parser.add_argument('--output_dir', type=str, help='Output directory for plots')

    args = parser.parse_args()

    sys.path.append(str(Path(__file__).resolve().parents[2]))

    try:
        from ingestion.kilosort_data_import import load_kilosort_data
        from ingestion.data_paths import get_kilosort_path, DataStorageManager
        from ingestion.ephys_sync import DataSyncManager
        from video.behavioral_events import load_behavioral_events
    except ImportError as e:
        print(f"Import error: {e}")
        return 1

    print(f"Loading data for animal {args.animal_id}, session {args.session_id}")

    try:
        kilosort_path = get_kilosort_path(args.animal_id, args.session_id,
                                          config_path=args.config_path)[0]
        ks_data = load_kilosort_data(kilosort_path)
        print(f"Loaded {len(ks_data.ks_ids)} ephys clusters")

        data_manager = DataStorageManager(args.animal_id, args.session_id,
                                          config_path=args.config_path)
        behavior_data = load_behavioral_events(
            data_manager.get_behavioral_event_files(),
            session_id=data_manager.session_id,
        )
        print(f"Loaded {len(behavior_data.events_data)} behavioral events")

        print("Synchronizing behavioral events to ephys clock...")
        sync = DataSyncManager(data_manager, dio_channel=1)
        behavior_data.synchronize_with_ephys(sync, create_new_columns=True)

        imu_data = None
        if args.imu:
            from ingestion.imu_import import load_imu_for_session
            imu_data = load_imu_for_session(data_manager)
            print(f"Loaded headstage IMU: {imu_data}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return 1

    print("Running opponent identity decoding analysis...")
    results = decode_opponent_identity_population(
        ks_data=ks_data,
        behavior_data=behavior_data,
        animal_of_interest=args.animal_id,
        behavior_type=args.behavior_type,
        use_quality_cells=args.use_quality_cells,
        alignment=args.alignment,
        time_window=tuple(args.time_window),
        time_bin_size=args.time_bin_size,
        cv_folds=args.cv_folds,
        n_shuffles=args.n_shuffles,
        alpha=args.alpha,
        null_mode=args.null_mode,
        max_opponents=args.max_opponents,
        imu_data=imu_data,
        imu_features=tuple(args.imu_features),
    )

    if results['status'] != 'success':
        print(f"Analysis failed: {results.get('error', 'Unknown error')}")
        return 1

    print(f"\n=== OPPONENT IDENTITY DECODING RESULTS ===")
    print(f"Successful cells: {results['n_successful_cells']}/{results['n_total_cells']}")
    print(f"Population accuracy: {results['population_accuracy_mean']:.1%} "
          f"± {results['population_accuracy_std']:.1%}")
    print_baseline_block(results)
    print(f"Best cell accuracy: {results['best_cell_accuracy']:.1%} "
          f"(Cell ID: {results['best_cell_id']})")
    print_significance_block(results, args.alpha)
    print_imu_baseline_block(results)

    if args.save_plots:
        output_dir = Path(args.output_dir) if args.output_dir else Path.cwd()
        output_dir.mkdir(exist_ok=True)
        btag = '+'.join(args.behavior_type)
        summary_path = output_dir / f"opponent_decoding_summary_{args.animal_id}_{args.session_id}_{btag}.png"
        plot_decoding_summary(results, save_path=summary_path)
        dist_path = output_dir / f"opponent_decoding_distribution_{args.animal_id}_{args.session_id}_{btag}.png"
        plot_decoding_accuracy_distribution(results, save_path=dist_path)
        best_path = output_dir / f"opponent_decoding_best_cells_{args.animal_id}_{args.session_id}_{btag}.png"
        plot_best_cells_decoding(results, save_path=best_path)
    else:
        plot_decoding_summary(results)
        plt.show()

    print("Analysis complete!")
    return 0


if __name__ == "__main__":
    exit(main())
