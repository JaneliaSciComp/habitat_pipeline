"""Out-of-fold partner predictions from rat631's neurons, for the "Who is it?" talk video.

Every guess the video shows is an **out-of-fold** prediction: the model that made it was
fitted on the other four folds only. Everything below is fixed in advance and must not be
tuned to move the result (features, window, classes, model, folds, nulls):

* events: ``extract_opponent_labels(animal_of_interest='631', behavior_type='EC',
  min_events_per_class=10, ephys_time_range=ks.quality_ephys_window())`` over the whole
  recording block (not just the video window), canonical ``20251216_behavior_event_df.csv``;
* features: per quality unit, firing rate in three 0.5-s bins over [0, 1.5] s after onset,
  concatenated (``n_cells * 3``), via ``event_aligned_rates``;
* model: ``StandardScaler -> LDA(solver='lsqr', shrinkage='auto')`` in a ``Pipeline``, so the
  scaling is fitted inside each fold;
* folds: ``StratifiedKFold(5, shuffle=True, random_state=42)``, split **once** on the true
  labels and reused for every shuffle (paired comparison, identical folds);
* nulls (1000 each, add-one p-values): free label shuffle, and a shuffle only within 15-min
  blocks (partners are met at different times of day).

Statistic: plain out-of-fold accuracy, compared with the majority-class baseline (CLAUDE.md),
not 1/n_classes. Balanced accuracy and its p-values are stored as secondary.

    python -m analysis.partner_decoder_video.partner_decoder
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._common._rate_tensor import event_aligned_rates  # noqa: E402
from analysis._common._stats_utils import empirical_p_value, majority_class_baseline  # noqa: E402
from analysis._paths import results_dir  # noqa: E402
from analysis.identity_controls.identity_controls import (  # noqa: E402
    block_label_permutations,
    block_permutation_capacity,
    free_label_permutations,
)

OUT = results_dir("partner_decoder_video")
TZ = "America/New_York"

# ---- fixed in advance; do not tune ----------------------------------------------------------
ANIMAL = "631"
SESSION = "20251216_094334"
EVENT_FILE_NAME = "20251216_behavior_event_df.csv"
EXPECTED_EVENT_ROWS = 1141
BEHAVIOR = "EC"
MIN_EVENTS = 10
FEATURE_WINDOW = (0.0, 1.5)
BIN = 0.5
BIN_STARTS = np.array([0.0, 0.5, 1.0])
BIN_ENDS = BIN_STARTS + BIN
N_SPLITS = 5
CV_SEED = 42
N_SHUFFLES = 1000
BLOCK_S = 900.0
NULL_SEED = 0
VIDEO_WALL = ("09:55", "10:50")


# --------------------------------------------------------------------------
# pure functions (tested in tests/test_partner_decoder.py)
# --------------------------------------------------------------------------
def windowed_features(spike_times_list: Sequence[np.ndarray], onsets: np.ndarray,
                      start: float, end: float, bin_s: float) -> np.ndarray:
    """``(n_events, n_cells * n_bins)``: per cell, rate (Hz) in consecutive ``bin_s`` bins
    tiling ``[start, end)`` s from onset. Columns are cell-major."""
    n_bins = int(round((end - start) / bin_s))
    if n_bins < 1 or not np.isclose(start + n_bins * bin_s, end):
        raise ValueError(f"bin {bin_s} s does not tile [{start}, {end}]")
    starts = start + bin_s * np.arange(n_bins)
    rates = event_aligned_rates([np.asarray(s, float) for s in spike_times_list],
                                np.asarray(onsets, float), (start, end),
                                starts, starts + bin_s, bin_s)      # (n_events, n_cells, n_bins)
    return rates.reshape(rates.shape[0], -1).astype(np.float64)


def event_features(spike_times_list: Sequence[np.ndarray], onsets: np.ndarray) -> np.ndarray:
    """``(n_events, n_cells * 3)``: per cell, the rate (Hz) in each 0.5-s bin over [0, 1.5] s.

    Columns are cell-major: ``[cell0_bin0, cell0_bin1, cell0_bin2, cell1_bin0, ...]``.
    """
    return windowed_features(spike_times_list, onsets, FEATURE_WINDOW[0], FEATURE_WINDOW[1], BIN)


def make_model():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("scale", StandardScaler()),
                     ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])


def make_splits(y: np.ndarray, n_splits: int = N_SPLITS,
                seed: int = CV_SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The folds, split once on the true labels; reused unchanged for every shuffle."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(np.asarray(tr), np.asarray(te)) for tr, te in cv.split(np.zeros((y.size, 1)), y)]


def fold_of_event(splits, n: int) -> np.ndarray:
    """Index of the fold whose test set holds each event; checks the folds partition 0..n-1."""
    fold = np.full(n, -1, int)
    for k, (tr, te) in enumerate(splits):
        if np.intersect1d(tr, te).size:
            raise AssertionError(f"fold {k}: train and test overlap")
        if np.any(fold[te] >= 0):
            raise AssertionError(f"fold {k}: an event is in two test sets")
        fold[te] = k
    if np.any(fold < 0):
        raise AssertionError("some events are in no test set")
    return fold


def oof_predict(X: np.ndarray, y: np.ndarray, splits,
                model_factory: Callable = make_model) -> Dict:
    """Out-of-fold labels (``cross_val_predict``) and probabilities (``predict_proba``)."""
    from sklearn.model_selection import cross_val_predict
    y = np.asarray(y)
    classes = np.unique(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = cross_val_predict(model_factory(), X, y, cv=splits)
        proba = cross_val_predict(model_factory(), X, y, cv=splits, method="predict_proba")
    n_mismatch = int(np.sum(classes[np.argmax(proba, axis=1)] != pred))
    if n_mismatch:
        print(f"  note: argmax(proba) differs from predict on {n_mismatch} events", flush=True)
    return {"pred": pred, "proba": proba, "classes": classes,
            "fold": fold_of_event(splits, y.size),
            "train_idx": [tr for tr, _ in splits], "test_idx": [te for _, te in splits],
            "n_argmax_mismatch": n_mismatch}


def balanced_acc(y: np.ndarray, pred: np.ndarray) -> float:
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def _scores_one(X, y_perm, splits, model_factory):
    pred = np.empty_like(y_perm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in splits:
            pred[te] = model_factory().fit(X[tr], y_perm[tr]).predict(X[te])
    return float(np.mean(pred == y_perm)), balanced_acc(y_perm, pred)


def null_scores(X: np.ndarray, y_perms: np.ndarray, splits,
                model_factory: Callable = make_model, n_jobs: int = -1) -> np.ndarray:
    """``(n_perm, 2)`` out-of-fold (accuracy, balanced accuracy), same folds every time."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_scores_one)(X, yp, splits, model_factory)
                                  for yp in y_perms)
    return np.asarray(res, float).reshape(-1, 2)


def add_one_p(observed: float, null: np.ndarray) -> float:
    """``(1 + #{null >= observed}) / (1 + n)``; never 0 (CLAUDE.md)."""
    return empirical_p_value(observed, null)


def decode(X: np.ndarray, y: np.ndarray, onsets: np.ndarray, n_shuffles: int = N_SHUFFLES,
           block_s: float = BLOCK_S, null_seed: int = NULL_SEED,
           model_factory: Callable = make_model, n_jobs: int = -1) -> Dict:
    """OOF predictions + both nulls + summary statistics for one dataset."""
    y = np.asarray(y)
    splits = make_splits(y)
    oof = oof_predict(X, y, splits, model_factory)
    acc = float(np.mean(oof["pred"] == y))
    bacc = balanced_acc(y, oof["pred"])
    free = free_label_permutations(y, n_shuffles, seed=null_seed)
    blk = block_label_permutations(y, onsets, block_s=block_s, n_perm=n_shuffles, seed=null_seed)
    null_free = null_scores(X, free, splits, model_factory, n_jobs)
    null_block = null_scores(X, blk, splits, model_factory, n_jobs)
    classes, counts = np.unique(y, return_counts=True)
    stats = {
        "n_events": int(y.size),
        "n_per_class": {str(c): int(n) for c, n in zip(classes, counts)},
        "n_classes": int(classes.size),
        "accuracy": acc,
        "n_correct": int(np.sum(oof["pred"] == y)),
        "balanced_accuracy": bacc,
        "majority_class_baseline": majority_class_baseline(y),
        "majority_class": str(classes[np.argmax(counts)]),
        "chance_1_over_n": 1.0 / classes.size,
        "n_shuffles": int(n_shuffles),
        "p_label_shuffle": add_one_p(acc, null_free[:, 0]),
        "p_time_block": add_one_p(acc, null_block[:, 0]),
        "p_label_shuffle_balanced": add_one_p(bacc, null_free[:, 1]),
        "p_time_block_balanced": add_one_p(bacc, null_block[:, 1]),
        "null_label_shuffle_mean_accuracy": float(np.mean(null_free[:, 0])),
        "null_time_block_mean_accuracy": float(np.mean(null_block[:, 0])),
        "p_floor": 1.0 / (n_shuffles + 1),
        "block_capacity": block_permutation_capacity(y, onsets, block_s=block_s),
        "n_argmax_mismatch": oof["n_argmax_mismatch"],
    }
    return {"oof": oof, "stats": stats, "null_label_shuffle": null_free,
            "null_time_block": null_block}


def window_stats(y: np.ndarray, pred: np.ndarray, onsets: np.ndarray,
                 lo: float, hi: float) -> Dict:
    """Descriptive accuracy over events with onset in [lo, hi] (no test)."""
    m = (onsets >= lo) & (onsets <= hi)
    yy, pp = np.asarray(y)[m], np.asarray(pred)[m]
    classes, counts = np.unique(yy, return_counts=True)
    return {"t0_ephys": float(lo), "t1_ephys": float(hi), "n_events": int(m.sum()),
            "n_correct": int(np.sum(yy == pp)),
            "accuracy": float(np.mean(yy == pp)) if m.any() else float("nan"),
            "majority_rate_in_window": majority_class_baseline(yy) if m.any() else float("nan"),
            "n_per_class": {str(c): int(n) for c, n in zip(classes, counts)}}


# --------------------------------------------------------------------------
# run on the share
# --------------------------------------------------------------------------
def load_session() -> Dict:
    """Holdout check, then the standard load path; returns spikes, onsets and labels."""
    from analysis.event_decoding.decode_opponent_identity import DEFAULT_QUALITY_THRESHOLDS
    from database.lab_notebook import LabNotebook

    # 1. holdout, before any data is read
    status = LabNotebook().assert_not_held_out(SESSION, ANIMAL)
    print(f"holdout check passed: {status.summary() if hasattr(status, 'summary') else status}",
          flush=True)

    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.kilosort_data_import import load_kilosort_data
    from video.behavioral_events import load_behavioral_events

    # 2. data
    dsm = DataStorageManager(ANIMAL, SESSION)
    ks_path = dsm.get_kilosort_path()
    ks = load_kilosort_data(ks_path)
    files = dsm.get_behavioral_event_files()
    if len(files) != 1 or Path(files[0]).name != EVENT_FILE_NAME:
        raise SystemExit(f"expected exactly one {EVENT_FILE_NAME}, got {files}")
    ev = load_behavioral_events(files, session_id=dsm.session_id)
    n_rows = int(len(ev.events_data))
    if n_rows != EXPECTED_EVENT_ROWS:
        print(f"!!! WARNING: event file has {n_rows} rows, expected {EXPECTED_EVENT_ROWS} "
              "(HZ-DATA-007)", flush=True)
    sync = DataSyncManager(dsm, dio_channel=1)
    ev.synchronize_with_ephys(sync, create_new_columns=True)

    # 3. quality cells and labels (the --use_quality_cells path)
    thr = dict(DEFAULT_QUALITY_THRESHOLDS)
    cluster_ids, spikes = ks.get_filtered_cells_spike_times(**thr)
    qlo, qhi = (float(v) for v in ks.quality_ephys_window(**thr))
    on, _, labels = ev.extract_opponent_labels(animal_of_interest=ANIMAL, behavior_type=BEHAVIOR,
                                               min_events_per_class=MIN_EVENTS,
                                               ephys_time_range=(qlo, qhi))
    on = np.asarray(on, float)
    labels = np.asarray(labels).astype(str)
    order = np.argsort(on, kind="stable")
    on, labels = on[order], labels[order]
    inside = (on + FEATURE_WINDOW[0] >= qlo) & (on + FEATURE_WINDOW[1] <= qhi)
    n_dropped = int((~inside).sum())
    on, labels = on[inside], labels[inside]
    cls, cnt = np.unique(labels, return_counts=True)
    if np.any(cnt < MIN_EVENTS):
        print(f"!!! after dropping {n_dropped} events at the window edge, a partner has fewer "
              f"than {MIN_EVENTS} events: {dict(zip(cls, cnt))} (not re-selected)", flush=True)
    print(f"{len(cluster_ids)} quality units, quality window [{qlo:.1f}, {qhi:.1f}] s; "
          f"{on.size} {BEHAVIOR} events ({n_dropped} dropped at the window edge): "
          f"{dict(zip(cls.tolist(), cnt.tolist()))}", flush=True)
    return {"ks_path": ks_path, "files": files, "n_rows": n_rows, "sync": sync, "thr": thr,
            "cluster_ids": cluster_ids, "spikes": spikes, "qlo": qlo, "qhi": qhi,
            "on": on, "labels": labels, "n_dropped": n_dropped}


def run(n_shuffles: int = N_SHUFFLES, out_dir: Path = OUT, n_jobs: int = -1) -> Dict:
    L = load_session()
    ks_path, files, n_rows, sync, thr = L["ks_path"], L["files"], L["n_rows"], L["sync"], L["thr"]
    cluster_ids, spikes, qlo, qhi = L["cluster_ids"], L["spikes"], L["qlo"], L["qhi"]
    on, labels, n_dropped = L["on"], L["labels"], L["n_dropped"]

    # 4. features, folds, OOF, nulls
    X = event_features(spikes, on)
    print(f"features {X.shape}; running OOF + 2 x {n_shuffles} shuffles ...", flush=True)
    res = decode(X, labels, on, n_shuffles=n_shuffles, n_jobs=n_jobs)
    st = res["stats"]

    # 5. video window (descriptive)
    day = pd.Timestamp(SESSION[:8]).strftime("%Y-%m-%d")
    wall_unix = np.array([pd.Timestamp(f"{day} {hm}", tz=TZ).timestamp() for hm in VIDEO_WALL])
    w0, w1 = (float(v) for v in sync.convert_behavior_to_ephys(wall_unix))
    win = window_stats(labels, res["oof"]["pred"], on, w0, w1)
    on_unix = np.asarray(sync.convert_ephys_to_behavior(on), float)

    # 6-7. outputs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"animal": ANIMAL, "session": SESSION, "behavior_type": BEHAVIOR,
              "min_events_per_class": MIN_EVENTS, "feature_window_s": list(FEATURE_WINDOW),
              "bin_s": BIN, "bin_starts_s": BIN_STARTS.tolist(), "n_features_per_cell": 3,
              "model": "Pipeline(StandardScaler, LDA(solver='lsqr', shrinkage='auto'))",
              "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={CV_SEED}),"
                    " split once on the true labels and reused for every shuffle",
              "n_shuffles": n_shuffles, "block_s": BLOCK_S, "null_seed": NULL_SEED,
              "quality_thresholds": thr, "video_wall": list(VIDEO_WALL), "tz": TZ}
    summary = {
        "parameters": params,
        "event_file": str(files[0]), "event_file_rows": n_rows,
        "kilosort_path": str(ks_path),
        "n_cells": int(len(cluster_ids)),
        "quality_ephys_window": [qlo, qhi],
        "n_events_dropped_at_window_edge": n_dropped,
        "classes": [str(c) for c in res["oof"]["classes"]],
        **st,
        "video_window": win,
    }
    pkl = {"summary": summary, "cluster_ids": list(cluster_ids),
           "event_t_ephys": on, "event_t_unix": on_unix, "y_true": labels,
           "y_pred": res["oof"]["pred"], "proba": res["oof"]["proba"],
           "classes": res["oof"]["classes"], "fold": res["oof"]["fold"],
           "train_idx": res["oof"]["train_idx"], "test_idx": res["oof"]["test_idx"],
           "null_label_shuffle": res["null_label_shuffle"],
           "null_time_block": res["null_time_block"]}
    pkl_path = out_dir / f"oof_rat{ANIMAL}_{SESSION}.pkl"
    with open(pkl_path, "wb") as fh:
        pickle.dump(pkl, fh)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 8. report
    print_report(summary)
    print(f"wrote {pkl_path}\nwrote {out_dir / 'summary.json'}", flush=True)
    return summary


def print_report(s: Dict) -> None:
    w = s["video_window"]
    print("\n================ partner decoder: rat631, 20251216_094334 ================")
    print(f"event file: {Path(s['event_file']).name} ({s['event_file_rows']} rows); "
          f"{s['n_cells']} quality units; {s['n_events']} EC events {s['n_per_class']}")
    print(f"whole block, out-of-fold: accuracy {s['accuracy']:.3f} ({s['n_correct']}/{s['n_events']})"
          f"  vs majority-class baseline {s['majority_class_baseline']:.3f} "
          f"({s['majority_class']});  1/n = {s['chance_1_over_n']:.3f}")
    print(f"  balanced accuracy {s['balanced_accuracy']:.3f}")
    print(f"  label-shuffle p = {s['p_label_shuffle']:.4f}   time-block (15 min) p = "
          f"{s['p_time_block']:.4f}   (n = {s['n_shuffles']}, floor {s['p_floor']:.4f})")
    print(f"  balanced-accuracy p: label {s['p_label_shuffle_balanced']:.4f}, "
          f"block {s['p_time_block_balanced']:.4f}")
    bc = s["block_capacity"]
    print(f"  block capacity: {bc['n_mixed_blocks']}/{bc['n_blocks']} mixed blocks, "
          f"{bc['frac_events_in_mixed_blocks']:.0%} of events exchangeable")
    print(f"09:55-10:50 (descriptive): accuracy {w['accuracy']:.3f} "
          f"({w['n_correct']}/{w['n_events']}), majority rate in window "
          f"{w['majority_rate_in_window']:.3f}, {w['n_per_class']}")
    ok = s["accuracy"] > s["majority_class_baseline"] and s["p_time_block"] < 0.05
    print("STOP CONDITION:", "not triggered" if ok else
          "TRIGGERED (accuracy <= majority baseline or time-block p >= 0.05)")
    print("==========================================================================\n", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-shuffles", type=int, default=N_SHUFFLES)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    run(a.n_shuffles, a.out, a.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
