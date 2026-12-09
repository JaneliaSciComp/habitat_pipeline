"""Cohort 9, top-2 opponents: can headstage movement alone decode the opponent as well as spikes?

    python scripts/imu_baseline/run_cohort9_top2.py                 # run, log, plot
    python scripts/imu_baseline/run_cohort9_top2.py --n_shuffles 50 --no_log   # smoke
    python scripts/imu_baseline/run_cohort9_top2.py --plot_only

Request (Misha, 2026-12-04): run opponent decoding on the cohort-9 sessions for the top
2 opponents and check whether the IMU decodes better than the neural data.

Recordings: every cohort-9 animal-recording that has scored events, a sync, loadable
spikes and a live IMU.
- Merge day ``20260929_095542``: rats 4678, 4679, 5675. Config ``cohort9_paths.json``,
  Greyware sync. Events are EC only, the published top-2 scheme of
  ``plot_all_sessions_accuracy.py``. The afternoon and evening blocks carry no scored
  events, since the scoring covers 10:00-11:29 EDT.
- Meet-and-greet ``20261022_155923``: rat 4679. It is loaded by
  ``analysis.meet_and_greet``, with SN and EC pooled (Misha, 2026-12-03).

On one event set per recording, chosen by the scheme above with the top 2 opponents and
min 5 events per class, three decoders run:
1. **IMU only** (``analysis.event_decoding._imu_baseline``): |accel|, |gyro| and VeDBA in
   0.5 s bins over -1..2 s, 18 features, LDA, 5-fold CV. Declared test.
2. **Neural population**: all quality cells, spike counts over the whole -1..2 s window,
   shrinkage LDA. This is ``run_time_resolved_population_decode`` with a single 3 s bin.
   Declared test.
3. **Neural per cell** (the published scheme, 0.5 s bins). Descriptive only: the mean and
   best cell, and the fraction of cells at or above the IMU accuracy.

All three use the same seeded, shuffled stratified folds on the same labels. Each test's
null is a free label shuffle (the add-one p-value), so p says "better than chance", and
BH runs over the declared family of 8 tests (4 recordings x 2 decoders). Whether IMU is
*better than* neural has no test here. It is read off the paired fold accuracies and
reported as descriptive. The free shuffle does not control for slow drift: in the
meet-and-greet each opponent occupies its own 15-min blocks, and on merge day partners
are confounded with time in session.

**Rescoring (2026-12-08).** The merge-day scoring was replaced (409 -> 944 rows, now
10:04-13:27 EDT), which changes every merge-day event set. The family was re-declared
under a new name and run again in full, the meet-and-greet included. The first family
(21, 2026-12-04, on the 409-row file) is marked superseded in the notebook rather than
overwritten (Misha, 2026-12-08). Its outputs were moved to ``superseded_20261208/``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402

MODULE = "ephys.decode_opponent_identity"
DECLARED_BY = "Misha Proskurin (request 2026-12-04; entered by Claude)"
FAMILY_NAME = ("IMU-only v neural population, top-2 opponent decoding, cohort 9 "
               "(2026-12-08, rescored merge-day events)")
#: (family id, reason) this family replaces; marked superseded when this one is declared.
SUPERSEDES = (21, "merge-day scoring replaced 2026-12-08 (20260929_behavior_event_df.csv "
                  "409 -> 944 rows, md5 d0fb5b60); every merge-day event set changed, so the "
                  "family was re-declared and rerun in full (Misha, 2026-12-08)")
COHORT9_CONFIG = "config/cohort9_paths.json"
WINDOW = (-1.0, 2.0)
BIN = 0.5
CV_FOLDS = 5
MIN_EVENTS = 5
SEED = 0
IMU_FEATURES = ("accel_mag", "gyro_mag", "vedba")
RECORDINGS = [
    {"kind": "merge", "animal": "4678", "session": "20260929_095542", "behavior": ("EC",)},
    {"kind": "merge", "animal": "4679", "session": "20260929_095542", "behavior": ("EC",)},
    {"kind": "merge", "animal": "5675", "session": "20260929_095542", "behavior": ("EC",)},
    {"kind": "meet", "animal": "4679", "session": "20261022_155923", "behavior": ("SN", "EC")},
]
OUT = results_dir("imu_baseline")
FIG_DIR = OUT                      # figures sit beside the results (moved by Misha, 2026-12-09)


def _key(rec, decoder):
    return f"rat{rec['animal']}|{rec['session']}|top2|{decoder}"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------------------
# Loading: one event set + spikes + IMU per recording
# ---------------------------------------------------------------------------

def load_merge_day(rec):
    """Published top-2 EC selection via the wrapper (per-cell decode included)."""
    from analysis.event_decoding.decode_opponent_identity import decode_opponent_identity_population
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.imu_import import load_imu_for_session
    from ingestion.kilosort_data_import import DEFAULT_QUALITY_THRESHOLDS, load_kilosort_data
    from video.behavioral_events import load_behavioral_events

    LabNotebook().assert_not_held_out(rec["session"], rec["animal"], purpose="exploratory",
                                      multi_animal=False, cohort="cohort9")
    dsm = DataStorageManager(rec["animal"], rec["session"], config_path=COHORT9_CONFIG)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    events = load_behavioral_events(dsm.get_behavioral_event_files(), session_id=dsm.session_id)
    n_event_rows = int(len(events.events_data))
    sync = DataSyncManager(dsm, dio_channel=1)
    if not events.synchronize_with_ephys(sync, create_new_columns=True):
        raise RuntimeError("could not synchronize events")
    imu = load_imu_for_session(dsm)

    res = decode_opponent_identity_population(
        ks_data=ks, behavior_data=events, animal_of_interest=rec["animal"],
        behavior_type=list(rec["behavior"]), use_quality_cells=True, alignment="start",
        time_window=WINDOW, time_bin_size=BIN, cv_folds=CV_FOLDS,
        min_events_per_class=MIN_EVENTS, max_opponents=2, n_shuffles=0, seed=SEED)
    if res["status"] != "success":
        raise RuntimeError(res.get("error"))
    cluster_ids, spike_times_list = ks.get_filtered_cells_spike_times(**DEFAULT_QUALITY_THRESHOLDS)
    if list(cluster_ids) != list(res["cell_results"].keys()):
        raise RuntimeError("cell selection disagrees with the decoder's")
    fp = fingerprint_session(dsm)
    return {
        "event_times": np.asarray(res["event_times"]), "labels": np.asarray(res["labels"]),
        "cluster_ids": list(cluster_ids), "spike_times_list": list(spike_times_list),
        "cell_results": res["cell_results"], "imu": imu, "fingerprint": fp,
        "n_event_rows": n_event_rows,
        "events_file": [str(p) for p in dsm.get_behavioral_event_files()],
        "sync_method": dsm.sync_method,
    }


def load_meet(rec):
    """Meet-and-greet selection (SN+EC, top 2) via analysis.meet_and_greet; per-cell decode here."""
    from analysis.event_decoding._lda_decoding import run_population_per_cell_decode
    from analysis.meet_and_greet.meet_and_greet import load_meet_and_greet_session
    from database.dataset_fingerprint import fingerprint_session
    from ingestion.imu_import import load_imu_data

    s = load_meet_and_greet_session(animal_id=rec["animal"], recording_id=rec["session"],
                                    behavior_type=rec["behavior"], max_opponents=2,
                                    min_events_per_class=MIN_EVENTS, time_window=WINDOW,
                                    on_thin_visit="drop")
    if len(np.unique(s["labels"])) != 2:
        raise RuntimeError(f"expected 2 classes, got {s['class_counts']}")
    cell_results, _, _ = run_population_per_cell_decode(
        s["spike_times_list"], s["cluster_ids"], s["event_times"], s["labels"],
        time_window=WINDOW, time_bin_size=BIN, cv_folds=CV_FOLDS,
        min_events_per_class=MIN_EVENTS)
    analog = Path(s["paths"]["kilosort"]).parents[1] / f"{rec['session']}_merged.analog"
    imu = load_imu_data(analog)
    fp = fingerprint_session(kilosort_path=s["paths"]["kilosort"],
                             event_paths=[s["paths"]["events"], s["paths"]["sync"],
                                          s["paths"]["schedule"]])
    return {
        "event_times": np.asarray(s["event_times"]), "labels": np.asarray(s["labels"]),
        "cluster_ids": list(s["cluster_ids"]), "spike_times_list": list(s["spike_times_list"]),
        "cell_results": cell_results, "imu": imu, "fingerprint": fp,
        "n_event_rows": s["n_event_rows"], "events_file": [str(s["paths"]["events"])],
        "sync_method": "sync_results.pkl", "dropped_thin_visit": s.get("dropped_thin_visit"),
    }


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def run_recording(rec, n_shuffles):
    from analysis._common._stats_utils import empirical_p_value, majority_class_baseline
    from analysis.event_decoding._imu_baseline import imu_baseline_decode
    from analysis.event_decoding._lda_decoding import run_time_resolved_population_decode

    t0 = time.time()
    d = load_merge_day(rec) if rec["kind"] == "merge" else load_meet(rec)
    t, y = d["event_times"], d["labels"]
    classes, counts = np.unique(y, return_counts=True)
    print(f"rat{rec['animal']} {rec['session']}: {dict(zip(classes, counts))}, "
          f"{len(d['cluster_ids'])} quality cells, IMU {d['imu']}; loaded in "
          f"{time.time() - t0:.0f} s", flush=True)

    imu = imu_baseline_decode(d["imu"], t, y, WINDOW, BIN, cv_folds=CV_FOLDS,
                              features=IMU_FEATURES, n_shuffles=n_shuffles, seed=SEED)
    print(f"  IMU: {imu.get('accuracy_mean', np.nan):.3f} (bal "
          f"{imu.get('balanced_accuracy_mean', np.nan):.3f}), p {imu.get('p_value')}", flush=True)

    t1 = time.time()
    pop = run_time_resolved_population_decode(
        d["spike_times_list"], d["cluster_ids"], t, y, time_window=WINDOW,
        time_bin_size=WINDOW[1] - WINDOW[0], cv_folds=CV_FOLDS, n_shuffles=n_shuffles)
    pop_acc = float(pop["accuracy_by_bin"][0])
    pop_p = (empirical_p_value(pop_acc, pop["shuffle_null"][:, 0])
             if pop.get("shuffle_null") is not None else None)
    print(f"  neural population: {pop_acc:.3f}, p {pop_p} ({time.time() - t1:.0f} s)", flush=True)

    ok = [r for r in d["cell_results"].values() if r.get("status") == "success"]
    cell_acc = np.array([r["accuracy"] for r in ok])
    cell_bacc = np.array([r["balanced_accuracy"] for r in ok])
    per_cell = {
        "n_cells": len(d["cluster_ids"]), "n_decoded": len(ok),
        "accuracy_mean": float(np.mean(cell_acc)), "accuracy_max": float(np.max(cell_acc)),
        "balanced_accuracy_mean": float(np.mean(cell_bacc)),
        "balanced_accuracy_max": float(np.max(cell_bacc)),
        "frac_cells_accuracy_ge_imu": (float(np.mean(cell_acc >= imu["accuracy_mean"]))
                                       if imu.get("status") == "success" else None),
        "frac_cells_balanced_ge_imu": (float(np.mean(cell_bacc >= imu["balanced_accuracy_mean"]))
                                       if imu.get("status") == "success" else None),
    }
    return {
        "recording": rec, "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
        "n_events": int(len(y)), "baseline_accuracy": majority_class_baseline(y),
        "imu": imu,
        "population": {"accuracy": pop_acc, "p_value": pop_p,
                       "accuracy_sem": float(pop["accuracy_sem_by_bin"][0]),
                       "null_mean": (float(np.nanmean(pop["shuffle_null"][:, 0]))
                                     if pop.get("shuffle_null") is not None else None),
                       "n_cells": int(pop["n_cells"])},
        "per_cell": per_cell, "cell_accuracy": cell_acc, "cell_balanced_accuracy": cell_bacc,
        "imu_meta": {k: d["imu"].metadata[k] for k in ("n_gap_samples", "clip_fraction",
                                                       "imu_flags", "analog_dir")},
        "imu_window": d["imu"].window, "fingerprint": d["fingerprint"],
        "n_event_rows": d["n_event_rows"], "events_file": d["events_file"],
        "sync_method": d["sync_method"], "dropped_thin_visit": d.get("dropped_thin_visit"),
    }


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------

def log_recording(nb, fam, r, n_shuffles, figure_paths):
    rec = r["recording"]
    base = {"animal_of_interest": rec["animal"], "session_id": rec["session"],
            "behavior_type": list(rec["behavior"]), "max_opponents": 2,
            "min_events_per_class": MIN_EVENTS, "use_quality_cells": True,
            "time_window": list(WINDOW), "cv_folds": CV_FOLDS, "n_shuffles": n_shuffles,
            "null": "free label shuffle", "events_file": r["events_file"],
            "n_event_rows": r["n_event_rows"], "sync_method": r["sync_method"],
            "script": "scripts/imu_baseline/run_cohort9_top2.py"}
    common = {"class_counts": r["class_counts"], "n_events": r["n_events"],
              "baseline_accuracy": r["baseline_accuracy"], "per_cell": r["per_cell"]}
    imu = r["imu"]
    it_imu = nb.log_iteration(
        MODULE,
        _jsonable({**base, "decoder": "imu_only", "imu_features": list(IMU_FEATURES),
                   "time_bin_size": BIN, "imu_sample_rate_hz": 100.0}),
        _jsonable({**common, "status": imu["status"],
                   "accuracy_mean": imu.get("accuracy_mean"),
                   "balanced_accuracy": imu.get("balanced_accuracy_mean"),
                   "p_value": imu.get("p_value"),
                   "n_events_dropped_no_imu": imu.get("n_events_dropped_no_imu"),
                   "paired_with_neural": imu.get("paired_with_neural"),
                   "neural_population_accuracy": r["population"]["accuracy"],
                   "imu_qc": r["imu_meta"]}),
        animal_id=rec["animal"], session_id=rec["session"], test_family_id=fam, seed=SEED,
        figure_paths=figure_paths,
        dataset_fingerprint=r["fingerprint"][0], fingerprint_method=r["fingerprint"][1])
    nb.record_family_test(fam, _key(rec, "imu"), iteration_id=it_imu.id,
                          p_value=imu.get("p_value"),
                          status="run" if imu["status"] == "success" else "failed")
    pop = r["population"]
    it_pop = nb.log_iteration(
        MODULE,
        _jsonable({**base, "decoder": "neural_population_whole_window",
                   "time_bin_size": WINDOW[1] - WINDOW[0],
                   "classifier": "LDA(lsqr, shrinkage=auto)"}),
        _jsonable({**common, "status": "success", "accuracy_mean": pop["accuracy"],
                   "p_value": pop["p_value"], "population_null_mean": pop["null_mean"],
                   "n_cells": pop["n_cells"], "imu_accuracy": imu.get("accuracy_mean")}),
        animal_id=rec["animal"], session_id=rec["session"], test_family_id=fam,
        seed=None,  # the time-resolved decoder hardcodes default_rng(0) for its null
        figure_paths=figure_paths,
        dataset_fingerprint=r["fingerprint"][0], fingerprint_method=r["fingerprint"][1])
    nb.record_family_test(fam, _key(rec, "neural_population"), iteration_id=it_pop.id,
                          p_value=pop["p_value"])
    return it_imu.id, it_pop.id


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def cell_significance(r):
    """Per-cell FDR calls for this recording's cells, from the run that already made them.

    Nothing is recomputed here. The cached run is accepted only if its per-cell
    accuracies equal this run's, cell for cell, which pins down the events, labels
    and cells.
    - Merge day: the staged-permutation top-2 FDR of ``plot_all_sessions_accuracy.py
      --fdr``. Plain accuracy, 100 shuffles per cell, refined for p < .05, BH within
      the recording.
    - Meet-and-greet: notebook family 19 (``run_pairwise_topk.py``, pair 5675 v 5678).
      Balanced accuracy, 20000 shuffles, BH within the pair.

    Returns ``(significant bool array, source description)``.
    """
    import glob
    import pandas as pd

    rec, acc = r["recording"], np.asarray(r["cell_accuracy"])
    if rec["kind"] == "merge":
        pattern = str(REPO / ".gui_cache" / "all_sessions_accuracy" / "refined"
                      / f"rat{rec['animal']}_{rec['session']}_*.pkl")
        for f in sorted(glob.glob(pattern)):
            t = pd.read_pickle(f)
            if len(t) == len(acc) and np.allclose(t["accuracy"].to_numpy(), acc):
                return (t["significant"].to_numpy(bool),
                        f"staged permutation FDR (accuracy), {Path(f).name}")
        raise FileNotFoundError(f"no cached per-cell FDR matches rat{rec['animal']} {rec['session']}")
    pk = REPO / "results" / "meet_and_greet" / f"pairwise_top3_rat{rec['animal']}_{rec['session']}.pkl"
    with open(pk, "rb") as fh:
        pairs = pickle.load(fh)["pairs"]
    for pr in pairs:
        if sorted(pr["pair"]) == sorted(r["class_counts"]) and np.allclose(pr["accuracy"], acc):
            return np.asarray(pr["significant"], bool), f"family 19 (balanced accuracy), {pk.name}"
    raise FileNotFoundError(f"no cached per-cell FDR matches rat{rec['animal']} {rec['session']}")


def plot(results, path_stem, family_fdr=None, alpha=0.05, family_id=None):
    """Per-cell accuracies (significant cells in aqua) plus the IMU and population markers.

    A marker is filled when its declared test has q < ``alpha`` in ``family_fdr``
    (notebook family ``family_id``), and drawn as an open edge otherwise.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, ink2, grid, surface = "#191919", "#666666", "#e6e6e6", "#ffffff"
    c_imu, c_pop, c_cell, c_sig = "#f47230", "#257de0", "#9c9c9c", "#00b894"
    per_test = (family_fdr or {}).get("per_test", {})

    def q_of(rec, decoder):
        entry = per_test.get(_key(rec, decoder)) or {}
        return entry.get("q_value")

    def marker(ax, x, y, m, color, size, q):
        filled = q is not None and q < alpha
        ax.scatter([x], [y], marker=m, s=size, zorder=5,
                   facecolors=color if filled else surface, edgecolors=color,
                   linewidths=1.4)
        tag = f"{y:.2f}" + (f"  q={q:.3f}" if q is not None and q >= 0.001 else
                            "  q<.001" if q is not None else "")
        ax.annotate(tag, (x, y), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=6, color=ink2)

    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=200)
    rng = np.random.default_rng(0)
    labels, sources = [], []
    for i, r in enumerate(results):
        rec = r["recording"]
        acc = np.asarray(r["cell_accuracy"])
        sig, src = cell_significance(r)
        sources.append(src)
        x = i + rng.uniform(-0.18, 0.18, len(acc))
        ax.scatter(x[~sig], acc[~sig], s=4, color=c_cell, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter(x[sig], acc[sig], s=7, color=c_sig, alpha=0.9, linewidths=0, zorder=3)
        ax.hlines(r["baseline_accuracy"], i - 0.32, i + 0.32, color=ink2, ls=(0, (3, 2)),
                  lw=1.2, zorder=3)
        marker(ax, i + 0.30, r["population"]["accuracy"], "o", c_pop, 55,
               q_of(rec, "neural_population"))
        if r["imu"].get("status") == "success":
            marker(ax, i + 0.30, r["imu"]["accuracy_mean"], "D", c_imu, 45, q_of(rec, "imu"))
        cc = " v ".join(f"{k.removeprefix('rat')} ({n})" for k, n in r["class_counts"].items())
        tag = "merge day" if rec["kind"] == "merge" else "meet-and-greet"
        labels.append(f"rat{rec['animal']} {tag}\n{cc}\n{int(sig.sum())}/{len(sig)} cells q<{alpha:g}")
    ax.set_xticks(range(len(results)), labels, fontsize=6.3, color=ink2)
    ax.set_xlim(-0.6, len(results) - 0.25)
    ax.set_ylim(0.2, 1.02)
    ax.set_ylabel("CV accuracy (5-fold)", fontsize=7.5, color=ink2)
    ax.tick_params(axis="y", labelsize=7, colors=ink2)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=grid, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.set_title("Top-2 opponent decoding, cohort 9: IMU only v neural", fontsize=8.5,
                 color=ink, loc="left")
    handles = [
        Line2D([], [], ls="", marker="o", ms=3, color=c_cell, alpha=0.6, label="single cell"),
        Line2D([], [], ls="", marker="o", ms=3.5, color=c_sig, label="single cell, FDR q<.05"),
        Line2D([], [], color=ink2, ls=(0, (3, 2)), lw=1.2, label="majority-class baseline"),
        Line2D([], [], ls="", marker="o", ms=6, mfc=c_pop, mec=c_pop, label="neural population"),
        Line2D([], [], ls="", marker="D", ms=5, mfc=c_imu, mec=c_imu,
               label="IMU only (|a|, |ω|, VeDBA)"),
        Line2D([], [], ls="", marker="o", ms=6, mfc=surface, mec=ink2,
               label="open marker: q ≥ .05" + (f" (family {family_id})" if family_id else "")),
    ]
    ax.legend(handles=handles, fontsize=6.2, frameon=False, loc="upper left", ncol=3,
              labelcolor=ink2)
    fig.text(0.01, 0.005,
             "Cells: merge day = staged permutation FDR on accuracy; meet-and-greet = family 19, "
             "20000 shuffles on balanced accuracy. Population/IMU: 1000 label shuffles, BH over 8 tests.",
             fontsize=5.3, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)
    print("cell significance sources:", *sources, sep="\n  ")
    return [f"{path_stem}.png", f"{path_stem}.pdf"]


# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--n_shuffles", type=int, default=1000)
    p.add_argument("--no_log", action="store_true")
    p.add_argument("--plot_only", action="store_true")
    args = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pkl = OUT / f"cohort9_top2_imu_v_neural_s{args.n_shuffles}.pkl"
    stem = str(FIG_DIR / f"cohort9_top2_imu_v_neural_s{args.n_shuffles}")
    if args.plot_only:
        with open(pkl, "rb") as fh:
            payload = pickle.load(fh)
        print(plot(payload["results"], stem, payload.get("family_fdr"),
                   family_id=payload.get("family_id")))
        return 0

    nb = fam = None
    keys = [_key(rec, dec) for rec in RECORDINGS for dec in ("imu", "neural_population")]
    if not args.no_log:
        from analysis._common._stats_utils import fdr_resolution
        from database.lab_notebook import LabNotebook
        nb = LabNotebook()
        fam = nb.get_or_create_test_family(
            FAMILY_NAME, notes="One test per recording and decoder: IMU-only LDA and "
                               "whole-window neural population LDA, each v a free label "
                               "shuffle. Top-2 class subset is pre-specified (published "
                               "scheme, HZ-STAT-013). IMU-better-than-neural is descriptive.").id
        if nb.family_denominator(fam)["n_declared"] == 0:
            nb.declare_family_tests(fam, keys, declared_by=DECLARED_BY)
            print(f"declared family {fam}: {len(keys)} tests", flush=True)
        if SUPERSEDES is not None:
            from database.lab_notebook import TestFamily
            old_id, why = SUPERSEDES
            with nb.get_db_session() as db:
                done = db.get(TestFamily, old_id).superseded_by_id is not None
            if not done:
                nb.supersede_family(old_id, fam, reason=why, actor=DECLARED_BY)
                print(f"family {old_id} marked superseded by {fam}", flush=True)
        m = nb.family_denominator(fam)["n_tests_for_correction"]
        res = fdr_resolution(n_tests=m, n_shuffles=args.n_shuffles, alpha=0.05)
        print(f"family {fam}: m={m}, resolution {res}", flush=True)
        if not res["resolvable"]:
            raise SystemExit("permutation budget cannot resolve this family; raise --n_shuffles")

    results, iterations = [], {}
    for rec in RECORDINGS:
        try:
            r = run_recording(rec, args.n_shuffles)
        except Exception as e:  # noqa: BLE001 - one failed recording must not lose the rest
            print(f"FAILED rat{rec['animal']} {rec['session']}: {type(e).__name__}: {e}", flush=True)
            if nb is not None:
                for dec in ("imu", "neural_population"):
                    nb.record_family_test(fam, _key(rec, dec), status="failed",
                                          notes=f"{type(e).__name__}: {e}")
            continue
        results.append(r)
        if nb is not None:
            iterations[_key(rec, "")] = log_recording(nb, fam, r, args.n_shuffles, [f"{stem}.png"])

    payload = {"results": results, "family_id": fam, "iterations": iterations,
               "n_shuffles": args.n_shuffles,
               "family_fdr": nb.family_fdr(fam) if nb is not None else None}
    with open(pkl, "wb") as fh:
        pickle.dump(payload, fh)
    slim = {k: v for k, v in payload.items() if k != "results"}
    slim["results"] = [{k: v for k, v in r.items()
                        if k not in ("cell_accuracy", "cell_balanced_accuracy")}
                       for r in results]
    for r in slim["results"]:
        r["imu"] = {k: v for k, v in r["imu"].items() if k != "fold_accuracies"}
    (OUT / f"cohort9_top2_imu_v_neural_s{args.n_shuffles}_summary.json").write_text(
        json.dumps(_jsonable(slim), indent=1, default=str))
    figs = plot(results, stem, payload["family_fdr"], family_id=fam) if results else []
    print("figures:", figs)
    if nb is not None:
        print(json.dumps(_jsonable(payload["family_fdr"]), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
