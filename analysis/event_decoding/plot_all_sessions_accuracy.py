#!/usr/bin/env python3
"""
Per-cell opponent-identity decoding accuracy for every animal-recording with
annotated encounters, one histogram per animal/recording.

The decoder is the published one, ``decode_opponent_identity_population``:
per-cell LDA, quality cells, ``EC`` (encounter) events aligned to onset, window
(-1, 2) s in 0.5 s bins, ``StratifiedKFold(5, shuffle=True, random_state=42)``,
top 2 opponents by surviving event count, >= 5 events per opponent. No
permutations are run: this is a description of the per-cell distributions,
not a significance test.

**Event source per date** (``--source auto``, the default):

* the date's canonical scored file (``<date>_behavior_event_df.csv``) when the
  resolver finds one -- cohort 7 ``20251216`` and cohort 9 ``20260929``;
* otherwise FERAL's automatic events (``results/feral_import/
  feral_dyadic_events.csv``) restricted to ``support == 'reciprocal'``.

``--source feral`` uses FERAL reciprocal events on every cohort-7 date
(including 20251216); ``--source manual`` uses scored files only.

**Holdout:** every target goes through ``LabNotebook.assert_not_held_out``
before any data is read. Reserved days (cohort 7 Dec 12/15/19/22 as of
2026-11-30) are skipped and listed, never decoded.

**rat613 is excluded by default** (decision 2026-11-30; its units look like
noise). ``--exclude`` with no names brings it back.

**Per-cell significance** (``--n_shuffles N``): a label-permutation p-value per
cell, computed from each cached decode's own events and labels (no event
reload, no re-sync; Kilosort from its pkl), identical to the decoder's own
``n_shuffles`` path (``seed=0``, ``null_mode='per_cell'``). The test scores
plain accuracy. Cells with p < ``--p_threshold`` are stacked in red at the
base of each bar. The p-values are **uncorrected**: about 5% of cells pass by
chance alone, and at 100 shuffles no cell can survive BH-FDR across ~150-370
cells (``fdr_resolution``). Outputs then carry a ``_shuf<N>`` suffix.

**Group decoding** (``--labels group``): own vs other housing group instead of
the top-2 partners, only on recordings from the merge day on (cohort 7
20251216, cohort 9 20260929), when both groups share the arena. Group
membership is ``GROUPS`` (from the scored files' ``group_id_*`` columns). Every
partner is pooled, and a class needs at least ``--min_events_per_class``
events. The decoder's own ``label_mode='group'`` is not used (see
``GroupLabelEvents``). Outputs are named ``ec_group_*``. Classes are usually
imbalanced, so read plain accuracy against the majority-class line.

**FDR-corrected significance** (``--fdr``, needs ``--n_shuffles``): a staged
permutation refinement per animal/recording, through
``refine_permutation_fdr.refine``. Cells with p < ``--screen_p`` at the first
``--n_shuffles`` get 1,000 fresh shuffles. The cells that can still pass BH in
the best case (Clopper-Pearson lower bound <= C * alpha / m) then get
``fdr_resolution(m)['recommended_n_shuffles']`` (about 20 m) shuffles, enough
for a lone cell to reach q < alpha. Each stage draws fresh permutations, and a
cell's p comes from the last stage it reached. BH is applied separately per
animal/recording, over all m tested cells, including those dropped at the
screen. Red then marks q < ``--fdr_alpha``, and outputs carry ``_fdr``. The
checkpoints sit under ``<cache_dir>/refined/``.

Outputs in ``--out_dir`` (default ``results/event_decoding/all_sessions``):

* ``<cohort>_ec_top2_<metric>_grid.png/.pdf`` -- one panel per
  animal/recording (rows = recordings, columns = animals);
* ``per_group/ec_top2_<animal>_<recording>.png`` -- accuracy (against the
  majority-class rate) beside balanced accuracy (against 1/2);
* ``ec_top2_summary.csv`` -- one row per group, including the failures.

Plain accuracy must be read against each group's majority-class rate, not 0.5
(CLAUDE.md); balanced accuracy's chance genuinely is 0.5. Both lines are drawn.
The cohort-7 Dec-16 identity result failed time-in-session controls
(15-min block shuffle, contiguous folds), and these folds are the shuffled
published ones, so a right-shifted distribution here is not evidence of
identity coding by itself.

Example
-------
::

    python analysis/event_decoding/plot_all_sessions_accuracy.py --jobs 6
    python analysis/event_decoding/plot_all_sessions_accuracy.py --cohorts cohort7 \\
        --n_shuffles 100 --jobs 8
"""

from __future__ import annotations

import argparse
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.event_decoding import plot_decoding_accuracy_violins as violins  # noqa: E402

FERAL_EVENTS = REPO_ROOT / "results" / "feral_import" / "feral_dyadic_events.csv"
SESSION_INDEX = REPO_ROOT / ".gui_cache" / "session_browser" / "index_cohort7.pkl"

#: Cohort 9: the only recording with both timestamps.dat and scored events.
COHORT9_TARGETS = [("rat4678", "20260929_095542"), ("rat4679", "20260929_095542"),
                   ("rat5675", "20260929_095542")]
COHORT9_CONFIG = "config/cohort9_paths.json"

#: Excluded by Misha's decision (2026-11-30): 94% of rat613's quality cells have
#: Fano ~ 1 and CV ISI ~ 1 on every recording, i.e. they look like noise.
#: Pass ``--exclude`` with no names to include it again.
EXCLUDED_ANIMALS = ("rat613",)

#: Housing groups before the merge, read from the scored files' ``group_id_initiator`` /
#: ``group_id_victim`` columns (cohort 7 20251216, cohort 9 20260929; they agree with
#: ``scripts/paper/make_figure.py`` GROUP_A/B). Cohort 7 rats 621 and 633 were removed
#: before the merge.
GROUPS = {
    "cohort7": {**{f"rat{n}": "A" for n in (613, 615, 616, 617, 620, 621)},
                **{f"rat{n}": "B" for n in (629, 630, 631, 633, 634, 635)}},
    "cohort9": {**{f"rat{n}": "A" for n in (5673, 5675, 5678, 5679, 5680, 5682)},
                **{f"rat{n}": "B" for n in (4672, 4673, 4676, 4677, 4678, 4679)}},
}
#: First day the two groups share the arena (door opened).
MERGE_DAY = {"cohort7": "20251216", "cohort9": "20260929"}
OWN, OTHER = "own group", "other group"

BAR_COLOR = "#2a78d6"
SIG_COLOR = "#d1352b"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8980"
BASELINE_COLOR = INK_SECONDARY
BINS = np.linspace(0.0, 1.0, 41)
METRICS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy"}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def cohort7_targets() -> List[Tuple[str, str]]:
    """Loadable cohort-7 animal-recordings with quality cells (session index)."""
    with open(SESSION_INDEX, "rb") as fh:
        idx = pickle.load(fh)
    out = []
    for rec, det in idx["details"].items():
        for a in det.get("animals") or []:
            if a.get("loadable") and (a.get("n_quality_cells") or 0) > 0:
                out.append((a["animal"], rec))
    return sorted(out, key=lambda x: (x[1], x[0]))


def _cohort_of(config_path: Optional[str]) -> str:
    return "cohort9" if config_path == COHORT9_CONFIG else "cohort7"


def split_held_out(targets: List[Tuple[str, str, Optional[str]]]):
    """(allowed, held_out) by the lab-notebook registry; nothing is read first."""
    from database.lab_notebook import HoldoutViolation, LabNotebook

    nb = LabNotebook()
    allowed, held = [], []
    for animal, rec, cfg in targets:
        try:
            nb.assert_not_held_out(rec, animal.replace("rat", ""), purpose="exploratory",
                                   multi_animal=False)
            allowed.append((animal, rec, cfg))
        except HoldoutViolation as exc:
            held.append((animal, rec, str(exc).splitlines()[0][:120]))
    return allowed, held


# ---------------------------------------------------------------------------
# One group (runs in a worker process)
# ---------------------------------------------------------------------------

def _load_events(dm, source: str):
    """Return (BehavioralEventsData, label) for this recording's date."""
    from ingestion.feral_import import load_feral_events
    from video.behavioral_events import load_behavioral_events

    scored = dm.get_behavioral_event_files() if source in ("auto", "manual") else []
    if scored:
        return (load_behavioral_events(scored, session_id=dm.session_id),
                f"scored ({Path(scored[0]).name})")
    if source == "manual":
        raise ValueError("no scored event file for this date")
    return (load_feral_events(FERAL_EVENTS, date=dm.session_id[:8],
                              min_support="reciprocal", session_id=dm.session_id),
            "FERAL reciprocal")


class GroupLabelEvents:
    """Events whose ``extract_opponent_labels`` returns own vs other group.

    Passed to ``decode_opponent_identity_population`` (``label_mode='opponent'``,
    no ``max_opponents``) in place of the events object, so every later step
    (ephys-range filtering, the per-class minimum, the decode itself) runs
    unchanged on the group labels. ``label_mode='group'`` is not used, because it
    splits by numeric ID over whichever rats the focal animal met that day, and
    that is not the housing group (rat631's cage-mates 629 and 630 land in the
    "other" half whenever part of group A is missing).
    """

    def __init__(self, events, groups: Dict[str, str]):
        self._events = events
        self._groups = groups
        self.composition: Dict[str, Dict[str, int]] = {}
        self.n_unknown = 0

    def extract_opponent_labels(self, animal_of_interest, behavior_type=None,
                                min_events_per_class: int = 5, ephys_time_range=None):
        from video.behavioral_events import canonical_rat_id

        start, end, opp = self._events.extract_opponent_labels(
            animal_of_interest, behavior_type, 1, ephys_time_range=ephys_time_range)
        empty = (np.array([]), np.array([]), np.array([]))
        focal = self._groups.get(canonical_rat_id(animal_of_interest))
        if focal is None:
            raise ValueError(f"focal {animal_of_interest!r} is in no housing group")
        if len(opp) == 0:
            return empty
        grp = np.array([self._groups.get(str(o)) for o in opp], dtype=object)
        known = np.array([g is not None for g in grp], dtype=bool)
        self.n_unknown = int(np.sum(~known))
        start, end, opp, grp = start[known], end[known], np.asarray(opp)[known], grp[known]
        labels = np.where(grp == focal, OWN, OTHER)
        self.composition = {lab: dict(zip(*np.unique(opp[labels == lab], return_counts=True)))
                            for lab in (OWN, OTHER)}
        n_own, n_other = int(np.sum(labels == OWN)), int(np.sum(labels == OTHER))
        if min(n_own, n_other) < min_events_per_class:
            # Raised (not an empty return) so the reason survives into the summary.
            raise ValueError(f"Fewer than 2 classes with >= {min_events_per_class} events: "
                             f"{OWN} {n_own}, {OTHER} {n_other}")
        return start, end, labels


def run_one(animal: str, rec: str, config_path: Optional[str], params: Dict,
            cache_dir: str, force: bool) -> Dict:
    cache_file = Path(cache_dir) / violins._cache_key(animal, rec, params)
    if cache_file.exists() and not force:
        return violins._load_result_pickle(cache_file)
    try:
        from analysis.event_decoding.decode_opponent_identity import (
            decode_opponent_identity_population)
        from ingestion.data_paths import DataStorageManager
        from ingestion.ephys_sync import DataSyncManager
        from ingestion.kilosort_data_import import load_kilosort_data

        dm = DataStorageManager(animal.replace("rat", ""), rec, config_path=config_path)
        behavior, source_label = _load_events(dm, params["source"])
        ks = load_kilosort_data(dm.get_kilosort_path())
        sync = DataSyncManager(dm, dio_channel=1)
        behavior.synchronize_with_ephys(sync, create_new_columns=True)
        by_group = params.get("labels") == "group"
        if by_group:
            behavior = GroupLabelEvents(behavior, GROUPS[_cohort_of(config_path)])
        res = decode_opponent_identity_population(
            ks_data=ks, behavior_data=behavior, animal_of_interest=animal.replace("rat", ""),
            behavior_type="EC", use_quality_cells=True, alignment="start",
            time_window=tuple(params["time_window"]), time_bin_size=params["time_bin_size"],
            cv_folds=params["cv_folds"], min_events_per_class=params["min_events_per_class"],
            max_opponents=params["max_opponents"], n_shuffles=0, seed=0)
        res["_group"] = {"animal_id": animal, "session_id": rec, "recording_id": dm.recording_id,
                         "config_path": config_path, "event_source": source_label}
        if by_group:
            # Counted before the ephys-range filter, so they can exceed the decoded n.
            res["_group"]["composition"] = {
                k: {str(o): int(n) for o, n in v.items()}
                for k, v in behavior.composition.items()}
            res["_group"]["n_unknown_partner"] = behavior.n_unknown
    except Exception as exc:  # noqa: BLE001 - one recording must not stop the rest
        res = {"status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
    res.setdefault("_group", {"animal_id": animal, "session_id": rec,
                              "config_path": config_path})
    # Deterministic outcomes (success, or "not enough events") are cached;
    # load errors are retried next run.
    err = str(res.get("error", ""))
    if res.get("status") == "success" or "event" in err.lower() or "classes" in err.lower():
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "wb") as fh:
            pickle.dump(res, fh)
    return res


def add_significance(res: Dict, params: Dict, n_shuffles: int, cache_dir: str,
                     force: bool) -> Dict:
    """Per-cell label-permutation p-values for a cached decode, cached on their own.

    Reuses the decode's own selected events (``event_times`` on the ephys
    clock, ``labels``) and its successful cells, so no events are reloaded
    and nothing is re-synchronised; only the Kilosort data is read (from its
    ``kilosort_processed_*.pkl``). The call is the one
    ``decode_opponent_identity_population`` makes with ``n_shuffles > 0``
    (same cells, events, folds, ``seed=0``, ``null_mode='per_cell'``), so the
    p-values equal a fresh run's. The test scores plain accuracy.
    """
    g = res["_group"]
    cache_file = Path(cache_dir) / violins._cache_key(
        g["animal_id"], g["session_id"], {**params, "n_shuffles": n_shuffles,
                                          "null_mode": "per_cell", "seed": 0})
    if cache_file.exists() and not force:
        sig = violins._load_result_pickle(cache_file)
    else:
        from analysis.event_decoding._lda_decoding import compute_population_significance
        from ingestion.data_paths import DataStorageManager
        from ingestion.kilosort_data_import import load_kilosort_data

        dm = DataStorageManager(g["animal_id"].replace("rat", ""), g["session_id"],
                                config_path=g.get("config_path"))
        ks = load_kilosort_data(dm.get_kilosort_path())
        thresholds = res["parameters"].get("quality_thresholds")
        cluster_ids, spikes = ks.get_filtered_cells_spike_times(**thresholds)
        sig = compute_population_significance(
            spike_times_list=spikes, cluster_ids=cluster_ids,
            event_times=np.asarray(res["event_times"]), labels=np.asarray(res["labels"]),
            successful_cluster_ids=res["successful_cells"],
            time_window=tuple(params["time_window"]), time_bin_size=params["time_bin_size"],
            cv_folds=params["cv_folds"], n_shuffles=n_shuffles, seed=0, null_mode="per_cell")
        sig.pop("null_matrix", None)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "wb") as fh:
            pickle.dump(sig, fh)
    res = dict(res)
    res["significance"] = sig["per_cell"]
    res["significance_population"] = sig["population"]
    res["significance_resolution"] = sig["resolution"]
    res["_n_shuffles"] = n_shuffles
    return res


def add_refined_fdr(res: Dict, params: Dict, n_shuffles: int, cache_dir: str, alpha: float,
                    screen_p: float, n_jobs: int, force: bool) -> Dict:
    """Staged permutation refinement plus BH-FDR within this animal/recording.

    Runs in the main process (``refine`` parallelises over cells with joblib).
    The cached table is keyed on every parameter that changes the answer.
    """
    from types import SimpleNamespace

    from analysis.event_decoding import refine_permutation_fdr as rpf

    g = res["_group"]
    rparams = {"screen_p": screen_p, "first_stage": 1000, "growth": 10, "alpha": alpha,
               "seed": 0}
    key = violins._cache_key(g["animal_id"], g["session_id"],
                             {**params, "n_shuffles": n_shuffles, "null_mode": "per_cell",
                              "seed": 0, "refine": rparams})
    out = Path(cache_dir) / "refined" / key
    if out.exists() and not force:
        table = pd.read_pickle(out)
    else:
        ckpt_dir = out.with_suffix("")  # one checkpoint folder per parameter set
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        table = rpf.refine(
            g["animal_id"], g["session_id"], res,
            {"n_shuffles": n_shuffles, "seed": 0, "cv_folds": params["cv_folds"],
             "time_window": params["time_window"], "time_bin_size": params["time_bin_size"]},
            SimpleNamespace(n_jobs=n_jobs, **rparams), ckpt_dir)
        table.to_pickle(out)
    res = dict(res)
    res["refined"] = table
    res["_fdr_alpha"] = alpha
    return res


def run_group(animal: str, rec: str, config_path: Optional[str], params: Dict,
              cache_dir: str, force: bool, n_shuffles: int) -> Dict:
    res = run_one(animal, rec, config_path, params, cache_dir, force)
    if n_shuffles > 0 and res.get("status") == "success":
        try:
            res = add_significance(res, params, n_shuffles, cache_dir, force)
        except Exception as exc:  # noqa: BLE001
            res = dict(res)
            res["_significance_error"] = repr(exc)
            res["_significance_traceback"] = traceback.format_exc()
    return res


# ---------------------------------------------------------------------------
# Summaries and plots
# ---------------------------------------------------------------------------

def summarize_group(res: Dict) -> Dict:
    g = res.get("_group", {})
    row = {"animal": g.get("animal_id"), "recording": g.get("session_id"),
           "cohort": "cohort9" if g.get("config_path") == COHORT9_CONFIG else "cohort7",
           "event_source": g.get("event_source"), "status": res.get("status"),
           "by_group": "composition" in g}
    if res.get("status") != "success":
        row["error"] = str(res.get("error"))[:200]
        return row
    cr = res["cell_results"]
    cells = list(res["successful_cells"])
    bs = res["behavioral_summary"]
    counts = {str(k): int(v) for k, v in bs["class_counts"].items()}
    vals = {m: np.array([cr[c].get(m, np.nan) for c in cells], dtype=float) for m in METRICS}
    ok = np.isfinite(vals["accuracy"]) & np.isfinite(vals["balanced_accuracy"])
    for m in METRICS:
        row[m] = vals[m][ok]
    sig = res.get("significance")
    if res.get("_significance_error"):
        row["significance_error"] = res["_significance_error"][:200]
    if sig:
        p = np.array([sig.get(c, {}).get("p_value", np.nan) for c in cells], dtype=float)[ok]
        row["p"] = p
        row["n_shuffles"] = res["_n_shuffles"]
        row["n_p_lt_05"] = int(np.sum(p < 0.05))
        row["frac_p_lt_05"] = float(np.mean(p < 0.05)) if p.size else np.nan
        pop = res.get("significance_population") or {}
        row["population_p"] = pop.get("p_value")
    ref = res.get("refined")
    if ref is not None:
        from analysis._common._stats_utils import fdr_resolution
        t = ref.set_index("cluster_id")
        row["q"] = np.array([t["q_value"].get(c, np.nan) for c in cells], dtype=float)[ok]
        alpha = res["_fdr_alpha"]
        row.update({"fdr_alpha": alpha, "n_q_sig": int(np.sum(row["q"] < alpha)),
                    "frac_q_sig": float(np.mean(row["q"] < alpha)) if ok.any() else np.nan,
                    "n_refined_1000": int(np.sum(t["last_stage"] >= 1)),
                    "n_refined_full": int(np.sum(t["n_shuffles"] >= fdr_resolution(
                        len(t), 1, alpha)["recommended_n_shuffles"])),
                    "max_n_shuffles": int(t["n_shuffles"].max()),
                    "min_p_refined": float(t["p_value"].min())})
    acc, bal = row["accuracy"], row["balanced_accuracy"]
    majority = float(res.get("population_baseline_accuracy", np.nan))
    row.update({
        "n_cells": int(bal.size), "n_events": int(bs["n_events"]),
        "opponents": " v ".join(f"{k} {n}" for k, n in counts.items()),
        "partners": "; ".join(f"{k}: " + ", ".join(f"{o.replace('rat', '')} {n}"
                                                   for o, n in sorted(v.items()))
                              for k, v in g.get("composition", {}).items()) or None,
        "majority_baseline": majority,
        "mean_accuracy": float(np.mean(acc)) if acc.size else np.nan,
        "frac_accuracy_above_majority": float(np.mean(acc > majority)) if acc.size else np.nan,
        "mean_balanced_accuracy": float(np.mean(bal)) if bal.size else np.nan,
        "median_balanced_accuracy": float(np.median(bal)) if bal.size else np.nan,
        "frac_balanced_above_0p5": float(np.mean(bal > 0.5)) if bal.size else np.nan,
        "frac_balanced_ge_0p65": float(np.mean(bal >= 0.65)) if bal.size else np.nan,
    })
    return row


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_SECONDARY, labelsize=6, width=0.6, length=2)
    ax.set_xlim(0, 1)


def _hist(ax, values: np.ndarray, baseline: float, baseline_label: str,
          sig: Optional[np.ndarray] = None, sig_label: str = "") -> None:
    text = f"mean {np.mean(values):.2f}\n{baseline_label} {baseline:.2f}"
    if sig is None:
        ax.hist(values, bins=BINS, color=BAR_COLOR, edgecolor="white", linewidth=0.4)
    else:
        # Significant cells at the base of each stack, so they line up across bins.
        ax.hist([values[sig], values[~sig]], bins=BINS, stacked=True,
                color=[SIG_COLOR, BAR_COLOR], edgecolor="white", linewidth=0.4)
        text += f"\n{sig_label}: {int(sig.sum())}/{sig.size} ({np.mean(sig):.0%})"
    ax.axvline(baseline, color=BASELINE_COLOR, lw=0.9, ls="--")
    ax.axvline(np.mean(values), color=INK, lw=0.9)
    ax.text(0.02, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=5.5,
            color=INK_SECONDARY)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)  # headroom so the text clears the bars
    _style(ax)


def _sig_mask(row: Dict, p_threshold: float) -> Tuple[Optional[np.ndarray], str]:
    """Red cells: q < alpha when FDR was refined, else uncorrected p < threshold."""
    if row.get("q") is not None:
        return row["q"] < row["fdr_alpha"], f"q<{row['fdr_alpha']:g}"
    if row.get("p") is not None:
        return row["p"] < p_threshold, f"p<{p_threshold:g}"
    return None, ""


def _metric_baseline(row: Dict, metric: str) -> Tuple[float, str]:
    if metric == "balanced_accuracy":
        return 0.5, "chance"
    return row["majority_baseline"], "majority"


def grid_figure(rows: List[Dict], metric: str, cohort: str, held: List[Tuple],
                excluded: Tuple[str, ...] = (), p_threshold: float = 0.05) -> plt.Figure:
    recs = sorted({r["recording"] for r in rows})
    animals = sorted({r["animal"] for r in rows})
    by = {(r["recording"], r["animal"]): r for r in rows}
    fig, axes = plt.subplots(len(recs), len(animals), squeeze=False,
                             figsize=(1.9 * len(animals) + 0.6, 1.25 * len(recs) + 0.9))
    for i, rec in enumerate(recs):
        # Row label in the figure margin, so it survives an empty first column.
        axes[i][0].text(-0.32, 0.5, rec, transform=axes[i][0].transAxes, rotation=90,
                        ha="center", va="center", fontsize=6, color=INK)
        for j, animal in enumerate(animals):
            ax = axes[i][j]
            r = by.get((rec, animal))
            if r is None or r.get("status") != "success" or r["n_cells"] == 0:
                ax.axis("off")
                if r is not None:
                    reason = r.get("error", "no cells")
                    reason = ("no EC events" if "No events" in reason else
                              "too few EC with one group\n"
                              + reason.split(": ", 1)[1].rstrip("')\"")
                              if OWN in reason and ": " in reason else
                              "< 2 opponents with >= 5 EC" if "classes" in reason.lower() else
                              reason.split("(")[0][:28])
                    ax.text(0.5, 0.5, f"{animal}\n{reason}", ha="center", va="center",
                            fontsize=5.5, color=INK_MUTED, transform=ax.transAxes)
                continue
            base, label = _metric_baseline(r, metric)
            _hist(ax, r[metric], base, label, *_sig_mask(r, p_threshold))
            src = "scored" if str(r["event_source"]).startswith("scored") else "FERAL"
            ax.set_title(f"{animal}  {r['n_cells']} cells, {src}\n{r['opponents']}",
                         fontsize=5.5, color=INK, pad=2)
            if i == len(recs) - 1:
                ax.set_xlabel(METRICS[metric], fontsize=6, color=INK_SECONDARY)
    notes = []
    if held:
        notes.append(f"Held-out days not decoded: {', '.join(sorted({h[1][:8] for h in held}))}.")
    if excluded:
        notes.append(f"Excluded: {', '.join(excluded)}.")
    n_shuf = next((r.get("n_shuffles") for r in rows if r.get("n_shuffles")), None)
    colours = "blue bars = cells"
    fdr_row = next((r for r in rows if r.get("q") is not None), None)
    if fdr_row is not None:
        colours = (f"red = cells with BH-FDR q < {fdr_row['fdr_alpha']:g} within each "
                   f"animal/recording (staged label permutations: {n_shuf} for all cells, "
                   f"1,000 for p < screen, then ~20 x n_cells for\nthose that could still "
                   f"pass; test scores accuracy), blue = the rest")
    elif n_shuf:
        colours = (f"red = cells with permutation p < {p_threshold:g} (uncorrected, {n_shuf} "
                   f"label shuffles per cell, test scores accuracy; ~{p_threshold:.0%} expected "
                   f"by chance),\nblue = the rest")
    what = ("own vs other housing group, merged sessions"
            if any(r.get("by_group") for r in rows) else "top-2 opponents")
    fig.suptitle(f"{cohort}: per-cell {METRICS[metric].lower()}, encounter (EC) events, "
                 f"{what}.\n{colours}; black = mean; grey dashed = "
                 f"{'chance 0.5' if metric == 'balanced_accuracy' else 'majority-class rate'}."
                 + "\n" + " ".join(notes), fontsize=7, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return fig


def group_figure(r: Dict, p_threshold: float = 0.05) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.1))
    for ax, metric in zip(axes, METRICS):
        base, label = _metric_baseline(r, metric)
        _hist(ax, r[metric], base, label, *_sig_mask(r, p_threshold))
        ax.set_xlabel(METRICS[metric], fontsize=7, color=INK_SECONDARY)
    axes[0].set_ylabel("Cells", fontsize=7, color=INK_SECONDARY)
    what = "own vs other group" if r.get("by_group") else "top-2 opponents"
    fig.suptitle(f"{r['animal']} {r['recording']}: EC {what} ({r['opponents']}), "
                 f"{r['n_cells']} quality cells, events: {r['event_source']}"
                 + (f"\nred = BH-FDR q < {r['fdr_alpha']:g} within this recording (staged "
                    f"permutations up to {r['max_n_shuffles']}, test scores accuracy)"
                    if r.get("q") is not None else
                    f"\nred = permutation p < {p_threshold:g} (uncorrected, {r['n_shuffles']} "
                    f"shuffles, test scores accuracy)" if r.get("n_shuffles") else ""),
                 fontsize=7, color=INK)
    fig.tight_layout()
    return fig


def _save(fig: plt.Figure, path: Path, pdf: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    if pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", choices=("auto", "feral", "manual"), default="auto")
    p.add_argument("--cohorts", nargs="+", default=["cohort7", "cohort9"])
    p.add_argument("--min_events_per_class", type=int, default=5)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out_dir", default="results/event_decoding/all_sessions")
    p.add_argument("--cache_dir", default=".gui_cache/all_sessions_accuracy")
    p.add_argument("--force", action="store_true")
    p.add_argument("--n_shuffles", type=int, default=0,
                   help="Label shuffles per cell for a per-cell permutation p-value "
                        "(default 0 = off); cells with p < --p_threshold are drawn red.")
    p.add_argument("--p_threshold", type=float, default=0.05)
    p.add_argument("--labels", choices=("opponent", "group"), default="opponent",
                   help="'opponent': top-2 partners. 'group': own vs other housing group "
                        "(GROUPS), on recordings from the merge day on only.")
    p.add_argument("--fdr", action="store_true",
                   help="Staged permutation refinement and BH-FDR per animal/recording "
                        "(needs --n_shuffles); red then marks q < --fdr_alpha.")
    p.add_argument("--fdr_alpha", type=float, default=0.05)
    p.add_argument("--screen_p", type=float, default=0.05,
                   help="Cells with p below this at --n_shuffles go on to 1,000 shuffles.")
    p.add_argument("--fdr_jobs", type=int, default=-1, help="joblib workers for --fdr.")
    p.add_argument("--exclude", nargs="*", default=list(EXCLUDED_ANIMALS),
                   help=f"Animals to leave out (default: {' '.join(EXCLUDED_ANIMALS)}).")
    args = p.parse_args(argv)
    excluded = tuple(args.exclude)
    if args.fdr and args.n_shuffles <= 0:
        p.error("--fdr needs --n_shuffles")
    tag = f"_shuf{args.n_shuffles}" if args.n_shuffles > 0 else ""
    tag += "_fdr" if args.fdr else ""

    params = {"source": args.source, "behavior_type": "EC", "max_opponents": 2,
              "time_window": [-1.0, 2.0], "time_bin_size": 0.5, "cv_folds": 5,
              "min_events_per_class": args.min_events_per_class, "use_quality_cells": True,
              "feral_min_support": "reciprocal"}
    if args.labels == "group":  # opponent params stay as they were, so their caches hold
        params.update(labels="group", max_opponents=None, groups=GROUPS)
    stem = "ec_group" if args.labels == "group" else "ec_top2"
    targets: List[Tuple[str, str, Optional[str]]] = []
    if "cohort7" in args.cohorts:
        targets += [(a, r, None) for a, r in cohort7_targets()]
    if "cohort9" in args.cohorts:
        targets += [(a, r, COHORT9_CONFIG) for a, r in COHORT9_TARGETS]
    targets = [t for t in targets if t[0] not in excluded]
    if args.labels == "group":
        targets = [t for t in targets if t[1][:8] >= MERGE_DAY[_cohort_of(t[2])]]

    allowed, held = split_held_out(targets)
    print(f"{len(targets)} animal-recordings; {len(held)} held out (skipped); "
          f"{len(allowed)} to decode", flush=True)

    cache_dir = REPO_ROOT / args.cache_dir
    results: List[Dict] = []
    raw = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(run_group, a, r, c, params, str(cache_dir), args.force,
                            args.n_shuffles): (a, r)
                for a, r, c in allowed}
        for fut in as_completed(futs):
            a, r = futs[fut]
            res = fut.result()
            if args.fdr and res.get("significance"):
                raw.append(res)  # refined below, in this process
                continue
            row = summarize_group(res)
            results.append(row)
            if row["status"] == "success":
                print(f"  {a} {r}: {row['n_cells']} cells, {row['opponents']}, "
                      f"mean bal acc {row['mean_balanced_accuracy']:.3f} "
                      f"[{row['event_source']}]"
                      + (f", p<{args.p_threshold:g}: {row['n_p_lt_05']}/{row['n_cells']}"
                         if "p" in row else "")
                      + (f" SIGNIFICANCE FAILED {row['significance_error']}"
                         if "significance_error" in row else ""), flush=True)
            else:
                print(f"  {a} {r}: not decoded - {row.get('error', '')[:110]}", flush=True)
    for res in sorted(raw, key=lambda x: (x["_group"]["session_id"], x["_group"]["animal_id"])):
        res = add_refined_fdr(res, params, args.n_shuffles, str(cache_dir), args.fdr_alpha,
                              args.screen_p, args.fdr_jobs, args.force)
        row = summarize_group(res)
        results.append(row)
        print(f"  {row['animal']} {row['recording']}: q<{args.fdr_alpha:g} "
              f"{row['n_q_sig']}/{row['n_cells']} (uncorrected p<0.05 {row['n_p_lt_05']}; "
              f"{row['n_refined_1000']} to 1,000, {row['n_refined_full']} to "
              f"{row['max_n_shuffles']})", flush=True)

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for cohort in ("cohort7", "cohort9"):
        rows = [r for r in results if r["cohort"] == cohort]
        if not any(r["status"] == "success" for r in rows):
            continue
        held_c = [h for h in held if (cohort == "cohort9") == h[1].startswith("2026")]
        for metric in METRICS:
            _save(grid_figure(rows, metric, cohort, held_c, excluded, args.p_threshold),
                  out_dir / f"{cohort}_{stem}_{metric}{tag}_grid.png")
    for r in results:
        if r["status"] == "success" and r["n_cells"]:
            _save(group_figure(r, args.p_threshold), out_dir / "per_group" /
                  f"{stem}_{r['animal']}_{r['recording']}{tag}.png", pdf=False)

    table = pd.DataFrame([{k: v for k, v in r.items() if k not in (*METRICS, "p", "q")}
                          for r in results])
    held_rows = pd.DataFrame([{"animal": a, "recording": rec, "status": "held_out",
                               "error": why} for a, rec, why in held])
    table = pd.concat([table, held_rows], ignore_index=True).sort_values(
        ["cohort", "recording", "animal"], na_position="last")
    table.to_csv(out_dir / f"{stem}_summary{tag}.csv", index=False)
    print(f"Wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
