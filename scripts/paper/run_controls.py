"""Run the control analyses behind panels e-i of the paper figure (version 2).

Orchestration only: every statistic comes from ``analysis/identity_controls``.
Each stage declares its test family in the lab notebook before it runs, logs
one iteration per test, and caches its result under
``results/paper/data/controls/``. A stage whose cache exists is skipped
unless ``--refresh`` is given.

  ladder   e  per-cell identity decoding under stricter folds and nulls
  time     f  population decoding around encounter onset
  grouptime   the same test for own v other housing group (Figure 3 version 2, panel f)
  timefree    both time courses with shuffled folds and a free label shuffle (Figure 3
              version 3, panels c and f); not a control for time in session
  days     g  FERAL reciprocal-EC identity score per animal-recording (exploratory days only;
              the held-out days are refused by ``assert_not_held_out``)
  sources  h  hand-scored vs FERAL vs tracking-proximity events on the merge day
  power    h  subsampling curve for rat631's hand-scored encounters
  depth    i  depth on the probe of the identity cells

    python scripts/paper/run_controls.py ladder time
    python scripts/paper/run_controls.py grouptime
    python scripts/paper/run_controls.py days --jobs 8
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CTRL = REPO / "results" / "paper" / "data" / "controls"
FERAL = REPO / "results" / "feral_import" / "feral_dyadic_events.csv"
MODULE = "ephys.identity_controls"
DECLARED_BY = "Misha Proskurin (plan approved 2026-11-30; entered by Claude)"

N_PERM = 1000
SEED = 0
BLOCK_S = 900.0
WINDOW = (-1.0, 2.0)
BIN = 0.5
BASELINE = (-2.0, -1.0)
N_SPLITS = 5
MIN_EVENTS_FERAL = 20          # per partner, fixed before any FERAL run of this module
T_CENTERS = np.round(np.arange(-3.0, 4.0001, 0.25), 2)
WIN_S = 0.5                    # set by --win_s; the families above were all run at 0.5 s
# 2026-12-09: Misha asked for 1 s windows (same 0.25 s step, still centred) for Figure 3 v4,
# panels d and f, after every 0.5 s result was known. ``--win_s`` other than 0.5 writes its own
# caches (``WIN_TAG``) and declares its own families; it supersedes nothing.
WIN_TAG = ""
WIN_NOTE = ""
WIN_DECLARED_BY = "Misha Proskurin (1 s windows requested 2026-12-09; entered by Claude)"
HELD_OUT_DAYS = ("20251212", "20251215", "20251219", "20251222")   # reserved 2026-11-30

# (animal, session, config) - the three rats with identity cells in the published run
LADDER = [("rat631", "20251216", None), ("rat630", "20251216", None),
          ("rat4679", "20260929", "config/cohort9_paths.json")]
RUNGS = ["published", "block_null", "time_folds", "baseline", "circular_shift", "matched"]
HAS_TRACKING = {"rat631", "rat630"}
# Time course only, added 2026-12-01 for Figure 3 version 2 (all five merge-day sessions).
# Misha asked for these after the three LADDER results were known, so the family is
# extended on the record rather than re-declared.
TIME_EXTRA = [("rat4678", "20260929", "config/cohort9_paths.json"),
              ("rat5675", "20260929", "config/cohort9_paths.json")]
MIN_EVENTS_GROUP = 10          # per class (own / other group), fixed before the grouptime stage ran
# 2026-12-08: the cohort-9 merge-day scoring was replaced (20260929_behavior_event_df.csv,
# 409 -> 944 rows, md5 d0fb5b60). The time and grouptime families are re-declared under new
# names, run again for all five rats with unchanged settings, and the families they replace
# are marked superseded in the notebook (Misha, 2026-12-08). The cohort-7 tests are rerun too
# (same data, same seeds), so each new family is complete on its own.
RESCORED = " [rerun on rescored cohort-9 events, 2026-12-08]"
SUPERSEDES = {"time": 12, "grouptime": 15}
RESCORE_REASON = ("cohort-9 merge-day scoring replaced 2026-12-08 (20260929_behavior_event_df.csv "
                  "409 -> 944 rows, md5 d0fb5b60); all five tests rerun with unchanged settings "
                  "(Misha, 2026-12-08)")
RESCORE_DECLARED_BY = "Misha Proskurin (rerun requested 2026-12-08; entered by Claude)"


# --------------------------------------------------------------------------
def _save(name: str, obj) -> Path:
    CTRL.mkdir(parents=True, exist_ok=True)
    f = CTRL / f"{name}.pkl"
    with open(f, "wb") as fh:
        pickle.dump(obj, fh)
    return f


def _load(name: str):
    f = CTRL / f"{name}.pkl"
    if not f.exists():
        return None
    with open(f, "rb") as fh:
        return pickle.load(fh)


def _aid(animal: str) -> str:
    return animal.replace("rat", "")


def _slim(test: dict) -> dict:
    """A permutation-test result without the (n_perm, n_cells) null matrix."""
    return {k: v for k, v in test.items() if k != "null_per_cell"}


def _notebook():
    from database.lab_notebook import LabNotebook
    return LabNotebook()


def _declare(name: str, keys: list[str], notes: str | None = None,
             declared_by: str = DECLARED_BY) -> int:
    """Declare a family once; return its id. Re-running finds the same family."""
    nb = _notebook()
    fam = nb.get_or_create_test_family(name, notes=notes)
    if nb.family_denominator(fam.id)["n_declared"] == 0:
        nb.declare_family_tests(fam.id, keys, declared_by=declared_by)
        print(f"declared family {fam.id} '{name}': {len(keys)} tests", flush=True)
    return fam.id


def _win_notes(window_family: str) -> str:
    """Notes for a family run at a window other than the declared 0.5 s."""
    if not WIN_TAG:
        return ""
    return (f" WINDOW CHANGED AFTER THE RESULTS WERE KNOWN: width {WIN_S} s instead of 0.5 s "
            f"(same centres and 0.25 s step, still centred), requested by Misha 2026-12-09 for "
            f"Figure 3 v4 panels d and f after every 0.5 s result ({window_family}) had been "
            "seen. The max-statistic over windows does not cover a window chosen after seeing "
            f"the curve (identity_controls.time_resolved_population_test); {window_family} "
            "stands and is not superseded.")


def _supersede(stage: str, new_family_id: int) -> None:
    """Mark the family this stage's family replaces as superseded (once)."""
    from database.lab_notebook import TestFamily
    old = SUPERSEDES.get(stage)
    if old is None or old == new_family_id:
        return
    nb = _notebook()
    with nb.get_db_session() as db:
        done = db.get(TestFamily, old).superseded_by_id is not None
    if not done:
        nb.supersede_family(old, new_family_id, reason=RESCORE_REASON, actor=RESCORE_DECLARED_BY)
        print(f"family {old} marked superseded by {new_family_id}", flush=True)


def _save_family(name: str, family_id: int) -> None:
    """Cache the family's BH q-values at the declared denominator, for the figure scripts."""
    fdr = _notebook().family_fdr(family_id)
    _save(name, {"family_id": family_id, "n_tests_for_correction": fdr["n_tests_for_correction"],
                 "alpha": fdr["alpha"], "per_test": fdr["per_test"]})
    print(f"{name}: m = {fdr['n_tests_for_correction']}; " + ", ".join(
        f"{k.split('|')[0]} q {v['q_value']:.4f}" for k, v in fdr["per_test"].items()), flush=True)


def _log(family_id: int, key: str, animal: str, session: str, params: dict, summary: dict,
         p_value, fingerprint=(None, None), module: str = MODULE) -> int:
    nb = _notebook()
    it = nb.log_iteration(module, params, summary, animal_id=animal, session_id=session,
                          test_family_id=family_id, seed=SEED,
                          dataset_fingerprint=fingerprint[0], fingerprint_method=fingerprint[1])
    nb.record_family_test(family_id, key, iteration_id=it.id,
                          p_value=None if p_value is None else float(p_value))
    return it.id


def _fingerprint(dsm):
    try:
        from database.dataset_fingerprint import fingerprint_session
        return fingerprint_session(dsm)
    except Exception as exc:                       # noqa: BLE001 - provenance is best-effort
        print(f"  fingerprint failed: {exc!r}", flush=True)
        return (None, None)


def _summary(test: dict, extra: dict | None = None) -> dict:
    out = {k: test.get(k) for k in ("observed_score", "null_mean", "null_sd", "effect", "z",
                                    "p_population", "n_cells_above_null95", "p_n_cells_above",
                                    "n_perm", "n_events", "n_cells", "class_counts")}
    out["null_ci"] = [float(x) for x in np.asarray(test.get("null_ci", [np.nan, np.nan]))]
    out["p_value"] = test.get("p_population")
    out["status"] = "success"
    out.update(extra or {})
    return out


def _shuffled_folds(labels: np.ndarray) -> np.ndarray:
    """The published scheme's folds: StratifiedKFold(5, shuffle=True, random_state=42).

    Built here, outside ``analysis/``, on purpose: the control module offers
    only time-contiguous folds (HZ-STAT-005), and this rung exists to
    reproduce the published scheme so the stricter rungs have a reference.
    """
    from sklearn.model_selection import StratifiedKFold
    folds = np.zeros(len(labels), int)
    n = min(N_SPLITS, int(np.unique(labels, return_counts=True)[1].min()))
    for k, (_, test) in enumerate(StratifiedKFold(n, shuffle=True, random_state=42)
                                  .split(np.zeros(len(labels)), labels)):
        folds[test] = k
    return folds


# --------------------------------------------------------------------------
# e  control ladder
# --------------------------------------------------------------------------
def ladder_one(animal: str, session: str, config) -> dict:
    from analysis.identity_controls import identity_controls as ic
    from analysis.identity_controls.run_identity_controls import (load_focal_covariates,
                                                                   load_identity_session)
    s = load_identity_session(_aid(animal), session, config_path=config, behavior_type="EC",
                              max_opponents=2, time_window=WINDOW, baseline_window=BASELINE,
                              multi_animal=animal in HAS_TRACKING)
    if s["status"] != "success":
        raise RuntimeError(f"{animal} {session}: {s.get('error')}")
    t, labels, spikes = np.asarray(s["event_times"]), np.asarray(s["labels"]), s["spike_times_list"]
    order = np.argsort(t)
    half = len(t) // 2
    names = sorted(set(labels))
    out = {"animal": animal, "session": session, "n_events": len(t), "n_cells": len(spikes),
           "class_counts": s["class_counts"], "cluster_ids": list(s["cluster_ids"]),
           "events_file": str(s.get("events_file")), "n_event_rows": s.get("n_event_rows"),
           "event_times": t, "labels": labels, "ephys_time_range": s["ephys_time_range"],
           # the time confound itself: partner mix in the first and second half of the encounters
           "first_half": {n: int((labels[order[:half]] == n).sum()) for n in names},
           "second_half": {n: int((labels[order[half:]] == n).sum()) for n in names},
           "rungs": {}, "fingerprint": _fingerprint(s["dsm"])}
    X = ic.event_features(spikes, t, WINDOW, BIN)
    Xb = ic.event_features(spikes, t, WINDOW, BIN, baseline_window=BASELINE)
    f_shuf, f_time = _shuffled_folds(labels), ic.time_block_folds(t, N_SPLITS)
    p_free = ic.free_label_permutations(labels, N_PERM, seed=SEED)
    p_block = ic.block_label_permutations(labels, t, BLOCK_S, N_PERM, seed=SEED)
    out["folds_time"] = f_time
    t0 = time.time()
    out["rungs"]["published"] = ic.label_permutation_test(X, labels, f_shuf, p_free)
    out["rungs"]["block_null"] = ic.label_permutation_test(X, labels, f_shuf, p_block)
    out["rungs"]["time_folds"] = ic.label_permutation_test(X, labels, f_time, p_block)
    out["rungs"]["baseline"] = ic.label_permutation_test(Xb, labels, f_time, p_block)
    # shift inside the span where encounters were scored, not the whole recording
    lo, hi = s["ephys_time_range"]
    span = (max(lo, float(t.min()) + BASELINE[0] - 1.0), min(hi, float(t.max()) + WINDOW[1] + 1.0))
    out["shift_range"] = span
    out["block_capacity"] = ic.block_permutation_capacity(labels, t, BLOCK_S)
    out["rungs"]["circular_shift"] = ic.circular_shift_test(
        spikes, t, labels, f_time, span, n_perm=N_PERM, seed=SEED,
        time_window=WINDOW, time_bin_size=BIN)
    print(f"  {animal}: five label/shift rungs in {time.time() - t0:.0f} s", flush=True)
    if animal in HAS_TRACKING:
        cov = load_focal_covariates(s["dsm"], s["sync"], animal, t)
        C = cov[["x", "y", "speed"]].to_numpy(float)
        m = ic.match_events(C, labels, caliper=1.0)
        idx = np.asarray(m["index"], int)
        out["covariates"] = cov
        out["match"] = m
        if len(idx) >= 20:
            Xm = ic.event_features(spikes, t[idx], WINDOW, BIN)
            fm = ic.time_block_folds(t[idx], N_SPLITS)
            pm = ic.block_label_permutations(labels[idx], t[idx], BLOCK_S, N_PERM, seed=SEED)
            out["rungs"]["matched"] = ic.label_permutation_test(Xm, labels[idx], fm, pm)
        # how well do position and speed alone tell the partners apart?
        ok = np.isfinite(C).all(1)
        Z = (C[ok] - C[ok].mean(0)) / np.where(C[ok].std(0) > 0, C[ok].std(0), 1.0)
        out["covariate_only"] = _slim(ic.label_permutation_test(
            Z[:, None, :], labels[ok], ic.time_block_folds(t[ok], N_SPLITS),
            ic.block_label_permutations(labels[ok], t[ok], BLOCK_S, N_PERM, seed=SEED)))
        out["n_tracked_events"] = int(ok.sum())
    return out


def stage_ladder(refresh: bool) -> None:
    keys = [f"{a}|{s}|{r}" for a, s, _ in LADDER for r in RUNGS
            if r != "matched" or a in HAS_TRACKING]
    fam = _declare("paper fig v2, panel e: partner-identity control ladder (EC, top-2 partners)",
                   keys, notes="Robustness of the published per-cell identity decoding. Statistic: "
                               "mean over quality cells of pooled out-of-fold balanced accuracy; "
                               f"{N_PERM} permutations per test.")
    for animal, session, config in LADDER:
        name = f"ladder_{animal}_{session}"
        if _load(name) is not None and not refresh:
            print(f"{name}: cached", flush=True)
            continue
        print(f"{name}: running", flush=True)
        res = ladder_one(animal, session, config)
        for rung, test in res["rungs"].items():
            params = {"animal_id": _aid(animal), "session_id": session, "rung": rung,
                      "behavior_type": "EC", "max_opponents": 2, "time_window": list(WINDOW),
                      "time_bin_size": BIN, "n_splits": N_SPLITS, "block_s": BLOCK_S,
                      "n_shuffles": N_PERM, "baseline_window": list(BASELINE)}
            extra = {"rung": rung, "first_half": res["first_half"],
                     "second_half": res["second_half"], "n_event_rows": res["n_event_rows"]}
            if rung == "matched":
                extra["n_pairs"] = res["match"]["n_pairs"]
            _log(fam, f"{animal}|{session}|{rung}", _aid(animal), session, params,
                 _summary(test, extra), test["p_population"], res["fingerprint"])
        if animal in HAS_TRACKING and "matched" not in res["rungs"]:
            _notebook().abandon_family_test(
                fam, f"{animal}|{session}|matched", outcome_dependent=False,
                reason="fewer than 10 position/speed-matched pairs inside the caliper "
                       "(criterion fixed before the run)")
        _save(name, res)
        for rung, test in res["rungs"].items():
            print(f"  {rung:15s} score {test['observed_score']:.4f}  null {test['null_mean']:.4f}"
                  f"  p {test['p_population']:.4f}", flush=True)


# --------------------------------------------------------------------------
# f  time course
# --------------------------------------------------------------------------
def stage_time(refresh: bool) -> None:
    from analysis.identity_controls import identity_controls as ic
    from analysis.identity_controls.run_identity_controls import load_identity_session
    targets = LADDER + TIME_EXTRA
    fam = _declare("paper fig v2, panel f: time-resolved population identity decoding" + RESCORED
                   + WIN_NOTE,
                   [f"{a}|{s}|time_resolved" for a, s, _ in targets],
                   notes="One test per rat: smallest max-statistic-corrected p over windows "
                         f"(centres {T_CENTERS[0]}..{T_CENTERS[-1]} s, width {WIN_S} s), "
                         "time-contiguous folds, 15-min block label shuffle. Rerun of family "
                         "12 with the same five tests; there the first three (rats 631, 630, "
                         "4679) were declared 2026-11-30 and rats 4678 and 5675 added on "
                         "2026-12-01 after those three results were known."
                         + _win_notes("family 34"),
                   declared_by=WIN_DECLARED_BY if WIN_TAG else RESCORE_DECLARED_BY)
    if not WIN_TAG:
        _supersede("time", fam)
    nb = _notebook()
    if nb.family_denominator(fam)["n_declared"] < len(targets):
        added = nb.declare_family_tests(
            fam, [f"{a}|{s}|time_resolved" for a, s, _ in TIME_EXTRA], declared_by=DECLARED_BY,
            extend=True, budget_max_tests=len(targets),
            notes="Figure 3 version 2, panel c: the other two merge-day rats, same settings; "
                  "requested 2026-12-01, after the first three results were known")
        print(f"extended family {fam}: +{len(added)} tests", flush=True)
    pad = (float(T_CENTERS[0] - WIN_S / 2), float(T_CENTERS[-1] + WIN_S / 2))
    for animal, session, config in targets:
        name = f"time{WIN_TAG}_{animal}_{session}"
        if _load(name) is not None and not refresh:
            print(f"{name}: cached", flush=True)
            continue
        s = load_identity_session(_aid(animal), session, config_path=config, behavior_type="EC",
                                  max_opponents=2, time_window=pad)
        if s["status"] != "success":
            raise RuntimeError(f"{animal} {session}: {s.get('error')}")
        t, labels = np.asarray(s["event_times"]), np.asarray(s["labels"])
        t0 = time.time()
        res = ic.time_resolved_population_test(
            s["spike_times_list"], t, labels, ic.time_block_folds(t, N_SPLITS),
            ic.block_label_permutations(labels, t, BLOCK_S, N_PERM, seed=SEED),
            T_CENTERS, win_s=WIN_S, n_components=10)
        res.update(animal=animal, session=session, n_events=len(t), class_counts=s["class_counts"],
                   n_cells=len(s["spike_times_list"]))
        p = float(np.min(res["p_max"]))
        best = int(np.argmax(res["observed"]))
        _log(fam, f"{animal}|{session}|time_resolved", _aid(animal), session,
             {"animal_id": _aid(animal), "session_id": session, "behavior_type": "EC",
              "max_opponents": 2, "t_centers": [float(x) for x in T_CENTERS], "win_s": WIN_S,
              "n_components": 10, "n_splits": N_SPLITS, "block_s": BLOCK_S, "n_shuffles": N_PERM},
             {"status": "success", "p_value": p, "min_p_max": p,
              "peak_balanced_accuracy": float(res["observed"][best]),
              "peak_time_s": float(T_CENTERS[best]), "n_events": len(t),
              "n_windows_p_max_lt_05": int(np.sum(np.asarray(res["p_max"]) < 0.05))},
             p, _fingerprint(s["dsm"]))
        _save(name, res)
        print(f"{name}: peak {res['observed'][best]:.3f} at {T_CENTERS[best]} s, "
              f"min corrected p {p:.4f} ({time.time() - t0:.0f} s)", flush=True)
    _save_family(f"family_time{WIN_TAG}", fam)


# --------------------------------------------------------------------------
# Figure 3 version 2, panel f: time course of housing-group decoding
# --------------------------------------------------------------------------
def stage_grouptime(refresh: bool) -> None:
    """Population decoding of own v other housing group around encounter onset.

    The time-course test of ``stage_time`` with the labels changed: every EC partner of the
    recorded rat is pooled into its own housing group or the other one
    (``plot_all_sessions_accuracy.GROUPS``, the labels of the per-cell group decode). Same
    windows, 10 PCs, time-contiguous folds, 15-min block shuffle and max-statistic over
    windows. One test per merge-day rat.
    """
    from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS, OTHER, OWN
    from analysis.identity_controls import identity_controls as ic
    from analysis.identity_controls.run_identity_controls import load_identity_session
    targets = LADDER + TIME_EXTRA
    fam = _declare(
        "paper fig 3 v2, panel f: time-resolved population decoding of housing group "
        "(own v other)" + RESCORED + WIN_NOTE,
        [f"{a}|{s}|group_time_resolved" for a, s, _ in targets],
        notes="One test per merge-day rat: smallest max-statistic-corrected p over windows "
              f"(centres {T_CENTERS[0]}..{T_CENTERS[-1]} s, width {WIN_S} s), 10 PCs, "
              "time-contiguous folds, 15-min block label shuffle. Labels: own v other housing "
              f"group, every EC partner pooled, at least {MIN_EVENTS_GROUP} encounters per class "
              "(inclusion rule fixed before the run). Declared 2026-12-01 AFTER an undeclared "
              "exploratory run of this exact test on rat631 20251216 had been seen (8 windows "
              "with corrected p < .05, centres 0.25-2.0 s, smallest p .001; prompted by a "
              "notebook plot of group decoding). The rat631 test is therefore a re-run of a "
              "known result, not a prediction; the other four rats had not been run. "
              "Rerun of family 15 (same five tests, same settings) on the rescored cohort-9 "
              "events; every family-15 result was known when this was declared."
              + _win_notes("family 35"),
        declared_by=WIN_DECLARED_BY if WIN_TAG else RESCORE_DECLARED_BY)
    if not WIN_TAG:
        _supersede("grouptime", fam)
    pad = (float(T_CENTERS[0] - WIN_S / 2), float(T_CENTERS[-1] + WIN_S / 2))
    for animal, session, config in targets:
        name = f"grouptime{WIN_TAG}_{animal}_{session}"
        key = f"{animal}|{session}|group_time_resolved"
        if _load(name) is not None and not refresh:
            print(f"{name}: cached", flush=True)
            continue
        s = load_identity_session(_aid(animal), session, config_path=config, behavior_type="EC",
                                  max_opponents=None, min_events_per_class=1, time_window=pad)
        if s["status"] != "success":
            raise RuntimeError(f"{animal} {session}: {s.get('error')}")
        groups = GROUPS["cohort9" if config else "cohort7"]
        t, partner = np.asarray(s["event_times"]), np.asarray(s["labels"]).astype(str)
        known = np.array([p in groups for p in partner], bool)
        n_unknown = int((~known).sum())
        t, partner = t[known], partner[known]
        labels = np.where(np.array([groups[p] for p in partner]) == groups[animal], OWN, OTHER)
        counts = {lab: int((labels == lab).sum()) for lab in (OWN, OTHER)}
        composition = {lab: {str(p): int(n) for p, n in
                             zip(*np.unique(partner[labels == lab], return_counts=True))}
                       for lab in (OWN, OTHER)}
        base = {"animal": animal, "session": session, "n_events": len(t), "class_counts": counts,
                "composition": composition, "n_unknown_partner": n_unknown,
                "n_cells": len(s["spike_times_list"])}
        if min(counts.values()) < MIN_EVENTS_GROUP:
            _notebook().abandon_family_test(
                fam, key, outcome_dependent=False,
                reason=f"fewer than {MIN_EVENTS_GROUP} encounters in one class {counts} "
                       "(inclusion rule fixed before the run)")
            _save(name, {**base, "status": "not_run"})
            print(f"{name}: not run, {counts}", flush=True)
            continue
        t0 = time.time()
        res = ic.time_resolved_population_test(
            s["spike_times_list"], t, labels, ic.time_block_folds(t, N_SPLITS),
            ic.block_label_permutations(labels, t, BLOCK_S, N_PERM, seed=SEED),
            T_CENTERS, win_s=WIN_S, n_components=10)
        res.update(base, status="success", event_times=t, labels=labels, partners=partner)
        p = float(np.min(res["p_max"]))
        best = int(np.argmax(res["observed"]))
        sig = np.asarray(res["p_max"]) < 0.05
        _log(fam, key, _aid(animal), session,
             {"animal_id": _aid(animal), "session_id": session, "behavior_type": "EC",
              "labels": "housing_group_own_v_other", "max_opponents": None,
              "min_events_per_class": MIN_EVENTS_GROUP,
              "t_centers": [float(x) for x in T_CENTERS], "win_s": WIN_S, "n_components": 10,
              "n_splits": N_SPLITS, "block_s": BLOCK_S, "n_shuffles": N_PERM},
             {"status": "success", "p_value": p, "min_p_max": p,
              "peak_balanced_accuracy": float(res["observed"][best]),
              "peak_time_s": float(T_CENTERS[best]), "n_events": len(t), "class_counts": counts,
              "composition": composition, "n_unknown_partner": n_unknown,
              "n_windows_p_max_lt_05": int(sig.sum())},
             p, _fingerprint(s["dsm"]))
        _save(name, res)
        print(f"{name}: {counts}, peak {res['observed'][best]:.3f} at {T_CENTERS[best]} s "
              f"(null mean {res['null_mean'][best]:.3f}), min corrected p {p:.4f}, "
              f"{int(sig.sum())} windows p<.05 {T_CENTERS[sig].tolist()} "
              f"({time.time() - t0:.0f} s)", flush=True)
    _save_family(f"family_grouptime{WIN_TAG}", fam)


# --------------------------------------------------------------------------
# Figure 3 version 3, panels c and f: the time courses under the published scheme
# --------------------------------------------------------------------------
def _own_other(s: dict, animal: str, config):
    """Onsets and own/other housing-group labels of every EC partner (as ``stage_grouptime``)."""
    from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS, OTHER, OWN
    groups = GROUPS["cohort9" if config else "cohort7"]
    t, partner = np.asarray(s["event_times"]), np.asarray(s["labels"]).astype(str)
    known = np.array([p in groups for p in partner], bool)
    t, partner = t[known], partner[known]
    labels = np.where(np.array([groups[p] for p in partner]) == groups[animal], OWN, OTHER)
    return t, labels, {lab: int((labels == lab).sum()) for lab in (OWN, OTHER)}


def stage_timefree(refresh: bool) -> None:
    """Both time courses with shuffled stratified folds and a free label shuffle.

    Misha's choice for Figure 3 version 3 (2026-12-01): the scheme of the notebook and of the
    published per-cell decode (``StratifiedKFold(5, shuffle=True, random_state=42)``, labels
    permuted freely), instead of time-contiguous folds and the 15-min block shuffle of
    ``stage_time`` / ``stage_grouptime``. Everything else is unchanged: the same events,
    windows, 10 PCs, balanced accuracy, 1,000 permutations and max-statistic over windows.

    This scheme does not separate a partner or group signal from slow drift over the session:
    encounters with one partner cluster in time, shuffled folds put neighbours in time on both
    sides of the split, and a free shuffle destroys that clustering in the null.
    """
    from analysis.identity_controls import identity_controls as ic
    from analysis.identity_controls.run_identity_controls import load_identity_session
    targets = LADDER + TIME_EXTRA
    who = "Misha Proskurin (requested 2026-12-01; entered by Claude)"
    common = ("One test per merge-day rat: smallest max-statistic-corrected p over windows "
              f"(centres {T_CENTERS[0]}..{T_CENTERS[-1]} s, width {WIN_S} s), 10 PCs, shuffled "
              "stratified folds (random_state=42), free label shuffle. Requested for Figure 3 "
              "version 3 in place of the contiguous-fold / block-shuffle tests. Declared AFTER "
              "an undeclared exploratory run of this exact test on rat631 20251216 had been "
              "seen ({seen}), and after the controlled tests on all five rats were known. The "
              "scheme does not control for time in session.")
    sets = {
        "partner": dict(
            stem="time_free", suffix="time_resolved_free", family="family_time_free",
            fam=_declare("paper fig 3 v3, panel c: time-resolved population partner decoding, "
                         "shuffled folds + free shuffle",
                         [f"{a}|{s}|time_resolved_free" for a, s, _ in targets],
                         notes=common.format(seen="28 of 29 windows with corrected p < .05, "
                                                  "including every window before -1 s")
                         + " Controlled counterpart: the panel-f family of figure v2 "
                           "(time-resolved population identity decoding).",
                         declared_by=who)),
        "group": dict(
            stem="grouptime_free", suffix="group_time_resolved_free",
            family="family_grouptime_free",
            fam=_declare("paper fig 3 v3, panel f: time-resolved population decoding of housing "
                         "group (own v other), shuffled folds + free shuffle",
                         [f"{a}|{s}|group_time_resolved_free" for a, s, _ in targets],
                         notes=common.format(seen="24 of 29 windows with corrected p < .05")
                         + f" Own v other housing group, every EC partner pooled, at least "
                           f"{MIN_EVENTS_GROUP} encounters per class. Controlled counterpart: "
                           "the fig 3 v2 panel-f family.",
                         declared_by=who)),
    }
    pad = (float(T_CENTERS[0] - WIN_S / 2), float(T_CENTERS[-1] + WIN_S / 2))
    for animal, session, config in targets:
        for kind, cfg in sets.items():
            name = f"{cfg['stem']}_{animal}_{session}"
            key = f"{animal}|{session}|{cfg['suffix']}"
            if _load(name) is not None and not refresh:
                print(f"{name}: cached", flush=True)
                continue
            partner = kind == "partner"
            s = load_identity_session(_aid(animal), session, config_path=config,
                                      behavior_type="EC", time_window=pad,
                                      max_opponents=2 if partner else None,
                                      **({} if partner else {"min_events_per_class": 1}))
            if s["status"] != "success":
                raise RuntimeError(f"{animal} {session}: {s.get('error')}")
            if partner:
                t, labels = np.asarray(s["event_times"]), np.asarray(s["labels"])
                counts = s["class_counts"]
            else:
                t, labels, counts = _own_other(s, animal, config)
                if min(counts.values()) < MIN_EVENTS_GROUP:
                    _notebook().abandon_family_test(
                        cfg["fam"], key, outcome_dependent=False,
                        reason=f"fewer than {MIN_EVENTS_GROUP} encounters in one class {counts} "
                               "(inclusion rule fixed before the run)")
                    _save(name, {"animal": animal, "session": session, "status": "not_run",
                                 "class_counts": counts})
                    print(f"{name}: not run, {counts}", flush=True)
                    continue
            t0 = time.time()
            res = ic.time_resolved_population_test(
                s["spike_times_list"], t, labels, _shuffled_folds(labels),
                ic.free_label_permutations(labels, N_PERM, seed=SEED),
                T_CENTERS, win_s=WIN_S, n_components=10)
            res.update(animal=animal, session=session, n_events=len(t), class_counts=counts,
                       n_cells=len(s["spike_times_list"]), status="success",
                       folds="StratifiedKFold(shuffle=True, random_state=42)", null="free")
            p = float(np.min(res["p_max"]))
            best = int(np.argmax(res["observed"]))
            sig = np.asarray(res["p_max"]) < 0.05
            pre = T_CENTERS <= -1.0
            _log(cfg["fam"], key, _aid(animal), session,
                 {"animal_id": _aid(animal), "session_id": session, "behavior_type": "EC",
                  "labels": "top2_partners" if partner else "housing_group_own_v_other",
                  "max_opponents": 2 if partner else None,
                  "t_centers": [float(x) for x in T_CENTERS], "win_s": WIN_S, "n_components": 10,
                  "n_splits": N_SPLITS, "folds": "stratified_shuffled_rs42", "null": "free",
                  "n_shuffles": N_PERM},
                 {"status": "success", "p_value": p, "min_p_max": p,
                  "peak_balanced_accuracy": float(res["observed"][best]),
                  "peak_time_s": float(T_CENTERS[best]), "n_events": len(t),
                  "class_counts": counts, "n_windows_p_max_lt_05": int(sig.sum()),
                  "n_windows_p_max_lt_05_before_minus_1s": int(sig[pre].sum())},
                 p, _fingerprint(s["dsm"]))
            _save(name, res)
            print(f"{name}: {counts}, peak {res['observed'][best]:.3f} at {T_CENTERS[best]} s, "
                  f"min corrected p {p:.4f}, {int(sig.sum())} windows p<.05 "
                  f"({int(sig[pre].sum())} of {int(pre.sum())} before -1 s) "
                  f"({time.time() - t0:.0f} s)", flush=True)
    for cfg in sets.values():
        _save_family(cfg["family"], cfg["fam"])


# --------------------------------------------------------------------------
# g  across days (FERAL reciprocal EC), exploratory days only
# --------------------------------------------------------------------------
def day_candidates() -> list[tuple[str, str]]:
    """Loadable cohort-7 animal-recordings with quality cells, held-out days removed."""
    with open(REPO / ".gui_cache" / "session_browser" / "index_cohort7.pkl", "rb") as fh:
        idx = pickle.load(fh)
    out = []
    for rec, det in idx["details"].items():
        if str(det["date"]) in HELD_OUT_DAYS:
            continue
        for a in det.get("animals") or []:
            if a.get("loadable") and (a.get("n_quality_cells") or 0) > 0:
                out.append((a["animal"], rec))
    return sorted(out, key=lambda x: (x[1], x[0]))


def _day_worker(animal: str, rec: str) -> dict:
    try:
        from analysis.identity_controls.run_identity_controls import run_identity_controls
        r = run_identity_controls(_aid(animal), rec, events_file=str(FERAL), behavior_type="EC",
                                  max_opponents=2, min_events_per_class=MIN_EVENTS_FERAL,
                                  time_window=WINDOW, time_bin_size=BIN, n_splits=N_SPLITS,
                                  block_s=BLOCK_S, n_shuffles=N_PERM, seed=SEED)
        fp = (None, None)
        if r.get("status") == "success":
            from ingestion.data_paths import DataStorageManager
            fp = _fingerprint(DataStorageManager(_aid(animal), rec))
            sig = r.get("significance_population") or {}
            r["significance_population"] = _slim(sig)
        r.pop("dsm", None), r.pop("sync", None)
        return {"animal": animal, "recording": rec, "result": r, "fingerprint": fp}
    except Exception as exc:                       # noqa: BLE001 - one recording must not stop the rest
        return {"animal": animal, "recording": rec,
                "result": {"status": "failed", "error": repr(exc),
                           "traceback": traceback.format_exc()}, "fingerprint": (None, None)}


def stage_days(refresh: bool, jobs: int) -> None:
    cands = day_candidates()
    keys = [f"{a}|{r}|feral_reciprocal_EC" for a, r in cands]
    fam = _declare("paper fig v2, panel g: FERAL reciprocal-EC partner identity per "
                   "animal-recording, exploratory days", keys,
                   notes=f"Every loadable cohort-7 animal-recording outside the held-out days "
                         f"{', '.join(HELD_OUT_DAYS)}. Top-2 partners, >= {MIN_EVENTS_FERAL} "
                         "events each inside the quality-cell window (a-priori inclusion rule); "
                         "time-contiguous folds, 15-min block shuffle.")
    done = _load("days_exploratory") or {}
    if refresh:
        done = {}
    todo = [(a, r) for a, r in cands if f"{a}|{r}" not in done]
    print(f"days: {len(cands)} candidates, {len(todo)} to run, {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_day_worker, a, r) for a, r in todo]
        for fut in as_completed(futs):
            w = fut.result()
            animal, rec, r = w["animal"], w["recording"], w["result"]
            key = f"{animal}|{rec}|feral_reciprocal_EC"
            if r.get("status") == "success":
                sig = r["significance_population"]
                bs = r.get("behavioral_summary", {})
                _log(fam, key, _aid(animal), rec, {k: v for k, v in r["parameters"].items()
                                                   if k not in ("class_label", "analysis_title")},
                     _summary(sig, {"class_counts": bs.get("class_counts"),
                                    "n_event_rows": bs.get("n_event_rows"),
                                    "events_file": bs.get("events_file")}),
                     sig["p_population"], w["fingerprint"])
                print(f"  {animal} {rec}: score {sig['observed_score']:.4f} null "
                      f"{sig['null_mean']:.4f} p {sig['p_population']:.4f} "
                      f"n {bs.get('class_counts')}", flush=True)
            else:
                _notebook().abandon_family_test(
                    fam, key, outcome_dependent=False,
                    reason=f"did not meet the a-priori inclusion rule or failed to load: "
                           f"{str(r.get('error'))[:300]}")
                print(f"  {animal} {rec}: not run - {str(r.get('error'))[:160]}", flush=True)
            done[f"{animal}|{rec}"] = r
            _save("days_exploratory", done)


# --------------------------------------------------------------------------
# h  label source on the merge day, and power
# --------------------------------------------------------------------------
ALL_RATS = ["rat613", "rat615", "rat616", "rat617", "rat620", "rat621",
            "rat629", "rat630", "rat631", "rat633", "rat634", "rat635"]


def _all_tracks(dsm, sync, t_lo: float, t_hi: float) -> dict:
    """Every rat's APT position on this recording's ephys clock, pixels."""
    from video.tracking_import import (is_apt_format, load_tracking_data,
                                       resolve_tracking_on_ephys_clock)
    frames = {r: [] for r in ALL_RATS}
    for path in dsm.get_tracking_files():
        try:
            tracking = load_tracking_data(path)
        except Exception as exc:                   # noqa: BLE001
            print(f"  skip {path}: {exc!r}", flush=True)
            continue
        if not is_apt_format(tracking.tracking_format) or tracking.timestamps is None:
            continue
        res = resolve_tracking_on_ephys_clock(tracking, sync, ALL_RATS, t_start_ephys=t_lo,
                                              t_end_ephys=t_hi)
        for r, df in res.items():
            if len(df):
                frames[r].append(df[["t", "x", "y"]])
    out = {}
    for r, fs in frames.items():
        if fs:
            df = pd.concat(fs).sort_values("t").drop_duplicates("t")
            out[r] = {k: df[k].to_numpy(float) for k in ("t", "x", "y")}
    return out


def _distance(foc: dict, other: dict, grid: np.ndarray, max_gap: float = 0.5) -> np.ndarray:
    def on(tr):
        x, y = np.interp(grid, tr["t"], tr["x"]), np.interp(grid, tr["t"], tr["y"])
        i = np.clip(np.searchsorted(tr["t"], grid), 1, len(tr["t"]) - 1)
        gap = np.minimum(np.abs(grid - tr["t"][i - 1]), np.abs(tr["t"][i] - grid))
        x[gap > max_gap] = np.nan
        y[gap > max_gap] = np.nan
        return x, y
    fx, fy = on(foc)
    ox, oy = on(other)
    return np.hypot(fx - ox, fy - oy)


def sources_one(animal: str, session: str) -> dict:
    """Proximity-defined encounters for one rat on the merge-day morning recording."""
    from analysis.identity_controls import identity_controls as ic
    from analysis.identity_controls.run_identity_controls import load_identity_session
    s = load_identity_session(_aid(animal), session, behavior_type="EC", max_opponents=None,
                              min_events_per_class=1, time_window=WINDOW, multi_animal=True)
    if s["status"] != "success":
        raise RuntimeError(s.get("error"))
    lo, hi = s["ephys_time_range"]
    tracks = _all_tracks(s["dsm"], s["sync"], lo, hi)
    grid = np.arange(lo, hi, 0.1)
    dist = {r: _distance(tracks[animal], tr, grid) for r, tr in tracks.items() if r != animal}
    # calibrate on the hand-scored encounters, without touching spikes: the enter distance
    # is the 75th percentile of the tracked distance to the scored partner at scored onset
    t_man, l_man = np.asarray(s["event_times"]), np.asarray(s["labels"])
    d_on = np.array([dist[p][np.searchsorted(grid, t0).clip(0, len(grid) - 1)] if p in dist
                     else np.nan for t0, p in zip(t_man, l_man)])
    enter = float(np.nanpercentile(d_on, 75))
    exit_ = 1.5 * enter
    ev_t, ev_l = [], []
    for r, d in dist.items():
        enc = ic.proximity_encounters(grid, d, enter, exit_, min_apart_s=5.0)
        ev_t.extend(enc["onset"])
        ev_l.extend([r] * len(enc["onset"]))
    ev_t, ev_l = np.asarray(ev_t, float), np.asarray(ev_l)
    keep = (ev_t + WINDOW[0] >= lo) & (ev_t + WINDOW[1] <= hi)
    ev_t, ev_l = ev_t[keep], ev_l[keep]
    names, counts = np.unique(ev_l, return_counts=True)
    top = names[np.argsort(-counts)][:2]
    sel = np.isin(ev_l, top)
    t, labels = ev_t[sel], ev_l[sel]
    order = np.argsort(t)
    t, labels = t[order], labels[order]
    out = {"animal": animal, "session": session, "enter_px": enter, "exit_px": exit_,
           "distance_at_scored_onset": d_on, "n_scored": len(t_man),
           "all_counts": dict(zip(names.tolist(), counts.tolist())),
           "class_counts": {n: int((labels == n).sum()) for n in top}, "n_events": len(t),
           "tracked_rats": sorted(tracks), "fingerprint": _fingerprint(s["dsm"])}
    # how many scored encounters does a proximity onset with the same partner fall near?
    hit = [np.any((ev_l == p) & (np.abs(ev_t - t0) <= 2.0)) for t0, p in zip(t_man, l_man)]
    out["scored_recovered_within_2s"] = float(np.mean(hit))
    if len(top) == 2 and min(out["class_counts"].values()) >= MIN_EVENTS_FERAL:
        X = ic.event_features(s["spike_times_list"], t, WINDOW, BIN)
        out["test"] = _slim(ic.label_permutation_test(
            X, labels, ic.time_block_folds(t, N_SPLITS),
            ic.block_label_permutations(labels, t, BLOCK_S, N_PERM, seed=SEED)))
    return out


def stage_sources(refresh: bool) -> None:
    targets = [("rat631", "20251216"), ("rat630", "20251216")]
    fam = _declare("paper fig v2, panel h: tracking-proximity encounters, merge-day morning",
                   [f"{a}|{s}|proximity" for a, s in targets],
                   notes="Encounter = tracked distance to a partner falls below the 75th "
                         "percentile of the distance at hand-scored onsets, after >= 5 s apart "
                         "(beyond 1.5x that distance). Top-2 partners; same folds and null as "
                         "panel g. The FERAL points of this panel are tests of the panel-g family.")
    for animal, session in targets:
        name = f"sources_{animal}_{session}"
        if _load(name) is not None and not refresh:
            print(f"{name}: cached", flush=True)
            continue
        res = sources_one(animal, session)
        key = f"{animal}|{session}|proximity"
        if "test" in res:
            _log(fam, key, _aid(animal), session,
                 {"animal_id": _aid(animal), "session_id": session, "event_source": "proximity",
                  "enter_px": res["enter_px"], "exit_px": res["exit_px"], "min_apart_s": 5.0,
                  "max_opponents": 2, "time_window": list(WINDOW), "time_bin_size": BIN,
                  "n_splits": N_SPLITS, "block_s": BLOCK_S, "n_shuffles": N_PERM},
                 _summary(res["test"], {"class_counts": res["class_counts"],
                                        "scored_recovered_within_2s":
                                            res["scored_recovered_within_2s"]}),
                 res["test"]["p_population"], res["fingerprint"])
        else:
            _notebook().abandon_family_test(
                fam, key, outcome_dependent=False,
                reason=f"fewer than {MIN_EVENTS_FERAL} proximity encounters for two partners")
        _save(name, res)
        print(f"{name}: enter {res['enter_px']:.0f} px, counts {res['class_counts']}, "
              f"recovers {100 * res['scored_recovered_within_2s']:.0f}% of scored, "
              f"p {res.get('test', {}).get('p_population')}", flush=True)


def stage_power(refresh: bool) -> None:
    """Subsampling curve on rat631's hand-scored encounters. Descriptive: no family."""
    from analysis.identity_controls import identity_controls as ic
    if _load("power_rat631_20251216") is not None and not refresh:
        print("power: cached", flush=True)
        return
    lad = _load("ladder_rat631_20251216")
    if lad is None:
        raise RuntimeError("run the ladder stage first")
    from analysis.identity_controls.run_identity_controls import load_identity_session
    s = load_identity_session("631", "20251216", behavior_type="EC", max_opponents=2,
                              time_window=WINDOW, baseline_window=BASELINE)
    t, labels = np.asarray(s["event_times"]), np.asarray(s["labels"])
    X = ic.event_features(s["spike_times_list"], t, WINDOW, BIN)
    t0 = time.time()
    res = ic.subsample_power(X, labels, t, n_per_class_grid=[10, 15, 20, 30, 40, 50],
                             n_repeats=100, n_perm=200, block_s=BLOCK_S, n_splits=N_SPLITS,
                             seed=SEED)
    res.update(animal="rat631", session="20251216", class_counts=s["class_counts"])
    _save("power_rat631_20251216", res)
    print(f"power: {dict(zip(res['n_per_class_grid'], np.round(res['power'], 2)))} "
          f"({time.time() - t0:.0f} s)", flush=True)


# --------------------------------------------------------------------------
# i  depth
# --------------------------------------------------------------------------
def stage_depth(refresh: bool) -> None:
    from scipy.stats import mannwhitneyu
    if _load("depth") is not None and not refresh:
        print("depth: cached", flush=True)
        return
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import load_kilosort_data
    fam = _declare("paper fig v2, panel i: depth on the probe of identity cells",
                   [f"{a}|{s}|depth_mannwhitney" for a, s, _ in LADDER],
                   notes="Two-sided Mann-Whitney test of distance from the probe tip, published "
                         "FDR-significant identity cells vs the other quality cells of that rat.")
    fdr = pd.read_csv(REPO / "results" / "event_decoding" / "refined_fdr_opponent.csv")
    fdr["session_id"] = fdr.session_id.astype(str)
    out = {}
    for animal, session, config in LADDER:
        _notebook().assert_not_held_out(session, _aid(animal))
        dsm = DataStorageManager(_aid(animal), session, config_path=config)
        ks = load_kilosort_data(dsm.get_kilosort_path())
        ids = list(ks.ks_ids)
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].copy()
        d["depth"] = [float(ks.DV[ids.index(c)]) for c in d.cluster_id]
        sig = d.significant.to_numpy(bool)
        u = mannwhitneyu(d.depth[sig], d.depth[~sig], alternative="two-sided")
        out[animal] = {"table": d[["cluster_id", "significant", "q_value", "depth"]],
                       "p": float(u.pvalue), "n_sig": int(sig.sum()), "n": int(len(d)),
                       "median_sig": float(d.depth[sig].median()),
                       "median_other": float(d.depth[~sig].median())}
        _log(fam, f"{animal}|{session}|depth_mannwhitney", _aid(animal), session,
             {"animal_id": _aid(animal), "session_id": session, "test": "mannwhitney_two_sided",
              "cell_set": "refined_fdr_opponent.csv significant"},
             {"status": "success", "p_value": float(u.pvalue), "n_sig": int(sig.sum()),
              "n_cells": int(len(d)), "median_depth_sig": out[animal]["median_sig"],
              "median_depth_other": out[animal]["median_other"]},
             float(u.pvalue), _fingerprint(dsm), module="paper.depth_profile")
        print(f"depth {animal}: identity median {out[animal]['median_sig']:.0f} um vs "
              f"{out[animal]['median_other']:.0f} um, p {u.pvalue:.3f}", flush=True)
    _save("depth", out)


# --------------------------------------------------------------------------
STAGES = ["ladder", "time", "grouptime", "timefree", "days", "sources", "power", "depth"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--win_s", type=float, default=0.5,
                   help="time/grouptime window width (s); anything but 0.5 gets its own caches "
                        "and families")
    args = p.parse_args(argv)
    global WIN_S, WIN_TAG, WIN_NOTE
    if args.win_s != 0.5:
        unsupported = set(args.stages) - {"time", "grouptime"}
        if unsupported:
            p.error(f"--win_s applies to time and grouptime only, not {sorted(unsupported)}")
        WIN_S = float(args.win_s)
        WIN_TAG = f"_win{round(1000 * WIN_S)}ms"
        WIN_NOTE = f" [{WIN_S:g} s windows, chosen 2026-12-09 after the 0.5 s results]"
    for st in args.stages:
        print(f"=== {st} ===", flush=True)
        if st == "ladder":
            stage_ladder(args.refresh)
        elif st == "time":
            stage_time(args.refresh)
        elif st == "grouptime":
            stage_grouptime(args.refresh)
        elif st == "timefree":
            stage_timefree(args.refresh)
        elif st == "days":
            stage_days(args.refresh, args.jobs)
        elif st == "sources":
            stage_sources(args.refresh)
        elif st == "power":
            stage_power(args.refresh)
        elif st == "depth":
            stage_depth(args.refresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
