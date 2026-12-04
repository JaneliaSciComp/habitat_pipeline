"""Opponent-identity decoding for a meet-and-greet session (rat4679, 2026-10-22).

Orchestration only. The statistics come from ``analysis/identity_controls``,
and loading, schedule and visits from ``analysis/meet_and_greet``. One test
family is declared in the lab notebook before anything is computed. Each test
is logged as one iteration, and results are written to
``results/meet_and_greet/``.

Design: rat4679 meets each opponent in a ~15-min slot, and the schedule runs
through every opponent twice. Each block holds a single opponent, so a
within-block label shuffle has no freedom. The time control is cross-visit:
train on one visit, test on the other, against a null that re-pairs the
second-visit blocks with the first-visit ones.

Family (exploratory, Misha's choice 2026-12-03; SN+EC pooled; quality cells;
window -1..2 s, 0.5 s bins; 1000 permutations; seed 0):

  A   all opponents, shuffled stratified 5-fold + free shuffle   (published scheme)
  B   all opponents, visit folds + block-pairing null            (primary)
  C   B with the (-2, -1) s per-event baseline subtracted
  D   time-resolved population (PCA-10 LDA), visit folds + pairing null, max-stat
  A2  top-2 opponents, published scheme                         (merge-day setup)

Descriptive only, outside the family: top-2 cross-visit (2 pairings, so
p >= 0.5), event time alone under B's scheme, SN-only and EC-only B, a
population cross-visit confusion matrix, the standard per-cell decode dict.

    python scripts/meet_and_greet/run_meet_and_greet.py --check   # load + gates only
    python scripts/meet_and_greet/run_meet_and_greet.py           # everything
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

OUT = results_dir("meet_and_greet")
MODULE = "ephys.identity_controls"
DECLARED_BY = "Misha Proskurin (plan approved 2026-12-03; entered by Claude)"
FAMILY_NAME = ("meet-and-greet rat4679 20261022: opponent identity, cross-visit "
               "(SN+EC, exploratory)")

N_PERM = 1000
SEED = 0
WINDOW = (-1.0, 2.0)
BIN = 0.5
BASELINE = (-2.0, -1.0)
N_SPLITS = 5
T_CENTERS = np.round(np.arange(-3.0, 4.0001, 0.25), 2)
WIN_S = 0.5
N_COMPONENTS = 10
BEHAVIOR = ("SN", "EC")
RUNGS = ["A_published", "B_cross_visit", "C_cross_visit_baseline", "D_time_resolved",
         "A2_top2_published"]


# --------------------------------------------------------------------------
def _shuffled_folds(labels: np.ndarray) -> np.ndarray:
    """The published scheme's folds: StratifiedKFold(5, shuffle=True, random_state=42).

    Built here, outside ``analysis/``, for the same reason as in
    ``scripts/paper/run_controls.py``: the control module offers only
    time-aware folds (HZ-STAT-005), and rung A exists to reproduce the
    published scheme as a reference.
    """
    from sklearn.model_selection import StratifiedKFold
    folds = np.zeros(len(labels), int)
    n = min(N_SPLITS, int(np.unique(labels, return_counts=True)[1].min()))
    for k, (_, test) in enumerate(StratifiedKFold(n, shuffle=True, random_state=42)
                                  .split(np.zeros(len(labels)), labels)):
        folds[test] = k
    return folds


def _slim(test: dict) -> dict:
    return {k: v for k, v in test.items() if k != "null_per_cell"}


def _summary(test: dict, extra: dict | None = None) -> dict:
    out = {k: test.get(k) for k in ("observed_score", "null_mean", "null_sd", "effect", "z",
                                    "p_population", "n_cells_above_null95", "p_n_cells_above",
                                    "n_perm", "n_events", "n_cells", "class_counts",
                                    "p_floor", "resolvable")}
    out["null_ci"] = [float(x) for x in np.asarray(test.get("null_ci", [np.nan, np.nan]))]
    out["p_value"] = test.get("p_population")
    out["status"] = "success"
    out.update(extra or {})
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _rank_corr_of_visit_orders(schedule, classes) -> float:
    """Spearman correlation between the opponents' first- and second-visit slot order."""
    from scipy.stats import spearmanr
    sch = schedule[schedule["opponent"].isin(classes)]
    r1 = sch[sch.visit == 1].set_index("opponent")["slot"].rank()
    r2 = sch[sch.visit == 2].set_index("opponent")["slot"].rank()
    return float(spearmanr(r1[sorted(classes)], r2[sorted(classes)]).statistic)


def _population_cross_visit_confusion(spikes, t, labels, visit):
    """Descriptive: PCA-10 + LDA on each cell's mean rate in [0, 2] s, cross-visit.

    Returns ``(classes, confusion counts (true x predicted), balanced accuracy)``.
    """
    from analysis.identity_controls import identity_controls as ic
    X = ic.event_features(spikes, t, (0.0, 2.0), 2.0, standardize=False)[:, :, 0]
    classes, y = np.unique(labels, return_inverse=True)
    folds = ic.visit_folds(visit)
    pred = np.empty_like(y)
    for f in (0, 1):
        tr, te = folds != f, folds == f
        Ztr, Zte = ic._pca_project(X[tr], X[te], N_COMPONENTS)
        pred[te] = ic._lda_fit_predict(Ztr[:, None, :], y[tr], Zte[:, None, :],
                                       len(classes))[0]
    conf = np.zeros((len(classes), len(classes)), int)
    np.add.at(conf, (y, pred), 1)
    bacc = float(np.mean([conf[k, k] / conf[k].sum() for k in range(len(classes))]))
    return classes, conf, bacc


# --------------------------------------------------------------------------
def load(args, ks_data=None, **kw):
    from analysis.meet_and_greet.meet_and_greet import load_meet_and_greet_session
    return load_meet_and_greet_session(args.root, args.animal_id, behavior_type=BEHAVIOR,
                                       time_window=WINDOW, baseline_window=BASELINE,
                                       ks_data=ks_data, **kw)


def report_gates(s: dict, tag: str) -> dict:
    m = s["sync"].mapping
    g = {
        "selection": tag,
        "sync": {k: m[k] for k in ("slope", "n_matches", "n_inliers", "residual_ms_median",
                                   "residual_ms_max", "inlier_span_ephys_s",
                                   "pulse_clock_offset")},
        "n_event_rows": s["n_event_rows"],
        "n_events": int(len(s["event_times"])),
        "n_events_dropped_outside_ephys_range": s["n_events_dropped_outside_ephys_range"],
        "dropped_thin_visit": s["dropped_thin_visit"],
        "n_quality_cells": s["n_quality_cells"],
        "n_good_clusters": int(len(s["ks_data"].ks_ids)),
        "ephys_time_range": s["ephys_time_range"],
        "frac_in_slot": s["frac_in_slot"],
        "frac_in_scheduled_slot": s["frac_in_scheduled_slot"],
        "events_per_visit": s["events_per_visit"],
        "class_counts": s["class_counts"],
    }
    print(json.dumps(_jsonable(g), indent=1), flush=True)
    return g


def main(argv=None) -> int:
    from analysis.meet_and_greet.meet_and_greet import DEFAULT_ANIMAL, DEFAULT_ROOT
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--animal_id", default=DEFAULT_ANIMAL)
    p.add_argument("--check", action="store_true", help="load and print the gates only")
    p.add_argument("--n_perm", type=int, default=N_PERM)
    p.add_argument("--no_log", action="store_true", help="do not write to the lab notebook")
    args = p.parse_args(argv)

    t_start = time.time()
    # rat4673's second visit falls after the recording ends (2 events survive), so a class
    # thin in either visit is dropped. That rests on event counts, fixed before any decoding.
    s = load(args, on_thin_visit="drop")
    s2 = load(args, ks_data=s["ks_data"], max_opponents=2)
    gates = {"all": report_gates(s, "all opponents"), "top2": report_gates(s2, "top-2 opponents")}
    print(f"loaded in {time.time() - t_start:.0f} s", flush=True)
    if args.check:
        return 0

    from analysis.identity_controls import identity_controls as ic
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook

    session = s["recording_id"]
    rat = f"rat{s['animal_id']}"
    nb = None if args.no_log else LabNotebook()
    fp = fingerprint_session(kilosort_path=s["paths"]["kilosort"],
                             event_paths=[s["paths"]["events"], s["paths"]["sync"],
                                          s["paths"]["schedule"]])
    fam = None
    if nb is not None:
        famobj = nb.get_or_create_test_family(
            FAMILY_NAME, notes="Statistic: mean over quality cells of pooled out-of-fold "
                               f"balanced accuracy (D: min max-stat p over windows); "
                               f"{args.n_perm} permutations per test. Events file outside a "
                               "date-named directory (HZ-DATA-007 exception, named by Misha).")
        fam = famobj.id
        if nb.family_denominator(fam)["n_declared"] == 0:
            nb.declare_family_tests(fam, [f"{rat}|{session}|{r}" for r in RUNGS],
                                    declared_by=DECLARED_BY)
            print(f"declared family {fam}: {len(RUNGS)} tests", flush=True)
        for k in s["dropped_thin_visit"]:
            print(f"  note: {k} excluded (thin visit, outcome-independent)", flush=True)

    common = {"animal_id": s["animal_id"], "session_id": session, "behavior_type": list(BEHAVIOR),
              "time_window": list(WINDOW), "time_bin_size": BIN, "n_shuffles": args.n_perm,
              "seed": SEED, "events_file": s["paths"]["events"], "sync_file": s["paths"]["sync"],
              "events_file_exception": "HZ-DATA-007: file named by Misha 2026-12-03",
              "n_event_rows": s["n_event_rows"],
              "excluded_opponents": sorted(s["dropped_thin_visit"]),
              "exclusion_reason": "fewer than 5 events in one visit (recording ended); "
                                  "outcome-independent"}

    def log(key, params, summary, p_value):
        if nb is None:
            return None
        it = nb.log_iteration(MODULE, {**common, **params}, summary, animal_id=s["animal_id"],
                              session_id=session, test_family_id=fam, seed=SEED,
                              dataset_fingerprint=fp[0], fingerprint_method=fp[1])
        nb.record_family_test(fam, f"{rat}|{session}|{key}", iteration_id=it.id,
                              p_value=None if p_value is None else float(p_value))
        return it.id

    spikes, t = s["spike_times_list"], np.asarray(s["event_times"])
    labels, visit = np.asarray(s["labels"]), np.asarray(s["visit"])
    X = ic.event_features(spikes, t, WINDOW, BIN)
    Xb = ic.event_features(spikes, t, WINDOW, BIN, baseline_window=BASELINE)
    f_shuf, f_visit = _shuffled_folds(labels), ic.visit_folds(visit)
    p_free = ic.free_label_permutations(labels, args.n_perm, seed=SEED)
    p_pair = ic.block_pairing_permutations(labels, visit, args.n_perm, seed=SEED)
    res = {"gates": gates, "classes": sorted(set(labels)), "rungs": {}, "descriptive": {},
           "pairing_capacity": ic.pairing_capacity(labels, visit, args.n_perm),
           "visit_order_rank_corr": _rank_corr_of_visit_orders(s["schedule"], set(labels)),
           "schedule": s["schedule"], "event_times": t, "labels": labels, "visit": visit,
           "cluster_ids": s["cluster_ids"], "family_id": fam, "fingerprint": fp}

    def run_rung(key, Xr, lab, folds, perms, rearr=True, params=None):
        t0 = time.time()
        r = ic.label_permutation_test(Xr, lab, folds, perms, require_rearrangement=rearr)
        res["rungs"][key] = r
        print(f"{key:24s} score {r['observed_score']:.4f}  null {r['null_mean']:.4f} "
              f"[{r['null_ci'][0]:.4f}, {r['null_ci'][1]:.4f}]  p {r['p_population']:.4f}  "
              f"cells>null95 {r['n_cells_above_null95']}/{r['n_cells']} "
              f"(p {r['p_n_cells_above']:.4f})  {time.time() - t0:.0f} s", flush=True)
        log(key, params or {}, _summary(r, {"rung": key}), r["p_population"])

    run_rung("A_published", X, labels, f_shuf, p_free,
             params={"rung": "A_published", "folds": "StratifiedKFold(5, shuffle, 42)",
                     "null": "free"})
    run_rung("B_cross_visit", X, labels, f_visit, p_pair, rearr=False,
             params={"rung": "B_cross_visit", "folds": "visit", "null": "block_pairing"})
    run_rung("C_cross_visit_baseline", Xb, labels, f_visit, p_pair, rearr=False,
             params={"rung": "C_cross_visit_baseline", "folds": "visit",
                     "null": "block_pairing", "baseline_window": list(BASELINE)})

    # D. time-resolved population decode: needs events padded to the widest window
    pad = (float(T_CENTERS[0] - WIN_S / 2), float(T_CENTERS[-1] + WIN_S / 2))
    lo, hi = s["ephys_time_range"]
    ok = (t + pad[0] >= lo) & (t + pad[1] <= hi)
    t0 = time.time()
    rd = ic.time_resolved_population_test(
        spikes, t[ok], labels[ok], ic.visit_folds(visit[ok]),
        ic.block_pairing_permutations(labels[ok], visit[ok], args.n_perm, seed=SEED),
        T_CENTERS, win_s=WIN_S, n_components=N_COMPONENTS)
    res["rungs"]["D_time_resolved"] = rd
    pD = float(np.min(rd["p_max"]))
    best = int(np.argmax(rd["observed"]))
    print(f"D_time_resolved          peak {rd['observed'][best]:.4f} at {T_CENTERS[best]} s, "
          f"min max-stat p {pD:.4f}, {int(np.sum(rd['p_max'] < 0.05))} windows < .05  "
          f"({time.time() - t0:.0f} s)", flush=True)
    log("D_time_resolved",
        {"rung": "D_time_resolved", "t_centers": [float(x) for x in T_CENTERS], "win_s": WIN_S,
         "n_components": N_COMPONENTS, "folds": "visit", "null": "block_pairing"},
        {"status": "success", "p_value": pD, "min_p_max": pD, "n_events": int(ok.sum()),
         "peak_balanced_accuracy": float(rd["observed"][best]),
         "peak_time_s": float(T_CENTERS[best]),
         "n_windows_p_max_lt_05": int(np.sum(rd["p_max"] < 0.05)),
         "chance": 1.0 / len(set(labels))}, pD)

    # A2. top-2, published scheme
    t2, l2, v2 = (np.asarray(s2["event_times"]), np.asarray(s2["labels"]),
                  np.asarray(s2["visit"]))
    X2 = ic.event_features(s2["spike_times_list"], t2, WINDOW, BIN)
    run_rung("A2_top2_published", X2, l2, _shuffled_folds(l2),
             ic.free_label_permutations(l2, args.n_perm, seed=SEED),
             params={"rung": "A2_top2_published", "max_opponents": 2,
                     "folds": "StratifiedKFold(5, shuffle, 42)", "null": "free"})

    # ---------------- descriptive, outside the family ----------------
    d = res["descriptive"]
    # top-2 cross-visit: both possible pairings
    sc_true = float(np.mean(ic.per_cell_scores(X2, l2, ic.visit_folds(v2))))
    swapped = l2.copy()
    names = sorted(set(l2))
    swap = {names[0]: names[1], names[1]: names[0]}
    swapped[v2 == 2] = [swap[x] for x in l2[v2 == 2]]
    sc_swap = float(np.mean(ic.per_cell_scores(X2, swapped, ic.visit_folds(v2))))
    d["top2_cross_visit"] = {"observed_score": sc_true, "swapped_pairing_score": sc_swap,
                             "n_pairings": 2, "p_floor": 0.5,
                             "note": "2 pairings only: cannot reject at any effect size"}
    print(f"top-2 cross-visit (descriptive): {sc_true:.4f} v swapped pairing {sc_swap:.4f}",
          flush=True)
    # event time alone under B's scheme
    z = (t - t.mean()) / t.std()
    d["time_only"] = _summary(_slim(ic.label_permutation_test(
        z[:, None, None], labels, f_visit, p_pair, require_rearrangement=False)))
    print(f"time alone, B scheme: score {d['time_only']['observed_score']:.4f} "
          f"p {d['time_only']['p_value']:.4f}", flush=True)
    # event type (SN v EC) and duration: an opponent's two visits can share a type mix, so a
    # cell coding the action would pass B. Type/duration alone under B's scheme, and B with
    # every feature residualised on type (label-free with respect to identity).
    ev = s["behavior_data"].events_data
    typ_by_t = dict(zip(ev["ts_start_ephys"].to_numpy(float), ev["type"].astype(str)))
    etype = np.array([typ_by_t[x] for x in t])
    dur = np.asarray(s["event_end_times"]) - t
    C = np.column_stack([(etype == "EC").astype(float), np.log1p(dur)])
    C = (C - C.mean(0)) / np.where(C.std(0) > 0, C.std(0), 1.0)
    d["type_mix_per_block"] = {f"{k}|v{vi}": {bt: int(np.sum((labels == k) & (visit == vi)
                                                           & (etype == bt)))
                                             for bt in BEHAVIOR}
                               for k in sorted(set(labels)) for vi in (1, 2)}
    d["type_duration_only"] = _summary(_slim(ic.label_permutation_test(
        C[:, None, :], labels, f_visit, p_pair, require_rearrangement=False)))
    print(f"type+duration alone, B scheme: score {d['type_duration_only']['observed_score']:.4f}"
          f" p {d['type_duration_only']['p_value']:.4f}", flush=True)
    D1 = np.column_stack([np.ones(len(t)), C])                # intercept, is_EC, log duration
    flat = X.reshape(len(t), -1)
    beta, *_ = np.linalg.lstsq(D1, flat, rcond=None)
    Xr = ic.standardize_features((flat - D1 @ beta).reshape(X.shape))
    rr = ic.label_permutation_test(Xr, labels, f_visit, p_pair, require_rearrangement=False,
                                   keep_null_per_cell=False)
    d["B_type_duration_residualised"] = _summary(rr)
    print(f"B, features residualised on type + duration: score {rr['observed_score']:.4f} "
          f"null {rr['null_mean']:.4f} p {rr['p_population']:.4f}", flush=True)

    # behaviour-type sensitivity (B scheme)
    from analysis.meet_and_greet.meet_and_greet import load_meet_and_greet_session
    for bt in ("SN", "EC"):
        try:
            sb = load_meet_and_greet_session(args.root, args.animal_id, behavior_type=bt,
                                             time_window=WINDOW, baseline_window=BASELINE,
                                             ks_data=s["ks_data"], on_thin_visit="drop")
        except Exception as exc:  # noqa: BLE001 - descriptive only
            d[f"B_{bt}_only"] = {"status": "failed", "error": str(exc)}
            print(f"B {bt} only: {exc}", flush=True)
            continue
        lb, vb = np.asarray(sb["labels"]), np.asarray(sb["visit"])
        rb = ic.label_permutation_test(
            ic.event_features(sb["spike_times_list"], np.asarray(sb["event_times"]), WINDOW, BIN),
            lb, ic.visit_folds(vb), ic.block_pairing_permutations(lb, vb, args.n_perm, SEED),
            require_rearrangement=False, keep_null_per_cell=False)
        d[f"B_{bt}_only"] = _summary(rb, {"excluded": sorted(sb["dropped_thin_visit"])})
        print(f"B {bt} only: score {rb['observed_score']:.4f} null {rb['null_mean']:.4f} "
              f"p {rb['p_population']:.4f} (n={rb['n_events']}, classes={len(set(lb))})",
              flush=True)
    classes, conf, bacc = _population_cross_visit_confusion(spikes, t, labels, visit)
    d["population_confusion"] = {"classes": list(classes), "confusion": conf,
                                 "balanced_accuracy": bacc}
    print(f"population cross-visit confusion (descriptive): balanced accuracy {bacc:.3f}",
          flush=True)

    if nb is not None:
        fdr = nb.family_fdr(fam)
        res["family_fdr"] = {"n_tests_for_correction": fdr["n_tests_for_correction"],
                             "per_test": fdr["per_test"]}
        print(f"family {fam}: m = {fdr['n_tests_for_correction']}; " + ", ".join(
            f"{k.split('|')[-1]} q {v['q_value']:.4f}" for k, v in fdr["per_test"].items()),
            flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{rat}_{session}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    summary = {"gates": gates, "pairing_capacity": res["pairing_capacity"],
               "visit_order_rank_corr": res["visit_order_rank_corr"],
               "rungs": {k: (_summary(_slim(v)) if "observed_score" in v else
                             {"peak": float(np.max(v["observed"])), "min_p_max": float(np.min(v["p_max"]))})
                         for k, v in res["rungs"].items()},
               "descriptive": {k: v for k, v in d.items() if k != "population_confusion"},
               "population_confusion": d["population_confusion"],
               "family_fdr": res.get("family_fdr"), "family_id": fam}
    (OUT / f"{rat}_{session}_summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    print(f"wrote {OUT} ({time.time() - t_start:.0f} s total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
