"""Recording-stability QA over the share: per-cell slow drift, Fano decomposition,
Kilosort probe motion, and per-spike amplitude/position on the merge day.

Stages (each caches per recording under ``results/unit_stability/cache/`` and
resumes; delete a cache file to recompute it):

``spikes``    every loadable animal-recording of ``--cohort`` (default cohort7).
              Cohort 7: the session index
              (``.gui_cache/session_browser/index_cohort7.pkl``, the same list
              ``scripts/paper/quality_metrics.py`` uses). Cohort 9 (added
              2026-12-03): no session index, so every animal-recording with
              ``spike_times.npy`` and a ``*.timestamps.dat`` beside
              ``kilosort4/``, the rule ``quality_metrics.py --cohort cohort9``
              uses. Spike times only, plus ``ops.npy`` for the drift trace.
              Per cell this includes the raw and drift-detrended Fano factor at
              0.5, 10 and 60 s (``ff_raw_<b>`` / ``ff_detr_<b>``, see
              ``unit_stability.detrended_fano``). **Includes the cohort-7
              held-out days (Dec 12, 15, 19, 22) for QA only** (Misha,
              2026-12-02): no event labels are read for any recording in this
              stage. Cohort 9 has no reservations. Writes
              ``stability_spikes_<cohort>.pkl``.
``deep``      the five merge-day recordings (rat631/rat630 on 20251216,
              rat4678/rat4679/rat5675 on 20260929): per-spike ``amplitudes.npy``
              and ``spike_positions.npy`` for the quality cells.
``confound``  rat631 and rat630 on 20251216: joins the cached identity-decoding
              ladder (``results/paper/data/controls/ladder_*.pkl``: per-cell
              accuracy, encounter times and partners) with the stability metrics.
              Descriptive only; the decoder is not re-run and no new p-value on
              identity is produced.

Not logged to the lab notebook: like ``quality_metrics.py`` this is unit QA,
not a hypothesis test.

    python -m analysis.unit_stability.run_unit_stability --stage spikes [--cohort cohort9]
    python -m analysis.unit_stability.run_unit_stability --stage deep [--animal 631 --session 20251216]
    python -m analysis.unit_stability.run_unit_stability --stage confound
"""

from __future__ import annotations

import argparse
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from analysis._paths import REPO_ROOT, results_dir
from analysis.unit_stability import unit_stability as us

OUT = results_dir("unit_stability")
CACHE = OUT / "cache"
HELD_OUT_DAYS = ("20251212", "20251215", "20251219", "20251222")   # reserved 2026-11-30
MERGE_DAY = [("rat631", "20251216"), ("rat630", "20251216"),
             ("rat4678", "20260929"), ("rat4679", "20260929"), ("rat5675", "20260929")]
CONFOUND_RATS = [("rat631", "20251216"), ("rat630", "20251216")]
COHORT_CONFIGS = {"cohort7": None, "cohort9": "config/cohort9_paths.json"}
LADDER = REPO_ROOT / "results" / "paper" / "data" / "controls" / "ladder_{animal}_{session}.pkl"
DSHIFT_DECIMATE = 10                                # keep every 10th 2-s batch (20 s) for plots

logger = logging.getLogger(__name__)

# A cached spikes pkl without these columns predates them and is recomputed.
REQUIRED_COLUMNS = tuple(f"ff_{k}_{b:g}" for b in us.FANO_WINDOWS for k in ("raw", "detr"))
SCALARS = ("rho", "rho_p", "log2_half", "log2_maxmin", "slow_cv", "disp_chi2", "disp_p",
           "first_frac", "last_frac", "max_gap_s", "dropout_frac")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def cohort_recordings(cohort: str = "cohort7") -> List[Tuple[str, str]]:
    """(animal, recording) pairs that load: the session index for cohort 7, files otherwise."""
    if cohort == "cohort7":
        return cohort7_recordings()
    from ingestion.data_paths import get_animals_and_sessions
    df = get_animals_and_sessions(config_path=str(REPO_ROOT / COHORT_CONFIGS[cohort]))
    out = []
    for _, r in df.iterrows():
        ks = Path(r.kilosort_path)
        if (ks / "spike_times.npy").exists() and any(ks.parent.glob("*.timestamps.dat")):
            out.append((r.animal, r.recording_id))
    return sorted(out, key=lambda x: (x[1], x[0]))


def cohort7_recordings() -> List[Tuple[str, str]]:
    """(animal, recording) pairs the cohort-7 session index marks loadable."""
    with open(REPO_ROOT / ".gui_cache" / "session_browser" / "index_cohort7.pkl", "rb") as fh:
        idx = pickle.load(fh)
    out = [(a["animal"], rec) for rec, det in idx["details"].items()
           for a in det.get("animals") or [] if a.get("loadable")]
    return sorted(out, key=lambda x: (x[1], x[0]))


def _open(animal: str, session: str, config: str | None = None):
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import _locate_ks_folder, load_kilosort_data
    dsm = DataStorageManager(animal.replace("rat", ""), session, config_path=config)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    ks_folder = _locate_ks_folder(Path(dsm.get_kilosort_path()))
    return dsm, ks, ks_folder


def _drift(ks_folder: Path) -> Dict[str, object]:
    """Kilosort's drift trace on the ephys clock, decimated, plus its summary."""
    try:
        ops = us.load_ops(ks_folder)
        t = us.batch_times(ks_folder, ops)
        d = np.asarray(ops["dshift"], dtype=float)
        trace = d.mean(axis=1) if d.ndim == 2 else d
        return {"t": t[::DSHIFT_DECIMATE], "dshift": trace[::DSHIFT_DECIMATE],
                "summary": us.drift_summary(d), "nblocks": ops.get("nblocks"),
                "batch_size": ops.get("batch_size")}
    except Exception as exc:                              # noqa: BLE001 - recorded, not fatal
        return {"error": repr(exc), "summary": us.drift_summary(np.array([]))}


# ---------------------------------------------------------------------------
# Stage: spikes
# ---------------------------------------------------------------------------

def spikes_one(animal: str, rec: str, cohort: str = "cohort7") -> Dict[str, object]:
    cfg = COHORT_CONFIGS[cohort]
    dsm, ks, ks_folder = _open(animal, rec, str(REPO_ROOT / cfg) if cfg else None)
    res = ks.filter_cells_by_firing_patterns()
    passed = {int(c) for c in res["passed_clusters"]}
    window = ks.quality_ephys_window()
    if not window[1] > window[0]:
        raise RuntimeError("no quality cells")
    rows, q_rates, q_ids = [], [], []
    centers = None
    for i, cid in enumerate(ks.ks_ids):
        st = np.asarray(ks.spike_times_by_cell[i], dtype=float)
        d = us.rate_drift_stats(st, window)
        dec = us.fano_decomposition(st, window, bin_s=0.5)
        dec1 = us.fano_decomposition(st, window, bin_s=1.0)
        curve = us.fano_curve(st, window)
        row = {"cohort": cohort, "animal": animal, "recording": rec, "date": rec[:8], "cluster_id": int(cid),
               "quality": int(cid) in passed, "held_out_day": rec[:8] in HELD_OUT_DAYS,
               "depth": float(ks.DV[i]) if ks.DV is not None and len(ks.DV) > i else np.nan,
               "window_lo": window[0], "window_hi": window[1], "window_s": window[1] - window[0],
               "rate_window": d["n_spikes_window"] / (window[1] - window[0])}
        row.update({k: d[k] for k in SCALARS})
        row.update({"fano_global_05": dec["fano_global"], "fano_local_05": dec["fano_local"],
                    "slow_frac_05": dec["slow_frac"], "fano_global_1": dec1["fano_global"],
                    "fano_local_1": dec1["fano_local"], "slow_frac_1": dec1["slow_frac"]})
        row.update({f"fano_c_{b:g}": v for b, v in zip(us.FANO_CURVE_BINS, curve)})
        row.update(us.fano_windows(st, window))
        rows.append(row)
        if int(cid) in passed:
            q_rates.append(d["rates"])
            q_ids.append(int(cid))
            centers = d["centers"]
    table = pd.DataFrame(rows)
    pop = us.population_stability(np.vstack(q_rates), centers) if len(q_ids) >= 2 else None
    if pop is not None:
        m = table.cluster_id.isin(q_ids)
        order = {c: j for j, c in enumerate(q_ids)}
        j = table.loc[m, "cluster_id"].map(order).to_numpy()
        table.loc[m, "pc1_loading"] = pop["loadings"][j]
        table.loc[m, "resid_rho"] = pop["resid_rho"][j]
    return {"table": table, "window": window, "quality_ids": q_ids, "centers": centers,
            "rates": np.vstack(q_rates) if q_rates else None, "population": pop,
            "drift": _drift(ks_folder), "recording_id": dsm.recording_id,
            "n_clusters": len(ks.ks_ids)}


def stage_spikes(only: List[Tuple[str, str]] | None = None, cohort: str = "cohort7") -> None:
    todo = only or cohort_recordings(cohort)
    note = " (held-out days included, QA only)" if cohort == "cohort7" else ""
    print(f"{len(todo)} {cohort} animal-recordings{note}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    tables, extras, failed = [], {}, []
    for k, (animal, rec) in enumerate(todo):
        f = CACHE / f"spikes_{animal}_{rec}.pkl"
        t0 = time.time()
        one, how = None, ""
        if f.exists():
            with open(f, "rb") as fh:
                one = pickle.load(fh)
            how = "cached"
            if not set(REQUIRED_COLUMNS) <= set(one["table"].columns):
                one, how = None, "stale cache"
        if one is None:
            try:
                one = spikes_one(animal, rec, cohort)
            except Exception as exc:                      # noqa: BLE001 - report and continue
                failed.append((animal, rec, repr(exc)))
                print(f"[{k + 1}/{len(todo)}] {animal} {rec}: FAILED {exc!r}", flush=True)
                continue
            with open(f, "wb") as fh:
                pickle.dump(one, fh)
            how = f"{time.time() - t0:.0f} s" + (", cache upgraded" if how == "stale cache" else "")
        tables.append(one["table"])
        extras[(animal, rec)] = {key: one[key] for key in one if key != "table"}
        tq = one["table"][one["table"].quality]
        ds = one["drift"]["summary"]
        print(f"[{k + 1}/{len(todo)}] {animal} {rec}: {len(tq)} quality, "
              f"median slow_frac(1 s) {tq.slow_frac_1.median():.2f}, "
              f"dshift range {ds['range_um']:.0f} um ({how})", flush=True)
    if only is not None:
        return                                            # a subset never overwrites the aggregate
    out = {"table": pd.concat(tables, ignore_index=True), "recordings": extras, "failed": failed,
           "cohort": cohort, "win_s": us.WIN_S, "fano_curve_bins": us.FANO_CURVE_BINS,
           "fano_windows": us.FANO_WINDOWS, "detrend_s": us.DETREND_S,
           "held_out_days_included": HELD_OUT_DAYS if cohort == "cohort7" else ()}
    agg = OUT / f"stability_spikes_{cohort}.pkl"
    with open(agg, "wb") as fh:
        pickle.dump(out, fh)
    print(f"wrote {agg}; {len(failed)} failed", flush=True)


# ---------------------------------------------------------------------------
# Stage: deep
# ---------------------------------------------------------------------------

def deep_one(animal: str, session: str) -> Dict[str, object]:
    from analysis.event_decoding.plot_decoding_accuracy_violins import resolve_cohort_config
    dsm, ks, ks_folder = _open(animal, session, resolve_cohort_config(session, None))
    qids, qspikes = ks.get_filtered_cells_spike_times()
    qids = [int(c) for c in qids]
    window = ks.quality_ephys_window()
    t0 = time.time()
    per = us.load_per_spike(ks_folder, qids)
    print(f"  per-spike arrays read in {time.time() - t0:.0f} s", flush=True)
    rows, traces, mismatched = [], {}, []
    for cid, st in zip(qids, qspikes):
        p = per[cid]
        if len(p["t"]) != len(st) or not np.allclose(p["t"], st):
            mismatched.append(cid)                       # stale pkl: see CLAUDE.md, no staleness check
        a = us.amplitude_stability(p["t"], p["amp"], p["y"], window)
        d = us.rate_drift_stats(p["t"], window)
        rows.append({"animal": animal, "recording": dsm.recording_id, "cluster_id": cid,
                     "n_spikes": len(p["t"]), "rate_log2_half": d["log2_half"], "rate_rho": d["rho"],
                     "slow_cv": d["slow_cv"], "amp_log2_half": a["amp_log2_half"],
                     "amp_rho": a["amp_rho"], "amp_range_pct": a["amp_range_pct"],
                     "pos_change_um": a["pos_change_um"], "pos_range_um": a["pos_range_um"],
                     "cutoff_median": a["cutoff_median"], "cutoff_max": a["cutoff_max"],
                     "last_frac": d["last_frac"], "first_frac": d["first_frac"]})
        traces[cid] = {"centers": a["centers"], "amp_median": a["amp_median"],
                       "y_median": a["y_median"], "cutoff": a["cutoff"], "rates": d["rates"]}
    if mismatched:
        print(f"  WARNING: {len(mismatched)} cells differ between the cached pkl and the raw "
              f"spike files (first: {mismatched[:5]})", flush=True)
    return {"table": pd.DataFrame(rows), "traces": traces, "window": window,
            "drift": _drift(ks_folder), "mismatched": mismatched, "recording_id": dsm.recording_id}


def stage_deep(only: List[Tuple[str, str]] | None = None) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for animal, session in only or MERGE_DAY:
        f = CACHE / f"deep_{animal}_{session}.pkl"
        if f.exists():
            print(f"{animal} {session}: cached", flush=True)
            continue
        print(f"{animal} {session}: reading per-spike arrays from the share ...", flush=True)
        t0 = time.time()
        one = deep_one(animal, session)
        with open(f, "wb") as fh:
            pickle.dump(one, fh)
        t = one["table"]
        print(f"{animal} {one['recording_id']}: {len(t)} quality cells, median |amp log2 half| "
              f"{t.amp_log2_half.abs().median():.2f}, median |pos change| "
              f"{t.pos_change_um.abs().median():.1f} um, dshift range "
              f"{one['drift']['summary']['range_um']:.0f} um ({time.time() - t0:.0f} s)", flush=True)
    frames = []
    for animal, session in MERGE_DAY:
        f = CACHE / f"deep_{animal}_{session}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                frames.append(pickle.load(fh)["table"])
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(OUT / "stability_deep_merge_day.csv", index=False)


# ---------------------------------------------------------------------------
# Stage: confound (descriptive)
# ---------------------------------------------------------------------------

def stage_confound() -> None:
    from scipy import stats
    out = {}
    for animal, session in CONFOUND_RATS:
        with open(str(LADDER).format(animal=animal, session=session), "rb") as fh:
            lad = pickle.load(fh)
        cids = [int(c) for c in lad["cluster_ids"]]
        acc = np.asarray(lad["rungs"]["published"]["observed_per_cell"], dtype=float)
        if len(acc) != len(cids):
            raise RuntimeError(f"{animal}: {len(acc)} accuracies for {len(cids)} cells")
        sp_file = sorted(CACHE.glob(f"spikes_{animal}_{session}_*.pkl"))
        if not sp_file:
            raise FileNotFoundError(f"run --stage spikes for {animal} {session} first")
        with open(sp_file[0], "rb") as fh:
            sp = pickle.load(fh)
        deep_f = CACHE / f"deep_{animal}_{session}.pkl"
        deep = pickle.load(open(deep_f, "rb")) if deep_f.exists() else None
        t = pd.DataFrame({"cluster_id": cids, "accuracy": acc})
        t = t.merge(sp["table"], on="cluster_id", how="left")
        if deep is not None:
            t = t.merge(deep["table"][["cluster_id", "amp_log2_half", "pos_change_um",
                                       "cutoff_max", "amp_rho"]], on="cluster_id", how="left")
        ev = np.asarray(lad["event_times"], dtype=float)
        lab = np.asarray(lad["labels"]).astype(str)
        partners = sorted(set(lab))
        pop = sp["population"]
        pc1_at = np.interp(ev, sp["centers"], pop["pc1"]) if pop is not None else np.full(len(ev), np.nan)
        lo, hi = sp["window"]
        summary = {
            "n_cells": len(cids), "n_events": len(ev), "window": (lo, hi),
            "partners": partners,
            "median_event_time_frac": {p: float(np.median((ev[lab == p] - lo) / (hi - lo)))
                                       for p in partners},
            "first_half_counts": lad.get("first_half"), "second_half_counts": lad.get("second_half"),
            "pc1_at_events": {p: float(np.mean(pc1_at[lab == p])) for p in partners},
            "pc1_explained": None if pop is None else float(pop["explained"][0]),
            "pc1_rho_time": None if pop is None else float(pop["pc1_rho"]),
        }
        # Descriptive: do the cells that "decode" partner best drift most?
        for col in ("log2_half", "slow_frac_1", "slow_cv", "amp_log2_half", "pos_change_um"):
            if col in t:
                x = t[col].abs() if col in ("log2_half", "amp_log2_half", "pos_change_um") else t[col]
                ok = np.isfinite(x) & np.isfinite(t.accuracy)
                summary[f"spearman_acc_vs_{col}"] = (float(stats.spearmanr(t.accuracy[ok], x[ok])[0])
                                                     if ok.sum() > 3 else np.nan)
        # Time alone as a per-cell "decoder" of partner: event-time rank AUC.
        y = (lab == partners[1]).astype(int)
        summary["auc_partner_from_event_time"] = float(
            stats.mannwhitneyu(ev[y == 1], ev[y == 0]).statistic / (y.sum() * (1 - y).sum()))
        out[animal] = {"table": t, "summary": summary, "event_times": ev, "labels": lab,
                       "centers": sp["centers"], "pc1": None if pop is None else pop["pc1"],
                       "pop_rate": None if pop is None else pop["pop_rate"],
                       "drift": sp["drift"]}
        print(f"{animal}: {summary}", flush=True)
    with open(OUT / "stability_confound_20251216.pkl", "wb") as fh:
        pickle.dump(out, fh)
    print(f"wrote {OUT / 'stability_confound_20251216.pkl'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("spikes", "deep", "confound"), required=True)
    ap.add_argument("--cohort", choices=sorted(COHORT_CONFIGS), default="cohort7",
                    help="spikes stage only (default cohort7)")
    ap.add_argument("--animal", help="e.g. 631 (restricts spikes/deep to one animal)")
    ap.add_argument("--session", help="recording id or date (with --animal)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    only = None
    if args.animal:
        if not args.session:
            ap.error("--animal needs --session")
        animal = args.animal if args.animal.startswith("rat") else f"rat{args.animal}"
        only = [(animal, args.session)]
    if args.stage == "spikes":
        if only:
            recs = [r for r in cohort_recordings(args.cohort)
                    if r[0] == only[0][0] and r[1].startswith(only[0][1])]
            only = recs or only
        stage_spikes(only, args.cohort)
    elif args.stage == "deep":
        stage_deep(only)
    else:
        stage_confound()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
