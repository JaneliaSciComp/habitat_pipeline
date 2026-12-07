#!/usr/bin/env python3
"""Part 3 extensions (decisions 2026-12-07, after the family-23 checkpoint).

Three declared families and one undeclared exploration, all on top of
``run_manifolds`` (same units, tiers, movement regression and statistic):

``f24``  centred response window ``[-0.5, 0.5)`` s against the same ``[-2, -1)``
         baseline, merge day, five rats; the same cells, inclusion rules and network
         test as family 23. The window came from looking at the family-23 time
         courses, which is why it is a separate family.
``f25``  movement-matched controls, cohort 9 (IMU), window ``[0, 1)``. Each event is
         compared with ``MATCH_K`` control times matched on log IMU VeDBA and gyro
         magnitude in ``[-2,-1)``, ``[0,0.5)`` and ``[0.5,1)`` (nearest neighbours, z
         scored by the candidate pool, without replacement, within
         ``MATCH_MAX_DT_S`` of the event, away from the focal rat's scored events).
         Signal: raw rates (the matching is the movement control). Null: matched-set
         permutation. Matches are made in the declare stage, before any neural test.
``f26``  FERAL multi-day, rats 631 and 630: every non-held-out recording of Part 2,
         FERAL reciprocal events (``encounter`` = EC, ``agonistic`` = F/C/PS, focal in
         either role; SN and D are excluded as mostly false positives), APT speed
         movement regression per recording. Units of all included recordings are
         pooled, rate strata within recording; null = independent circular shifts
         per recording, combined draw by draw.
``x5675`` exploration, not declared: rat5675's agonistic events split by type and
         focal role; uncorrected p, labelled exploratory everywhere.

Stages: ``events`` (cohort-9 merge-day event tables), ``load26`` (FERAL recordings),
``declare`` (families 24-26, after building the f25 matches), ``test``, ``explore``,
``log``. Outputs in ``results/cell_type_network/manifolds/``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.cell_type_network import manifolds as mf                      # noqa: E402
from analysis.cell_type_network import run_cell_type_network as ctn         # noqa: E402
from analysis.cell_type_network import run_manifolds as rm                  # noqa: E402

DT = mf.DT
CENTRED = (-0.5, 0.5)
COHORT9 = ("rat4678", "rat4679", "rat5675")
FERAL_RATS = ("rat631", "rat630")
FERAL_FAMILIES = {"encounter": ("EC",), "agonistic": ("F", "C", "PS")}
FERAL_SUPPORT = "reciprocal"
MIN_EVENTS_PER_REC = 5
MATCH_K = 2
MATCH_MAX_DT_S = 1800.0
MATCH_STEP_BINS = 1                               # candidate control onsets on every 100 ms bin
MATCH_MIN_SEP_S = 0.0                             # no spacing: it emptied the movement tail
MATCH_ORDER = "random"
# k, window, spacing and order were chosen on IMU balance alone (max |SMD| of agonistic
# events 0.11-0.21 vs 0.37-0.79 at the first setting), before any neural data was read.
FOCAL_PAD_S = 1.0                                 # control span [c-2, c+1) kept this far from focal events
MATCH_VARS = ("vedba", "gyro_mag")
EXPLORE_RAT = "rat5675"
EXPLORE_TYPES = ("F", "PS", "D")
N_SHIFT, N_PERM = rm.N_SHIFT, rm.N_PERM
OUT, CACHE = rm.OUT, rm.CACHE

FAM = {
    24: "cell_type_manifolds f24: centred window [-0.5,0.5) RS-FS change and FS->RS network test (merge day)",
    25: "cell_type_manifolds f25: IMU-movement-matched RS-FS change, cohort 9 merge day",
    26: "cell_type_manifolds f26: FERAL multi-day RS-FS change and FS->RS network test, rats 631/630",
}
FAM_NOTES = {
    24: ("As family 23 (five rats, merge day, same event families, tiers, inclusion rules, "
         "movement regression, statistic, circular-shift and network nulls) with the response "
         "window [-0.5, 0.5) s instead of [0, 1) s; baseline [-2, -1) s. Chosen after seeing the "
         "family-23 FS time courses (onset transient peaking at -0.25..+0.25 s)."),
    25: (f"Cohort 9 merge day, window [0,1) s. Each usable event against {MATCH_K} controls "
         f"matched on log1p IMU {MATCH_VARS} means in [-2,-1), [0,0.5), [0.5,1) s, within "
         f"{MATCH_MAX_DT_S:.0f} s, not within {FOCAL_PAD_S:.0f} s of a focal scored event "
         "(settings chosen on IMU balance only, before any neural data was read). "
         "Raw rates / SD. Statistic: rate-stratified RS-FS difference of (event - mean "
         "control) change. Null: matched-set permutation (5000). Matches fixed at declaration."),
    26: ("Rats 631/630, all non-held-out Part 2 recordings, FERAL reciprocal events "
         "(encounter = EC, agonistic = F/C/PS, focal either role), recordings with >= "
         f"{MIN_EVENTS_PER_REC} usable events of the family. Pooled units, rate strata within "
         "recording, movement-regressed rates (APT speed), independent circular shifts per "
         "recording (5000). Network test pooled over recordings. Cells need >= 15 pooled "
         "events and >= 10 FS and RS in the tier; network >= 10 connected pairs."),
}
logger = logging.getLogger(__name__)


def _feral_path() -> Path:
    from analysis._paths import results_dir
    return results_dir("feral_import") / "feral_dyadic_events.csv"


def _strata(types, rates) -> np.ndarray:
    cls = np.isin(types, ("FS", "RS"))
    s = np.full(len(types), -1)
    if cls.any():
        s[cls] = mf.rate_strata(rates[cls], 5)
    return s


def _enough_units(t) -> bool:
    return min((t == "FS").sum(), (t == "RS").sum()) >= rm.MIN_UNITS_PER_TYPE


def _family(nb, fid: int):
    return nb.get_or_create_test_family(FAM[fid], alpha=ctn.ALPHA, notes=FAM_NOTES[fid])


# ---------------------------------------------------------------------------
# Cohort-9 merge-day event tables (focal intervals for f25, roles for x5675)
# ---------------------------------------------------------------------------

def _events_cache(rat: str) -> Path:
    return CACHE / f"p3events_{rat}_{ctn.MERGE[rat]}.pkl"


def load_events(rat: str) -> pd.DataFrame:
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from video.behavioral_events import load_behavioral_events
    from database.lab_notebook import LabNotebook
    rec, cohort = ctn.MERGE[rat], ctn.COHORT[rat]
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort=cohort, multi_animal=cohort == "cohort7")
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG[cohort])
    beh = load_behavioral_events(dsm.get_behavioral_event_files(), session_id=dsm.session_id)
    if not beh.synchronize_with_ephys(DataSyncManager(dsm, dio_channel=1), create_new_columns=True):
        raise RuntimeError("could not synchronise events")
    e = beh.events_data[["type", "initiator", "victim", "winner", "loser", "ts_start_ephys",
                         "ts_end_ephys"]].copy()
    for c in ("initiator", "victim", "winner", "loser"):
        e[c] = e[c].astype(str)
    # the family onsets must be the ones the load cache holds
    L = ctn._load(rm._cache(rat))
    lo, hi = L["window"]
    again = rm._event_onsets(beh.events_data, rat, lo, hi)
    for f, on in L["onsets"].items():
        if not np.allclose(again[f], on):
            raise RuntimeError(f"{rat} {f}: event onsets differ from the load cache")
    return e


def stage_events(rats=COHORT9) -> None:
    for rat in rats:
        if not _events_cache(rat).exists():
            ctn._save(load_events(rat), _events_cache(rat))
            print(f"  {rat}: event table cached", flush=True)


def _focal_mask(e: pd.DataFrame, rat: str) -> np.ndarray:
    return ((e.initiator == rat) | (e.victim == rat) | (e.winner == rat) | (e.loser == rat)).to_numpy()


# ---------------------------------------------------------------------------
# FERAL recordings (f26)
# ---------------------------------------------------------------------------

def _feral_cache(rat: str, rec: str) -> Path:
    return CACHE / f"p3feral_{rat}_{rec}.pkl"


def load_feral_recording(rat: str, rec: str) -> dict:
    """As ``run_manifolds.load_one`` for any cohort-7 recording, with FERAL events."""
    from analysis.territory.run_territory import interp_on_grid
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.feral_import import load_feral_events
    from ingestion.kilosort_data_import import load_kilosort_data
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort="cohort7", multi_animal=True)
    t_start = time.time()
    d = ctn._load(ctn._cache("extract", rat, rec))
    lo, hi = d["window"]
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=None)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    index = {int(c): i for i, c in enumerate(ks.ks_ids)}
    n_bins = int((hi - lo) // DT)
    edges = lo + np.arange(n_bins + 1) * DT
    counts = np.empty((n_bins, len(d["units"])), np.uint16)
    nsp = np.empty(len(d["units"]), np.int64)
    for k, c in enumerate(d["units"].cluster_id.astype(int)):
        st = np.asarray(ks.spike_times_by_cell[index[c]], float)
        counts[:, k] = np.histogram(st, bins=edges)[0]
        nsp[k] = int(((st >= lo) & (st <= hi)).sum())
    if not np.array_equal(nsp, d["units"].n_spikes.to_numpy()):
        raise RuntimeError(f"{rat} {rec}: spike counts differ from the extract cache")
    sync = DataSyncManager(dsm, dio_channel=1)
    types_all = sorted({t for v in FERAL_FAMILIES.values() for t in v})
    fe = load_feral_events(_feral_path(), date=rec[:8], min_support=FERAL_SUPPORT,
                           behaviors=types_all)
    n_rows = int(len(fe.events_data))
    onsets = {f: np.array([]) for f in FERAL_FAMILIES}
    if n_rows:
        if not fe.synchronize_with_ephys(sync, create_new_columns=True):
            raise RuntimeError("could not synchronise FERAL events")
        ev = fe.events_data
        for fam, types in FERAL_FAMILIES.items():
            e = ev[ev["type"].isin(types)]
            sel = (e["initiator"].astype(str) == rat) | (e["victim"].astype(str) == rat)
            t = e.loc[sel, "ts_start_ephys"].to_numpy(float)
            t = t[np.isfinite(t) & (t >= lo) & (t <= hi)]
            onsets[fam] = mf.dedupe_onsets(t, rm.MIN_GAP_S)
    centers = edges[:-1] + DT / 2
    tracks, files = _apt_tracks(dsm, sync, lo, hi)
    move = {}
    if tracks:
        focal = rm._focal_name(rat, tracks)
        f = interp_on_grid(tracks[focal], centers)
        move["speed"] = f["speed"]
        move["log_speed"] = np.log1p(f["speed"])
    else:
        move["speed"] = move["log_speed"] = np.full(n_bins, np.nan)
    cover = float(np.isfinite(move["speed"]).mean())
    print(f"  {rat} {rec}: {counts.shape[1]} units, {n_bins} bins, FERAL rows {n_rows}, events "
          + ", ".join(f"{k}={len(v)}" for k, v in onsets.items())
          + f", tracked {cover:.0%} [{time.time() - t_start:.0f} s]", flush=True)
    return {"rat": rat, "recording": rec, "cohort": "cohort7", "t0": float(lo), "dt": DT,
            "window": (float(lo), float(hi)), "counts": counts, "onsets": onsets,
            "movement": move, "social": {}, "info": {"tracking_files": files,
                                                      "tracked_fraction": cover},
            "event_file": [str(_feral_path())], "n_event_rows": n_rows,
            "event_source": f"FERAL min_support={FERAL_SUPPORT}",
            "sync": {k: getattr(sync, k, None) for k in ("slope", "intercept")}}


def _apt_tracks(dsm, sync, lo: float, hi: float):
    """``run_manifolds._apt_tracks`` that skips files the tracking reader cannot parse
    (e.g. a manual-tracking ``*_pairwise_metrics.npz`` offered by date on 20251210)."""
    from video.tracking_import import (is_apt_format, load_tracking_data,
                                       resolve_tracking_on_ephys_clock)
    parts, files = {}, []
    for path in dsm.get_tracking_files():
        if Path(str(path)).suffix.lower() != ".csv":
            continue
        tr = load_tracking_data(path)
        if not is_apt_format(tr.tracking_format) or tr.timestamps is None:
            continue
        res = resolve_tracking_on_ephys_clock(tr, sync, list(tr.parsed_data.keys()),
                                              pixels_per_cm=None, t_start_ephys=lo,
                                              t_end_ephys=hi)
        n = 0
        for a, df in res.items():
            if df is not None and len(df):
                parts.setdefault(a, []).append(df[["t", "x", "y", "speed"]])
                n += len(df)
        if n:
            files.append(str(path))
    tracks = {a: pd.concat(v).sort_values("t").drop_duplicates("t").reset_index(drop=True)
              for a, v in parts.items()}
    return tracks, files


def feral_recordings(rat: str) -> List[str]:
    return [rec for r, rec, _ in ctn.targets((rat,), "all")
            if ctn._cache("extract", r, rec).exists()]


def stage_load26(rats=FERAL_RATS, refresh: bool = False) -> None:
    fails = []
    for rat in rats:
        for rec in feral_recordings(rat):
            p = _feral_cache(rat, rec)
            if p.exists() and not refresh:
                continue
            try:
                ctn._save(load_feral_recording(rat, rec), p)
            except Exception as exc:                      # noqa: BLE001 - recorded, not hidden
                fails.append({"rat": rat, "recording": rec, "error": repr(exc)})
                print(f"  {rat} {rec}: FAILED {exc!r}", flush=True)
                traceback.print_exc()
    if fails:
        pd.DataFrame(fails).to_csv(OUT / "f26_load_failures.csv", index=False)


def _usable(L: dict, valid: np.ndarray, on: np.ndarray, resp=mf.RESP) -> np.ndarray:
    return on[mf.valid_onsets(on, L["t0"], DT, L["counts"].shape[0], valid, resp=resp)]


def _valid(L: dict) -> np.ndarray:
    return rm._movement_matrix(L)[1]


def f26_inclusion(rat: str) -> Dict[str, List[str]]:
    """Per family, the recordings with >= MIN_EVENTS_PER_REC usable events (counts only)."""
    inc = {f: [] for f in FERAL_FAMILIES}
    for rec in feral_recordings(rat):
        p = _feral_cache(rat, rec)
        if not p.exists():
            continue
        L = ctn._load(p)
        v = _valid(L)
        for f, on in L["onsets"].items():
            if _usable(L, v, on).size >= MIN_EVENTS_PER_REC:
                inc[f].append(rec)
    return inc


# ---------------------------------------------------------------------------
# f25 matching
# ---------------------------------------------------------------------------

def _match_cache(rat: str) -> Path:
    return CACHE / f"p3match_{rat}_{ctn.MERGE[rat]}.pkl"


def build_matches(rat: str) -> dict:
    """Controls for every usable event of every family; IMU and event times only."""
    L = ctn._load(rm._cache(rat))
    e = ctn._load(_events_cache(rat))
    valid = _valid(L)
    n_bins = L["counts"].shape[0]
    V = np.log1p(np.column_stack([L["movement"][v] for v in MATCH_VARS]))
    cand = L["t0"] + np.arange(0, n_bins, MATCH_STEP_BINS) * DT
    cand = cand[mf.valid_onsets(cand, L["t0"], DT, n_bins, valid)]
    fe = e[_focal_mask(e, rat)]
    s = fe.ts_start_ephys.to_numpy(float)
    en = np.where(np.isfinite(fe.ts_end_ephys.to_numpy(float)), fe.ts_end_ephys.to_numpy(float), s)
    ok = np.isfinite(s)
    s, en = s[ok], en[ok]
    # control span [c + BASE[0], c + RESP[1]) padded by FOCAL_PAD_S must miss every focal event
    lo_c = cand + mf.BASE[0] - FOCAL_PAD_S
    hi_c = cand + mf.RESP[1] + FOCAL_PAD_S
    order = np.argsort(s)
    s, en = s[order], en[order]
    clash = np.zeros(cand.size, bool)
    for a, b in zip(s, en):
        clash |= (lo_c <= b) & (hi_c >= a)
    cand = cand[~clash]
    f_cand = mf.window_means(V, cand, L["t0"], DT)
    good = np.isfinite(f_cand).all(1)
    cand, f_cand = cand[good], f_cand[good]
    out = {"rat": rat, "n_candidates": int(cand.size), "families": {}}
    ri = rm.RATS.index(rat)
    for fi, (fam, on) in enumerate(L["onsets"].items()):
        on = _usable(L, valid, on)
        f_ev = mf.window_means(V, on, L["t0"], DT)
        keep = np.isfinite(f_ev).all(1)
        on, f_ev = on[keep], f_ev[keep]
        idx = mf.match_controls(f_ev, on, f_cand, cand, k=MATCH_K, max_dt_s=MATCH_MAX_DT_S,
                                seed=25000 + 100 * ri + fi, min_sep_s=MATCH_MIN_SEP_S,
                                order=MATCH_ORDER)
        m = (idx >= 0).all(1)
        ctrl = cand[idx[m]]
        f_ctrl = f_cand[idx[m]].reshape(-1, f_cand.shape[1])
        out["families"][fam] = {
            "onsets": on[m], "controls": ctrl, "n_unmatched": int((~m).sum()),
            "smd": mf.standardized_mean_diff(f_ev[m], f_ctrl),
            "smd_before": mf.standardized_mean_diff(f_ev[m], f_cand),
            "feature_names": [f"{v}{w}" for w in mf.MATCH_WINDOWS for v in MATCH_VARS],
            "median_abs_dt_s": float(np.median(np.abs(ctrl - on[m][:, None]))) if m.any() else np.nan}
    return out


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------

def keys24() -> List[str]:
    keys = []
    for rat in rm.RATS:
        L = ctn._load(rm._cache(rat))
        d = ctn._load(ctn._cache("extract", rat, L["recording"]))
        types = rm._unit_types(rat, d)
        valid = _valid(L)
        n_conn = int(rm._network_pairs({"d": d, "types": types,
                                        "rates": d["units"].rate_hz.to_numpy(float)}).connected.sum())
        for fam, on in L["onsets"].items():
            if _usable(L, valid, on, CENTRED).size < rm.MIN_EVENTS:
                continue
            keys += [f"centred:{t}:{rat}:{fam}" for t in rm.TIERS if _enough_units(types[t])]
            if n_conn >= 10:
                keys.append(f"centred:network:{rat}:{fam}")
    return keys


def keys25() -> List[str]:
    keys = []
    for rat in COHORT9:
        M = ctn._load(_match_cache(rat))
        L = ctn._load(rm._cache(rat))
        types = rm._unit_types(rat, ctn._load(ctn._cache("extract", rat, L["recording"])))
        for fam, r in M["families"].items():
            if len(r["onsets"]) >= rm.MIN_EVENTS:
                keys += [f"matched:{t}:{rat}:{fam}" for t in rm.TIERS if _enough_units(types[t])]
    return keys


def _pooled_types(rat: str, recs: List[str]) -> Dict[str, np.ndarray]:
    out = {t: [] for t in rm.TIERS}
    for rec in recs:
        ty = rm._unit_types(rat, ctn._load(ctn._cache("extract", rat, rec)))
        for t in rm.TIERS:
            out[t].append(ty[t])
    return {t: np.concatenate(v) if v else np.array([], object) for t, v in out.items()}


def _n_connected(rat: str, rec: str) -> int:
    d = ctn._load(ctn._cache("extract", rat, rec))
    return int(rm._network_pairs({"d": d, "types": rm._unit_types(rat, d),
                                  "rates": d["units"].rate_hz.to_numpy(float)}).connected.sum())


def keys26() -> List[str]:
    keys = []
    for rat in FERAL_RATS:
        inc = f26_inclusion(rat)
        for fam, recs in inc.items():
            n_ev = sum(_usable(L, _valid(L), L["onsets"][fam]).size
                       for L in (ctn._load(_feral_cache(rat, r)) for r in recs))
            if n_ev < rm.MIN_EVENTS:
                continue
            types = _pooled_types(rat, recs)
            keys += [f"feral:{t}:{rat}:{fam}" for t in rm.TIERS if _enough_units(types[t])]
            if sum(_n_connected(rat, r) for r in recs) >= 10:
                keys.append(f"feral:network:{rat}:{fam}")
    return keys


def stage_declare(which=("24", "25", "26"),
                  declared_by: str = "Misha Proskurin (via Claude)") -> None:
    from analysis._common._stats_utils import fdr_resolution
    from database.lab_notebook import LabNotebook
    for rat in COHORT9:
        if not _match_cache(rat).exists():
            ctn._save(build_matches(rat), _match_cache(rat))
    nb = LabNotebook()
    for fid, kf in ((24, keys24), (25, keys25), (26, keys26)):
        if str(fid) not in which:
            continue
        keys = kf()
        fam = _family(nb, fid)
        den = nb.family_denominator(fam.id)
        if den.get("n_declared"):
            print(f"  f{fid} -> family {fam.id} already declared ({den['n_declared']} tests)")
            continue
        print(f"  f{fid}: fdr_resolution({len(keys)}, 5000) = {fdr_resolution(len(keys), N_SHIFT, ctn.ALPHA)}")
        nb.declare_family_tests(fam.id, keys, declared_by=declared_by,
                                notes=f"declared 2026-12-07 before any f{fid} test ran")
        print(f"  f{fid} -> family {fam.id}: {len(keys)} tests: {keys}", flush=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _rs_row(rat, fam, sig, tier, res, **extra) -> dict:
    return {"rat": rat, "family": fam, "signal": sig, "tier": tier, "n_events": res["n_events"],
            "contrast": res["contrast"], "p_contrast": res["p_contrast"],
            "null_sd": float(np.std(res["null_contrast"])), "mean_RS": res["mean_RS"],
            "p_mean_RS": res["p_mean_RS"], "mean_FS": res["mean_FS"], "p_mean_FS": res["p_mean_FS"],
            "n_RS": res["n_RS"], "n_FS": res["n_FS"], **extra}


def analyze24(rat: str, n_shift=N_SHIFT, n_perm=N_PERM) -> dict:
    P = rm.prepare(rat)
    L = P["L"]
    ri = rm.RATS.index(rat)
    n_bins = L["counts"].shape[0]
    rows, net, units = [], [], []
    for fi, (fam, on) in enumerate(L["onsets"].items()):
        on = _usable(L, P["valid"], on, CENTRED)
        if on.size < rm.MIN_EVENTS:
            continue
        delta = None
        for sig in rm.SIGNALS:
            cs = mf._cumsum0(P["signals"][sig])
            for ti, tier in enumerate(rm.TIERS + rm.SENS_TIERS):
                types = P["types"][tier]
                res = mf.rs_fs_test(cs, P["sd"][sig], on, L["t0"], DT, n_bins, types,
                                    _strata(types, P["rates"]), n_shift=n_shift,
                                    seed=24000 + 100 * ri + 10 * fi + ti, valid_bins=P["valid"],
                                    resp=CENTRED)
                rows.append(_rs_row(rat, fam, sig, tier, res, window="centred"))
                if tier == "waveform":
                    units.append(pd.DataFrame({"rat": rat, "family": fam, "signal": sig,
                                               "unit": np.arange(len(types)), "type": types,
                                               "confirmed": P["types"]["confirmed"],
                                               "rate_hz": P["rates"], "change_sd": res["unit_change"]}))
                    if sig == "moveres":
                        delta = res["event_delta"]
        npairs = rm._network_pairs(P)
        r = mf.pair_event_correlation(delta, npairs.pre.to_numpy(), npairs.post.to_numpy())
        nt = mf.matched_connection_test(r, npairs.connected.to_numpy(), npairs.stratum.to_numpy(),
                                        n_perm=n_perm, seed=24050 + 100 * ri + fi)
        net.append({"rat": rat, "family": fam, "window": "centred", "n_events": int(on.size), **nt})
    return {"rat": rat, "rows": rows, "network": net,
            "units": pd.concat(units, ignore_index=True) if units else pd.DataFrame()}


def analyze25(rat: str, n_perm=N_PERM) -> dict:
    P = rm.prepare(rat)
    L = P["L"]
    Mt = ctn._load(_match_cache(rat))
    ri = rm.RATS.index(rat)
    rows, bal = [], []
    for fi, (fam, r) in enumerate(Mt["families"].items()):
        on, ctrl = r["onsets"], r["controls"]
        bal.append({"rat": rat, "family": fam, "n_events": int(on.size),
                    "n_unmatched": r["n_unmatched"], "n_candidates": Mt["n_candidates"],
                    "median_abs_dt_s": r["median_abs_dt_s"],
                    **{f"smd_{n}": v for n, v in zip(r["feature_names"], r["smd"])},
                    **{f"smd_before_{n}": v for n, v in zip(r["feature_names"], r["smd_before"])}})
        if on.size < rm.MIN_EVENTS:
            continue
        times = np.column_stack([on, ctrl])                       # (n_ev, k+1)
        for si, sig in enumerate(("raw", "moveres")):
            cs = mf._cumsum0(P["signals"][sig])
            ch = mf.event_changes(cs, times.ravel(), L["t0"], DT) / P["sd"][sig][None, :]
            G = ch.reshape(times.shape[0], times.shape[1], -1)
            for ti, tier in enumerate(rm.TIERS + rm.SENS_TIERS):
                types = P["types"][tier]
                res = mf.matched_set_test(G, types, _strata(types, P["rates"]), n_perm=n_perm,
                                          seed=25500 + 100 * ri + 20 * fi + 5 * si + ti)
                rows.append(_rs_row(rat, fam, sig, tier, res, window="[0,1)",
                                    design=f"matched k={MATCH_K}"))
    return {"rat": rat, "rows": rows, "balance": bal}


def analyze26(rat: str, n_shift=N_SHIFT, n_perm=N_PERM) -> dict:
    inc = f26_inclusion(rat)
    recs = sorted({r for v in inc.values() for r in v})
    ri = rm.RATS.index(rat)
    parts = {}                       # (fam, sig) -> list of dicts
    net_parts = {f: [] for f in FERAL_FAMILIES}
    per_rec, rec_rows = [], []
    for k, rec in enumerate(recs):
        t = time.time()
        L = ctn._load(_feral_cache(rat, rec))
        P = rm.prepare(rat, L)
        n_bins = L["counts"].shape[0]
        npairs = rm._network_pairs(P)
        rec_rows.append({"rat": rat, "recording": rec, "n_units": len(P["rates"]),
                         "tracked_fraction": L["info"]["tracked_fraction"],
                         "move_r2_median": float(np.nanmedian(P["move_r2"])),
                         "n_connected": int(npairs.connected.sum()),
                         **{f"{t_}_{c}": int((P["types"][t_] == c).sum())
                            for t_ in rm.TIERS for c in ("FS", "RS")},
                         **{f"n_{f}": int(_usable(L, P["valid"], on).size)
                            for f, on in L["onsets"].items()}})
        for fi, fam in enumerate(FERAL_FAMILIES):
            if rec not in inc[fam]:
                continue
            on = _usable(L, P["valid"], L["onsets"][fam])
            for si, sig in enumerate(rm.SIGNALS):
                s = mf.shift_null_changes(mf._cumsum0(P["signals"][sig]), P["sd"][sig], on, L["t0"],
                                          DT, n_bins, n_shift=n_shift,
                                          seed=26000 + 1000 * ri + 20 * k + 2 * fi + si,
                                          valid_bins=P["valid"])
                for tier in rm.TIERS + rm.SENS_TIERS:
                    types = P["types"][tier]
                    p = {"m": s["m"], "M": s["M"].astype(np.float32), "types": types,
                         "strata": _strata(types, P["rates"])}
                    parts.setdefault((fam, sig, tier), []).append(p)
                    one = mf.pooled_contrast([p])
                    per_rec.append({"rat": rat, "recording": rec, "family": fam, "signal": sig,
                                    "tier": tier, "n_events": int(on.size),
                                    **{kk: one[kk] for kk in ("contrast", "p_contrast", "mean_RS",
                                                               "mean_FS", "n_RS", "n_FS")}})
                if sig == "moveres":
                    r = mf.pair_event_correlation(s["delta"], npairs.pre.to_numpy(),
                                                  npairs.post.to_numpy())
                    net_parts[fam].append(pd.DataFrame({
                        "r": r, "connected": npairs.connected.to_numpy(),
                        "stratum": k * 10 ** 9 + npairs.stratum.to_numpy()}))
        print(f"    {rat} {rec}: {time.time() - t:.0f} s", flush=True)
    rows, net = [], []
    for (fam, sig, tier), ps in parts.items():
        res = mf.pooled_contrast(ps)
        n_ev = sum(int(r_["n_events"]) for r_ in per_rec if r_["family"] == fam and r_["signal"] == sig
                   and r_["tier"] == tier)
        rows.append({"rat": rat, "family": fam, "signal": sig, "tier": tier, "window": "[0,1)",
                     "n_recordings": len(ps), "n_events": n_ev,
                     **{kk: res[kk] for kk in ("contrast", "p_contrast", "null_sd", "mean_RS",
                                                "p_mean_RS", "mean_FS", "p_mean_FS", "n_RS", "n_FS")}})
    for fi, (fam, dfs) in enumerate(net_parts.items()):
        if not dfs:
            continue
        df = pd.concat(dfs, ignore_index=True)
        nt = mf.matched_connection_test(df.r.to_numpy(), df.connected.to_numpy(),
                                        df.stratum.to_numpy(), n_perm=n_perm,
                                        seed=26900 + 100 * ri + fi)
        net.append({"rat": rat, "family": fam, "n_recordings": len(dfs), **nt})
    return {"rat": rat, "rows": rows, "network": net, "per_recording": per_rec,
            "recordings": rec_rows, "inclusion": inc}


def _declared(nb, fid) -> List[str]:
    return [t.test_key for t in nb.family_tests(_family(nb, fid).id)]


def stage_test(which=("24", "25", "26"), n_shift=N_SHIFT, rats=None) -> None:
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    for fid in which:
        if not nb.family_denominator(_family(nb, int(fid)).id).get("n_declared"):
            raise RuntimeError(f"declare family f{fid} first")
    if "24" in which:
        res = []
        for rat in rm.RATS:
            t = time.time()
            res.append(analyze24(rat, n_shift))
            print(f"  f24 {rat}: {time.time() - t:.0f} s", flush=True)
        ctn._save(res, CACHE / "p3result_f24.pkl")
        rs = pd.DataFrame([r for x in res for r in x["rows"]])
        nt = pd.DataFrame([r for x in res for r in x["network"]])
        rs, nt = _joint_q(rs, nt, _declared(nb, 24),
                          lambda r: f"centred:{r.tier}:{r.rat}:{r.family}" if r.signal == "moveres" else "",
                          lambda r: f"centred:network:{r.rat}:{r.family}")
        rs.to_csv(OUT / "f24_rs_fs_change.csv", index=False)
        nt.to_csv(OUT / "f24_network_test.csv", index=False)
        pd.concat([x["units"] for x in res], ignore_index=True).to_csv(OUT / "f24_unit_changes.csv",
                                                                        index=False)
    if "25" in which:
        res = []
        for rat in COHORT9:
            t = time.time()
            res.append(analyze25(rat))
            print(f"  f25 {rat}: {time.time() - t:.0f} s", flush=True)
        ctn._save(res, CACHE / "p3result_f25.pkl")
        rs = pd.DataFrame([r for x in res for r in x["rows"]])
        rs, _ = _joint_q(rs, pd.DataFrame(), _declared(nb, 25),
                         lambda r: f"matched:{r.tier}:{r.rat}:{r.family}" if r.signal == "raw" else "",
                         None)
        rs.to_csv(OUT / "f25_matched.csv", index=False)
        pd.DataFrame([b for x in res for b in x["balance"]]).to_csv(OUT / "f25_balance.csv", index=False)
    if "26" in which:
        for rat in (rats or FERAL_RATS):
            t = time.time()
            ctn._save(analyze26(rat, n_shift), CACHE / f"p3result_f26_{rat}.pkl")
            print(f"  f26 {rat}: {time.time() - t:.0f} s", flush=True)
        res = [ctn._load(CACHE / f"p3result_f26_{r}.pkl") for r in FERAL_RATS
               if (CACHE / f"p3result_f26_{r}.pkl").exists()]
        rs = pd.DataFrame([r for x in res for r in x["rows"]])
        nt = pd.DataFrame([r for x in res for r in x["network"]])
        rs, nt = _joint_q(rs, nt, _declared(nb, 26),
                          lambda r: f"feral:{r.tier}:{r.rat}:{r.family}" if r.signal == "moveres" else "",
                          lambda r: f"feral:network:{r.rat}:{r.family}")
        rs.to_csv(OUT / "f26_rs_fs_change.csv", index=False)
        nt.to_csv(OUT / "f26_network_test.csv", index=False)
        pd.DataFrame([r for x in res for r in x["per_recording"]]).to_csv(
            OUT / "f26_per_recording.csv", index=False)
        pd.DataFrame([r for x in res for r in x["recordings"]]).to_csv(
            OUT / "f26_recordings.csv", index=False)


def _joint_q(rs: pd.DataFrame, nt: pd.DataFrame, declared: List[str], key_rs, key_nt):
    """One BH over every declared test of a family, padded to the declared count."""
    from analysis._common._stats_utils import benjamini_hochberg
    rs = rs.copy()
    rs["q_family"] = np.nan
    refs, p = [], []
    for i, r in rs.iterrows():
        if key_rs(r) in declared:
            refs.append(("rs", i))
            p.append(r.p_contrast)
    if key_nt is not None and len(nt):
        nt = nt.copy()
        nt["q_family"] = np.nan
        for i, r in nt.iterrows():
            if key_nt(r) in declared:
                refs.append(("nt", i))
                p.append(r.p)
    p = np.asarray(p, float)
    q = benjamini_hochberg(np.concatenate([p, np.ones(max(0, len(declared) - p.size))]))[:p.size]
    for (kind, i), qq in zip(refs, q):
        (rs if kind == "rs" else nt).loc[i, "q_family"] = qq
    print(f"  {p.size} of {len(declared)} declared tests have results")
    return rs, nt


# ---------------------------------------------------------------------------
# Exploration: rat5675 agonistic split (not declared)
# ---------------------------------------------------------------------------

def stage_explore(n_shift=N_SHIFT) -> None:
    rat = EXPLORE_RAT
    P = rm.prepare(rat)
    L = P["L"]
    lo, hi = L["window"]
    e = ctn._load(_events_cache(rat))
    ag = e[e.type.isin(rm.FAMILIES["agonistic"][0])]
    ini, vic = (ag.initiator == rat), (ag.victim == rat)
    splits = {"all agonistic": ini | vic, "focal initiator": ini, "focal victim": vic,
              "focal loser": ag.loser == rat}
    for t in EXPLORE_TYPES:
        splits[f"type {t}"] = (ini | vic) & (ag.type == t)
    n_bins = L["counts"].shape[0]
    rows = []
    for si, (name, sel) in enumerate(splits.items()):
        t_ = ag.loc[sel, "ts_start_ephys"].to_numpy(float)
        t_ = mf.dedupe_onsets(t_[np.isfinite(t_) & (t_ >= lo) & (t_ <= hi)], rm.MIN_GAP_S)
        for wi, (wname, resp) in enumerate((("[0,1)", mf.RESP), ("centred", CENTRED))):
            on = _usable(L, P["valid"], t_, resp)
            if on.size < 5:
                rows.append({"split": name, "window": wname, "n_events": int(on.size),
                             "status": "< 5 events"})
                continue
            for gi, sig in enumerate(rm.SIGNALS):
                cs = mf._cumsum0(P["signals"][sig])
                for ti, tier in enumerate(rm.TIERS):
                    types = P["types"][tier]
                    res = mf.rs_fs_test(cs, P["sd"][sig], on, L["t0"], DT, n_bins, types,
                                        _strata(types, P["rates"]), n_shift=n_shift,
                                        seed=27000 + 100 * si + 10 * wi + 2 * gi + ti,
                                        valid_bins=P["valid"], resp=resp)
                    rows.append({"split": name, "window": wname, "status": "exploratory",
                                 **_rs_row(rat, "agonistic", sig, tier, res)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "x5675_agonistic_splits.csv", index=False)
    print(f"  wrote x5675_agonistic_splits.csv ({len(df)} rows)")


# ---------------------------------------------------------------------------
# Notebook log
# ---------------------------------------------------------------------------

def stage_log() -> None:
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    nb = LabNotebook()
    specs = {24: ("f24_rs_fs_change.csv", "f24_network_test.csv", "centred", rm.RATS),
             25: ("f25_matched.csv", None, "matched", COHORT9),
             26: ("f26_rs_fs_change.csv", "f26_network_test.csv", "feral", FERAL_RATS)}
    for fid, (rs_f, nt_f, pre, rats) in specs.items():
        if not (OUT / rs_f).exists():
            continue
        fam = _family(nb, fid)
        rs = pd.read_csv(OUT / rs_f)
        nt = pd.read_csv(OUT / nt_f) if nt_f and (OUT / nt_f).exists() else pd.DataFrame(columns=["rat", "q_family"])
        for rat in rats:
            a = rs[(rs.rat == rat) & rs.q_family.notna()]
            b = nt[(nt.rat == rat) & nt.q_family.notna()]
            if a.empty and b.empty:
                continue
            rec = ctn.MERGE[rat]
            dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG[ctn.COHORT[rat]])
            fp = fingerprint_session(kilosort_path=dsm.get_kilosort_path())[0] or ""
            pv = np.concatenate([a.p_contrast.to_numpy(float), b.p.to_numpy(float) if len(b) else []])
            summary = {"status": "ok", "recording": rec if fid != 26 else "multi-day",
                       "p_value": float(np.nanmin(pv)),
                       **{f"{r.tier}:{r.family}": {"contrast": r.contrast, "p": r.p_contrast,
                                                   "q_family": r.q_family, "n_events": r.n_events,
                                                   "mean_RS": r.mean_RS, "mean_FS": r.mean_FS}
                          for r in a.itertuples()},
                       **{f"network:{r.family}": {"diff": r.diff, "p": r.p, "q_family": r.q_family}
                          for r in b.itertuples()}}
            params = {"family": f"f{fid}", "n_shift": N_SHIFT, "n_perm": N_PERM, "dt": DT,
                      "resp": list(CENTRED if fid == 24 else mf.RESP), "base": list(mf.BASE)}
            if fid == 25:
                params.update({"match_k": MATCH_K, "match_max_dt_s": MATCH_MAX_DT_S,
                               "match_vars": list(MATCH_VARS), "focal_pad_s": FOCAL_PAD_S})
            if fid == 26:
                params.update({"event_source": f"FERAL {FERAL_SUPPORT}",
                               "families": {k: list(v) for k, v in FERAL_FAMILIES.items()},
                               "min_events_per_recording": MIN_EVENTS_PER_REC})
            it = nb.log_iteration(rm.ANALYSIS_ID, params, summary, animal_id=rat.removeprefix("rat"),
                                  session_id=rec, test_family_id=fam.id, seed=f"{fid}000+",
                                  dataset_fingerprint=fp, fingerprint_method="kilosort fingerprint")
            for r in a.itertuples():
                nb.record_family_test(fam.id, f"{pre}:{r.tier}:{rat}:{r.family}", iteration_id=it.id,
                                      p_value=float(r.p_contrast))
            for r in b.itertuples():
                nb.record_family_test(fam.id, f"{pre}:network:{rat}:{r.family}", iteration_id=it.id,
                                      p_value=float(r.p))
            print(f"  f{fid}: logged iteration {it.id} for {rat} ({len(a) + len(b)} tests)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["events", "load26", "declare", "test", "explore", "log"])
    ap.add_argument("--rats", nargs="+", default=None)
    ap.add_argument("--families", nargs="+", default=["24", "25", "26"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "events":
        stage_events(tuple(args.rats or COHORT9))
    elif args.stage == "load26":
        stage_load26(tuple(args.rats or FERAL_RATS), args.refresh)
    elif args.stage == "declare":
        stage_declare(tuple(args.families))
    elif args.stage == "test":
        stage_test(tuple(args.families), rats=tuple(args.rats) if args.rats else None)
    elif args.stage == "explore":
        stage_explore()
    elif args.stage == "log":
        stage_log()
    return 0


if __name__ == "__main__":
    sys.exit(main())
