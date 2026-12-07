#!/usr/bin/env python3
"""Part 3 of the cell-type network analysis: behavioural subspaces and RS-up /
FS-down within them, on the merge day of the five rats.

Stages (each resumes from ``results/cell_type_network/cache/``):

``load``     per rat, merge-day recording: the same quality units and window as
             Part 1-2 (``extract`` cache), 100 ms spike counts, the canonical
             event file synced to ephys, and movement covariates on the same grid
             (cohort 7: APT focal speed and nearest-partner distance, pixels;
             cohort 9: headstage IMU).
``declare``  the notebook family: per rat, event family and tier, the RS-FS
             contrast of event-locked change; per rat and event family, the
             network test. Only (rat, family) cells with >= MIN_EVENTS usable
             events are declared; that count is known before any neural result.
``test``     everything; CSVs in ``results/cell_type_network/manifolds/``.
``log``      family tests and one iteration per rat.

Definitions (decisions 2026-12-07, see ``manifolds.py``):

* event families: ``encounter_initiated`` (EC, focal initiator),
  ``encounter_received`` (EC, focal victim), ``agonistic`` (F, C, PS or D, focal
  either role). Onsets within 1 s of the previous one of the same family merge.
* change = mean rate in [0, 1) s minus [-2, -1) s, over the unit's SD.
* primary = movement-regressed residual rates, tiers ``waveform`` and
  ``confirmed`` (FS/RS confirmed by the 2/3 sign rule on the strict,
  split-excluded edges); ``raw`` rates and the 0.4 ms cut are sensitivities.
* network test: FS->RS pairs, connected = strict split-excluded inhibitory edge,
  unconnected = eligible pairs with no edge in either direction in the
  split-excluded (non-strict) set.

Held-out days are not touched (the merge days are not held out); the gate runs
before any load.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.cell_type_network import manifolds as mf                      # noqa: E402
from analysis.cell_type_network import network as nw                        # noqa: E402
from analysis.cell_type_network import run_cell_type_network as ctn         # noqa: E402

ANALYSIS_ID = "ephys.cell_type_manifolds"
RATS = ctn.RATS
DT = mf.DT
DT_3A = 0.5
FAMILIES = {"encounter_initiated": (("EC",), "initiator"),
            "encounter_received": (("EC",), "victim"),
            "agonistic": (("F", "C", "PS", "D"), "either")}
MIN_EVENTS = 15
MIN_UNITS_PER_TYPE = 10                         # a tier enters the family only with >= this many FS and RS
NET_DIST_BINS_UM = (50, 150, 300, 600, 1e9)     # coarse: strata are within one FS unit
MIN_GAP_S = 1.0
MOVE_LAGS = tuple(range(-5, 6))                 # +-0.5 s at 100 ms
IMU_FEATURES = ("vedba", "gyro_mag", "gyro_x", "gyro_y", "gyro_z")
TIERS = ("waveform", "confirmed")
SENS_TIERS = ("ref04",)
SIGNALS = ("moveres", "raw")                    # primary first
VARS_3A = ("speed", "partner_distance", "vedba", "gyro_mag")
N_SHIFT = 5000
N_PERM = 5000
N_SHIFT_3A = 200
FAMILY_NAME = "cell_type_manifolds: event-locked RS-FS change and FS->RS network test (merge day)"
OUT = ctn.OUT / "manifolds"
CACHE = ctn.CACHE
logger = logging.getLogger(__name__)


def _cache(rat: str) -> Path:
    return CACHE / f"p3load_{rat}_{ctn.MERGE[rat]}.pkl"


# ---------------------------------------------------------------------------
# Stage: load
# ---------------------------------------------------------------------------

def _apt_tracks(dsm, sync, lo: float, hi: float) -> Dict[str, pd.DataFrame]:
    """Every tracked animal from every APT chunk overlapping [lo, hi], on ephys time, pixels."""
    from video.tracking_import import (is_apt_format, load_tracking_data,
                                       resolve_tracking_on_ephys_clock)
    parts: Dict[str, list] = {}
    files = []
    for path in dsm.get_tracking_files():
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


def _focal_name(rat: str, names) -> str:
    from ingestion._conventions import canonical_rat_id
    focal = canonical_rat_id(rat)
    if focal in names:
        return focal
    hits = [n for n in names if n.endswith(rat.removeprefix("rat"))]
    if len(hits) != 1:
        raise KeyError(f"{rat} not among tracked animals {sorted(names)}")
    return hits[0]


def _event_onsets(events: pd.DataFrame, rat: str, lo: float, hi: float) -> Dict[str, np.ndarray]:
    out = {}
    for fam, (types, role) in FAMILIES.items():
        e = events[events["type"].isin(types)]
        ini = e["initiator"].astype(str) == rat
        vic = e["victim"].astype(str) == rat
        sel = ini if role == "initiator" else vic if role == "victim" else (ini | vic)
        t = e.loc[sel, "ts_start_ephys"].to_numpy(float)
        t = t[np.isfinite(t) & (t >= lo) & (t <= hi)]
        out[fam] = mf.dedupe_onsets(t, MIN_GAP_S)
    return out


def load_one(rat: str) -> dict:
    from analysis.territory.run_territory import interp_on_grid
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.kilosort_data_import import load_kilosort_data
    from database.lab_notebook import LabNotebook
    from video.behavioral_events import load_behavioral_events

    rec, cohort = ctn.MERGE[rat], ctn.COHORT[rat]
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort=cohort, multi_animal=cohort == "cohort7")
    t0 = time.time()
    d = ctn._load(ctn._cache("extract", rat, rec))
    lo, hi = d["window"]
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG[cohort])
    ks = load_kilosort_data(dsm.get_kilosort_path())
    index = {int(c): i for i, c in enumerate(ks.ks_ids)}
    n_bins = int((hi - lo) // DT)
    edges = lo + np.arange(n_bins + 1) * DT
    counts = np.empty((n_bins, len(d["units"])), np.uint16)
    nsp = np.empty(len(d["units"]), np.int64)
    for k, c in enumerate(d["units"].cluster_id.astype(int)):
        st = np.asarray(ks.spike_times_by_cell[index[c]], float)
        counts[:, k] = np.histogram(st, bins=edges)[0]
        nsp[k] = int(((st >= lo) & (st <= hi)).sum())     # the extract stage's rule
    if not np.array_equal(nsp, d["units"].n_spikes.to_numpy()):
        raise RuntimeError(f"{rat}: spike counts differ from the extract cache "
                           f"(max |diff| {np.abs(nsp - d['units'].n_spikes.to_numpy()).max()})")
    beh = load_behavioral_events(dsm.get_behavioral_event_files(), session_id=dsm.session_id)
    sync = DataSyncManager(dsm, dio_channel=1)
    if not beh.synchronize_with_ephys(sync, create_new_columns=True):
        raise RuntimeError("could not synchronise events")
    onsets = _event_onsets(beh.events_data, rat, lo, hi)
    centers = edges[:-1] + DT / 2
    move, social, info = {}, {}, {}
    if cohort == "cohort7":
        tracks, files = _apt_tracks(dsm, sync, lo, hi)
        focal = _focal_name(rat, tracks)
        g = {a: interp_on_grid(df, centers) for a, df in tracks.items() if len(df) > 2}
        f = g[focal]
        move["speed"] = f["speed"]
        move["log_speed"] = np.log1p(f["speed"])
        others = [np.hypot(v["x"] - f["x"], v["y"] - f["y"]) for a, v in g.items() if a != focal]
        with np.errstate(all="ignore"):
            social["partner_distance"] = np.nanmin(np.vstack(others), axis=0) if others else \
                np.full(n_bins, np.nan)
        info = {"tracking_files": files, "tracked_animals": sorted(tracks), "focal_name": focal,
                "units": "pixels"}
    else:
        from ingestion.imu_import import bin_imu, load_imu_for_session
        imu = load_imu_for_session(dsm)
        _, M = bin_imu(imu, DT, lo, lo + n_bins * DT, features=IMU_FEATURES)
        M = M[:, :n_bins]
        for k, name in enumerate(IMU_FEATURES):
            move[name] = M[k]
        info = {"imu_clip_fraction": imu.metadata.get("clip_fraction")}
    ev_rows = int(len(beh.events_data))
    print(f"  {rat} {rec}: {counts.shape[1]} units, {n_bins} bins, events "
          + ", ".join(f"{k}={len(v)}" for k, v in onsets.items())
          + f", movement {list(move)} ({np.isfinite(np.vstack(list(move.values()))).all(0).mean():.0%} "
          f"of bins covered) [{time.time() - t0:.0f} s]", flush=True)
    return {"rat": rat, "recording": rec, "cohort": cohort, "t0": float(lo), "dt": DT,
            "window": (float(lo), float(hi)), "counts": counts, "onsets": onsets,
            "movement": move, "social": social, "info": info,
            "event_file": [str(f) for f in beh.event_files], "n_event_rows": ev_rows,
            "sync": {k: getattr(sync, k, None) for k in ("slope", "intercept")}}


def stage_load(rats, refresh: bool = False) -> None:
    for rat in rats:
        if _cache(rat).exists() and not refresh:
            continue
        ctn._save(load_one(rat), _cache(rat))


# ---------------------------------------------------------------------------
# Shared preparation
# ---------------------------------------------------------------------------

def _unit_types(rat: str, d: dict) -> Dict[str, np.ndarray]:
    """Types per tier for the merge-day units (same order as the extract cache)."""
    units_all = pd.read_csv(ctn.OUT / "units.csv", dtype={"recording": str})
    wf = ctn._types_for(d, units_all, "main")
    ref = ctn._types_for(d, units_all, "ref04")
    pairs, _ = ctn.edge_source(d, "strict_nosplit")
    edges = nw.edge_table(pairs)
    edges = edges[edges.p_asym < ctn.STRICT_P_ASYM].reset_index(drop=True)
    cons = nw.sign_consistency(edges, wf, ctn.MIN_EDGES, ctn.MIN_FRAC)
    conf = np.where(cons.status.to_numpy() == "confirmed", wf, "none").astype(object)
    return {"waveform": wf, "confirmed": conf, "ref04": ref, "strict_edges": edges,
            "consistency": cons}


def _movement_matrix(L: dict) -> tuple:
    M = np.column_stack([L["movement"][k] for k in L["movement"]])
    X = mf.lagged(M, MOVE_LAGS)
    valid = np.isfinite(X).all(1)
    return X, valid


def prepare(rat: str, L: dict = None) -> dict:
    """Signals for the merge day (``L`` from the load cache), or for any loaded recording."""
    L = ctn._load(_cache(rat)) if L is None else L
    d = ctn._load(ctn._cache("extract", rat, L["recording"]))
    Y = (L["counts"] / DT).astype(np.float32)                   # Hz
    X, valid = _movement_matrix(L)
    pred, move_alpha = mf.ridge_oof(np.nan_to_num(X), Y, valid, n_folds=5, purge_bins=20,
                                    return_alpha=True)
    r2 = mf.cv_r2(Y[valid], pred[valid])
    R = (Y - pred).astype(np.float32)                           # NaN outside valid
    del pred
    sig = {"raw": Y, "moveres": R}
    sd = {"raw": np.nanstd(Y[valid], 0), "moveres": np.nanstd(R[valid], 0)}
    types = _unit_types(rat, d)
    return {"L": L, "d": d, "signals": sig, "sd": sd, "valid": valid, "move_r2": r2,
            "move_alpha": move_alpha,
            "types": types, "rates": d["units"].rate_hz.to_numpy(float)}


def usable_events(P: dict) -> Dict[str, np.ndarray]:
    L = P["L"]
    n_bins = L["counts"].shape[0]
    return {f: on[mf.valid_onsets(on, L["t0"], DT, n_bins, P["valid"])]
            for f, on in L["onsets"].items()}


# ---------------------------------------------------------------------------
# Stage: declare
# ---------------------------------------------------------------------------

def family_keys(rats=RATS) -> List[str]:
    """Declared tests: needs >= MIN_EVENTS usable events, >= MIN_UNITS_PER_TYPE FS and RS
    in the tier, and >= 10 connected pairs for the network test. All are counts fixed
    by the data and the Part 2 edges, known before any Part 3 statistic."""
    keys = []
    for rat in rats:
        L = ctn._load(_cache(rat))
        d = ctn._load(ctn._cache("extract", rat, L["recording"]))
        types = _unit_types(rat, d)
        X, valid = _movement_matrix(L)
        n_bins = L["counts"].shape[0]
        n_conn = int(_network_pairs({"d": d, "types": types,
                                     "rates": d["units"].rate_hz.to_numpy(float)}).connected.sum())
        for fam, on in L["onsets"].items():
            n = int(mf.valid_onsets(on, L["t0"], DT, n_bins, valid).sum())
            if n < MIN_EVENTS:
                continue
            for tier in TIERS:
                t = types[tier]
                if min((t == "FS").sum(), (t == "RS").sum()) >= MIN_UNITS_PER_TYPE:
                    keys.append(f"{tier}:{rat}:{fam}")
            if n_conn >= 10:
                keys.append(f"network:{rat}:{fam}")
    return keys


def stage_declare(declared_by: str = "Misha Proskurin (via Claude)") -> int:
    from analysis._common._stats_utils import fdr_resolution
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    keys = family_keys()
    print(f"  fdr_resolution({len(keys)}, {N_SHIFT}): {fdr_resolution(len(keys), N_SHIFT, ctn.ALPHA)}")
    fam = nb.get_or_create_test_family(
        FAMILY_NAME, alpha=ctn.ALPHA,
        notes=("Merge day, five rats. Per (rat, event family, tier): two-sided circular-shift "
               "test of the rate-stratified RS-minus-FS difference in standardised event-locked "
               "rate change ([0,1) s minus [-2,-1) s), on movement-regressed rates. Per (rat, "
               "event family): connected (strict, split-excluded FS->RS inhibitory edge) minus "
               "matched unconnected FS->RS pairs in the across-event correlation of their "
               "changes, stratified label permutation. Raw rates, the 0.4 ms cut, the mean-RS "
               "and mean-FS components and all subspace (3A) results are descriptive. "
               f"(rat, family) cells with < {MIN_EVENTS} usable events are not declared."))
    existing = nb.family_denominator(fam.id)
    if existing.get("n_declared"):
        print(f"  family {fam.id} already declared: {existing}")
        return fam.id
    nb.declare_family_tests(fam.id, keys, declared_by=declared_by,
                            notes="cell_type_manifolds, declared 2026-12-07 before any test ran")
    print(f"  declared family {fam.id} with {len(keys)} tests: {keys}")
    return fam.id


# ---------------------------------------------------------------------------
# Stage: test
# ---------------------------------------------------------------------------

def _network_pairs(P: dict) -> pd.DataFrame:
    """FS->RS eligible pairs (waveform types) with connection label and strata."""
    d = P["d"]
    units = d["units"]
    wf = P["types"]["waveform"]
    n = len(units)
    dv, xx = units.dv_um.to_numpy(float), units.xx_um.to_numpy(float)
    D = np.hypot(dv[:, None] - dv[None, :], xx[:, None] - xx[None, :])
    elig = nw.eligible_pairs(units.n_spikes.to_numpy(), D, d["min_spikes"], d["min_dist_um"])
    pairs_ns, drop = ctn.edge_source(d, "nosplit")
    elig[d["pair_i"][drop], d["pair_j"][drop]] = False
    elig[d["pair_j"][drop], d["pair_i"][drop]] = False
    any_edge = np.zeros((n, n), bool)
    e_ns = pairs_ns[pairs_ns.conn != "none"]
    any_edge[e_ns.pre, e_ns.post] = True
    any_edge |= any_edge.T
    se = P["types"]["strict_edges"]
    se = se[se.sign == "inh"]
    conn = np.zeros((n, n), bool)
    conn[se.pre, se.post] = True
    I, J = np.nonzero(elig & (wf[:, None] == "FS") & (wf[None, :] == "RS"))
    lab = conn[I, J]
    keep = lab | ~any_edge[I, J]
    I, J, lab = I[keep], J[keep], lab[keep]
    rates = P["rates"]
    rb = np.full(n, -1)
    rb[wf == "RS"] = mf.rate_strata(rates[wf == "RS"], 3)
    db = np.digitize(D[I, J], NET_DIST_BINS_UM[1:-1])
    # strata within one presynaptic FS unit: its connected RS targets against its
    # unconnected RS partners at similar distance and target rate
    strata = I.astype(np.int64) * 100 + db * 10 + rb[J]
    return pd.DataFrame({"pre": I, "post": J, "connected": lab, "dist_um": D[I, J],
                         "stratum": strata})


def analyze_rat(rat: str, n_shift: int = N_SHIFT, n_perm: int = N_PERM,
                n_shift_3a: int = N_SHIFT_3A) -> dict:
    P = prepare(rat)
    L = P["L"]
    seed0 = 7000 + 100 * RATS.index(rat)
    n_bins = L["counts"].shape[0]
    ev = usable_events(P)
    rows, unit_rows, net_rows = [], [], []
    deltas = {}
    for fi, (fam, on) in enumerate(ev.items()):
        if on.size < MIN_EVENTS:
            rows.append({"rat": rat, "family": fam, "n_events": int(on.size),
                         "status": f"< {MIN_EVENTS} events"})
            continue
        for sig in SIGNALS:
            cs = mf._cumsum0(P["signals"][sig])
            for ti, tier in enumerate(TIERS + SENS_TIERS):
                types = P["types"][tier]
                cls = np.isin(types, ("FS", "RS"))
                strata = np.full(len(types), -1)
                strata[cls] = mf.rate_strata(P["rates"][cls], 5)
                res = mf.rs_fs_test(cs, P["sd"][sig], on, L["t0"], DT, n_bins, types, strata,
                                    n_shift=n_shift, seed=seed0 + 10 * fi + ti,
                                    valid_bins=P["valid"])
                rows.append({"rat": rat, "family": fam, "signal": sig, "tier": tier,
                             "status": "ok", "n_events": res["n_events"],
                             "contrast": res["contrast"], "p_contrast": res["p_contrast"],
                             "null_sd": float(np.std(res["null_contrast"])),
                             "mean_RS": res["mean_RS"], "p_mean_RS": res["p_mean_RS"],
                             "mean_FS": res["mean_FS"], "p_mean_FS": res["p_mean_FS"],
                             "n_RS": res["n_RS"], "n_FS": res["n_FS"]})
                if tier == "waveform":
                    deltas[(fam, sig)] = res["event_delta"]
                    unit_rows.append(pd.DataFrame({
                        "rat": rat, "family": fam, "signal": sig, "unit": np.arange(len(types)),
                        "type": types, "confirmed": P["types"]["confirmed"],
                        "type_ref04": P["types"]["ref04"], "rate_hz": P["rates"],
                        "change_sd": res["unit_change"]}))
        # network test on the primary signal
        npairs = _network_pairs(P)
        r = mf.pair_event_correlation(deltas[(fam, "moveres")], npairs.pre.to_numpy(),
                                      npairs.post.to_numpy())
        nt = mf.matched_connection_test(r, npairs.connected.to_numpy(), npairs.stratum.to_numpy(),
                                        n_perm=n_perm, seed=seed0 + 50 + fi)
        # descriptive: does the FS drop / RS rise coincide within connected pairs?
        um = deltas[(fam, "moveres")].mean(0)
        c = npairs[npairs.connected]
        net_rows.append({"rat": rat, "family": fam, "n_events": int(on.size), **nt,
                         "frac_conn_FSdown_RSup": float(np.mean((um[c.pre] < 0) & (um[c.post] > 0)))
                         if len(c) else np.nan})
    sub = subspaces(P, ev, n_shift_3a, seed0 + 90)
    return {"rat": rat, "recording": L["recording"], "rows": rows,
            "units": pd.concat(unit_rows, ignore_index=True) if unit_rows else pd.DataFrame(),
            "network": net_rows, "subspace": sub, "move_r2": P["move_r2"],
            "n_events": {k: int(v.size) for k, v in ev.items()},
            "n_units": int(len(P["rates"])),
            "tier_counts": {t: pd.Series(P["types"][t]).value_counts().to_dict()
                            for t in TIERS + SENS_TIERS}}


def subspaces(P: dict, ev: Dict[str, np.ndarray], n_shift: int, seed: int) -> dict:
    """3A, descriptive: decoders of continuous variables, event PCs, angles, loadings."""
    L = P["L"]
    k = int(round(DT_3A / DT))
    nb = L["counts"].shape[0] // k
    C = L["counts"][:nb * k].reshape(nb, k, -1).sum(1).astype(float)
    Xn = mf.smooth(np.sqrt(C), 1.0)
    Xn = (Xn - Xn.mean(0)) / np.where(Xn.std(0) > 0, Xn.std(0), 1)
    variables = {**L["movement"], **L["social"]}
    variables = {n: v for n, v in variables.items() if n in VARS_3A}
    dec, load = {}, {}
    wf = P["types"]["waveform"]
    cls = np.isin(wf, ("FS", "RS"))
    strata = np.full(len(wf), -1)
    strata[cls] = mf.rate_strata(P["rates"][cls], 5)
    for i, (name, v) in enumerate(variables.items()):
        y = np.nanmean(np.asarray(v[:nb * k], float).reshape(nb, k), 1) \
            if np.isfinite(v).any() else np.full(nb, np.nan)
        valid = np.isfinite(y)
        if valid.sum() < 1000:
            continue
        dec[name] = mf.decode_variable(Xn, y, valid, n_shift=n_shift, seed=seed + i)
        lo_ = mf.unit_loadings(Xn, y, valid)
        load[name] = {"loading": lo_, **mf.stratified_contrast(lo_, wf, strata)}
    Yz = mf.smooth(np.sqrt(L["counts"].astype(np.float32)), 2.0)
    Yz = (Yz - Yz.mean(0)) / np.where(Yz.std(0) > 0, Yz.std(0), 1)
    n_bins = L["counts"].shape[0]
    evs = {}
    for fam, on in ev.items():
        on = on[mf.valid_onsets(on, L["t0"], DT, n_bins, resp=(-2.0, 3.0), base=(-2.0, 3.0))]
        if on.size >= MIN_EVENTS:
            evs[fam] = mf.event_subspace(Yz, on, L["t0"], DT)
    bases = {f"event:{f}": e["basis"] for f, e in evs.items()}
    bases.update({f"decoder:{n}": r["weights"][:, None] for n, r in dec.items()})
    names = list(bases)
    rng = np.random.default_rng(seed)
    n_units = Xn.shape[1]
    ang = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A, B = bases[names[a]], bases[names[b]]
            rnd = [mf.principal_angles_deg(rng.standard_normal((n_units, A.shape[1])),
                                           rng.standard_normal((n_units, B.shape[1])))[0]
                   for _ in range(200)]
            ang.append({"a": names[a], "b": names[b],
                        "min_angle_deg": float(mf.principal_angles_deg(A, B)[0]),
                        "random_min_angle_p5": float(np.percentile(rnd, 5)),
                        "random_min_angle_median": float(np.median(rnd))})
    return {"decoders": {n: {kk: vv for kk, vv in r.items() if kk != "null_r2"} |
                         {"null_r2_p95": float(np.percentile(r["null_r2"], 95))}
                         for n, r in dec.items()},
            "loadings": load, "events": {f: {"var_explained": e["var_explained"],
                                             "mean_response": e["mean_response"], "t": e["t"]}
                                         for f, e in evs.items()},
            "angles": ang}


def stage_test(rats, **kw) -> None:
    from analysis._common._stats_utils import benjamini_hochberg
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    fam = nb.get_or_create_test_family(FAMILY_NAME, alpha=ctn.ALPHA)
    den = nb.family_denominator(fam.id)
    if not den.get("n_declared"):
        raise RuntimeError("declare the family first: --stage declare")
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for rat in rats:
        t = time.time()
        res = analyze_rat(rat, **kw)
        ctn._save(res, CACHE / f"p3result_{rat}.pkl")
        results.append(res)
        print(f"  {rat}: done in {time.time() - t:.0f} s", flush=True)
    write_tables([ctn._load(CACHE / f"p3result_{r}.pkl") for r in RATS
                  if (CACHE / f"p3result_{r}.pkl").exists()],
                 int(den["n_tests_for_correction"]))


def write_tables(results: List[dict], n_family: int) -> None:
    from analysis._common._stats_utils import benjamini_hochberg
    rs = pd.DataFrame([r for res in results for r in res["rows"]])
    net = pd.DataFrame([r for res in results for r in res["network"]])
    declared = set(family_keys([res["rat"] for res in results]))
    fam_p, fam_ref = [], []
    for i, r in rs.iterrows():
        if r.get("status") == "ok" and r.signal == "moveres" and r.tier in TIERS \
                and f"{r.tier}:{r.rat}:{r.family}" in declared:
            fam_p.append(r.p_contrast)
            fam_ref.append(("rs", i))
    for i, r in net.iterrows():
        if f"network:{r.rat}:{r.family}" in declared:
            fam_p.append(r.p)
            fam_ref.append(("net", i))
    p = np.asarray(fam_p, float)
    q = benjamini_hochberg(np.concatenate([p, np.ones(max(0, n_family - p.size))]))[:p.size]
    rs["q_family"] = np.nan
    net["q_family"] = np.nan
    for (kind, i), qq in zip(fam_ref, q):
        (rs if kind == "rs" else net).loc[i, "q_family"] = qq
    rs.to_csv(OUT / "rs_fs_change.csv", index=False)
    net.to_csv(OUT / "network_test.csv", index=False)
    pd.concat([res["units"] for res in results], ignore_index=True).to_csv(
        OUT / "unit_changes.csv", index=False)
    dec, ang, load, mv = [], [], [], []
    for res in results:
        s = res["subspace"]
        for n, r in s["decoders"].items():
            dec.append({"rat": res["rat"], "variable": n, "cv_r2": r["cv_r2"], "alpha": r["alpha"],
                        "null_r2_p95": r["null_r2_p95"], "p_shift": r["p_shift"],
                        "n_bins": r["n_bins"]})
        for n, r in s["loadings"].items():
            load.append({"rat": res["rat"], "variable": n,
                         **{k: v for k, v in r.items() if k != "loading"}})
        for a in s["angles"]:
            ang.append({"rat": res["rat"], **a})
        mv.append({"rat": res["rat"], "recording": res["recording"], "n_units": res["n_units"],
                   "move_r2_median": float(np.nanmedian(res["move_r2"])),
                   "move_r2_p90": float(np.nanpercentile(res["move_r2"], 90)),
                   **{f"n_{k}": v for k, v in res["n_events"].items()},
                   **{f"{t}_{k}": v for t, c in res["tier_counts"].items() for k, v in c.items()}})
    pd.DataFrame(dec).to_csv(OUT / "subspace_decoders.csv", index=False)
    pd.DataFrame(load).to_csv(OUT / "subspace_loadings.csv", index=False)
    pd.DataFrame(ang).to_csv(OUT / "subspace_angles.csv", index=False)
    pd.DataFrame(mv).to_csv(OUT / "rats.csv", index=False)
    print(f"  wrote tables to {OUT} ({p.size} family tests with results, {n_family} declared)")


# ---------------------------------------------------------------------------
# Stage: log
# ---------------------------------------------------------------------------

def stage_log(rats) -> None:
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    nb = LabNotebook()
    fam = nb.get_or_create_test_family(FAMILY_NAME, alpha=ctn.ALPHA)
    rs = pd.read_csv(OUT / "rs_fs_change.csv")
    net = pd.read_csv(OUT / "network_test.csv")
    for rat in rats:
        rec, cohort = ctn.MERGE[rat], ctn.COHORT[rat]
        a = rs[(rs.rat == rat) & rs.q_family.notna()]
        b = net[(net.rat == rat) & net.q_family.notna()]
        if a.empty and b.empty:
            continue
        dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG[cohort])
        fp = fingerprint_session(kilosort_path=dsm.get_kilosort_path())[0] or ""
        summary = {"status": "ok", "recording": rec,
                   "p_value": float(np.nanmin(np.concatenate([a.p_contrast, b.p]))),
                   **{f"{r.tier}:{r.family}": {"contrast": r.contrast, "p": r.p_contrast,
                                               "q_family": r.q_family, "n_events": r.n_events,
                                               "mean_RS": r.mean_RS, "mean_FS": r.mean_FS}
                      for r in a.itertuples()},
                   **{f"network:{r.family}": {"diff": r.diff, "p": r.p, "q_family": r.q_family,
                                              "n_connected": r.n_connected}
                      for r in b.itertuples()}}
        it = nb.log_iteration(ANALYSIS_ID, {"n_shift": N_SHIFT, "n_perm": N_PERM, "dt": DT,
                                            "resp": list(mf.RESP), "base": list(mf.BASE),
                                            "min_events": MIN_EVENTS, "min_gap_s": MIN_GAP_S,
                                            "move_lags": list(MOVE_LAGS),
                                            "families": {k: [list(v[0]), v[1]]
                                                         for k, v in FAMILIES.items()}},
                              summary, animal_id=rat.removeprefix("rat"), session_id=rec,
                              test_family_id=fam.id, seed=f"7000+100*rat_index",
                              dataset_fingerprint=fp, fingerprint_method="kilosort fingerprint")
        for r in a.itertuples():
            nb.record_family_test(fam.id, f"{r.tier}:{rat}:{r.family}", iteration_id=it.id,
                                  p_value=float(r.p_contrast))
        for r in b.itertuples():
            nb.record_family_test(fam.id, f"network:{rat}:{r.family}", iteration_id=it.id,
                                  p_value=float(r.p))
        print(f"  logged iteration {it.id} for {rat} ({len(a) + len(b)} family tests)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=["load", "declare", "test", "log"])
    ap.add_argument("--rats", nargs="+", default=list(RATS))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--n_shift", type=int, default=N_SHIFT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.stage == "load":
        stage_load(args.rats, args.refresh)
    elif args.stage == "declare":
        stage_declare()
    elif args.stage == "test":
        stage_test(args.rats, n_shift=args.n_shift)
    elif args.stage == "log":
        stage_log(args.rats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
