#!/usr/bin/env python3
"""FS/RS classification and the short-lag CCG network of five rats, over every
non-held-out recording.

Stages (each resumes from ``results/cell_type_network/cache/``):

``extract``   per recording: quality cells inside the quality window (rat631
              20251216_094334 cut at 7769 s, its acute drift event), waveform
              features from the modal template, and the Stark-Abeles test of every
              ordered pair >= 50 um apart with >= 1000 spikes each.
``classify``  per cohort: pool trough-to-peak over all extracted recordings, fit
              the FS/RS cut (GMM + KDE valley + guard band), label every unit, and
              the 0.4 ms reference cut beside it.
``declare``   declare the notebook family of enrichment tests (5 rats x 7 motifs x
              2 tiers) *before* any null is drawn.
``network``   per recording: edges, sign consistency (2/3 rule), tiers and
              ``--n_null`` constrained rewirings, for the data-driven classes and the
              0.4 ms cut.
``summarize`` pool per rat, enrichment, BH over the declared family, chronic
              tables, distance profiles, lags; CSVs in ``results/cell_type_network/``.
``log``       record the family tests and one iteration per rat in the notebook.

Statistical notes:
    * The edge test is per recording, BH per sign over all eligible ordered pairs.
    * The null moves edges, never node labels, and preserves each unit's E/I in-
      and out-degree, eligibility and each sign's distance-bin multiset, so the
      confirmed tier (which depends only on E/I out-degree) is identical in every
      null graph.
    * Per-rat pooling sums observed counts and the k-th null draw over that rat's
      recordings (independent nulls, same ``n_null``), so the pooled p-value is an
      exact permutation p for the summed statistic. Two-sided add-one p-values.
    * Units are sorted per recording and are not matched across days: chronic
      statements are about the population on each day.

Held-out days (20251212/15/19/22) are excluded by enumeration and refused by
``LabNotebook.assert_not_held_out`` before any load. Spike-only: no sync,
events or tracking are read.

Example::

    python -m analysis.cell_type_network.run_cell_type_network --stage extract --recordings merge
    python -m analysis.cell_type_network.run_cell_type_network --stage all --recordings all
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis._paths import results_dir                                    # noqa: E402
from analysis.cell_type_network import ccg_core as cc                       # noqa: E402
from analysis.cell_type_network import network as nw                        # noqa: E402
from analysis.cell_type_network import waveform_features as wf              # noqa: E402

ANALYSIS_ID = "ephys.cell_type_network"
RATS = ("rat631", "rat630", "rat4678", "rat4679", "rat5675")
COHORT = {"rat631": "cohort7", "rat630": "cohort7", "rat4678": "cohort9",
          "rat4679": "cohort9", "rat5675": "cohort9"}
CONFIG = {"cohort7": None, "cohort9": str(REPO_ROOT / "config" / "cohort9_paths.json")}
HELD_OUT_DAYS = ("20251212", "20251215", "20251219", "20251222")
MERGE = {"rat631": "20251216_094334", "rat630": "20251216_094334",
         "rat4678": "20260929_095542", "rat4679": "20260929_095542",
         "rat5675": "20260929_095542"}
TRUNCATE_S = {("rat631", "20251216_094334"): 7769.0}    # acute drift event (unit_stability)
MIN_DURATION_S = 900.0
MIN_DIST_UM = 50.0
MIN_SPIKES = 1000
ALPHA = 0.05
MIN_EDGES, MIN_FRAC = 3, 2 / 3
N_NULL = 5000
THIN_PER_EDGE = 100
BURN_IN_PER_EDGE = 2000
TIERS = ("waveform", "confirmed")
# main   : data-driven FS/RS, Stark-Abeles edges (the declared family)
# ref04  : the 0.4 ms cut of make_figure3, same edges
# strict : data-driven FS/RS, edges whose causal window also beats its mirror at
#          one-sided binomial p < STRICT_P_ASYM (added 2026-12-06 after seeing that
#          FS->X "excitation" and RS->RS edges have mirror windows ~0.3-0.4 as
#          elevated as the causal one: symmetric synchrony, not monosynaptic)
# nosplit / strict_nosplit : the same, after the split-unit exclusion
#          (``ccg_core.SPLIT_RULE``, decision 2026-12-07): flagged pairs leave the
#          eligible set in both directions and BH is redone over the rest.
#          Appended, so the seeds of the first three are unchanged.
VARIANTS = ("main", "ref04", "strict", "nosplit", "strict_nosplit")
STRICT_P_ASYM = 0.01
FAMILY_NAME = "cell_type_network: FS/RS motif enrichment vs constrained rewiring (5 rats)"
DRIFT_FLAG = {"p95_step_um": 10.0, "range_1min_um": 40.0}

OUT = results_dir("cell_type_network")
CACHE = OUT / "cache"
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def targets(rats=RATS, which: str = "all") -> List[Tuple[str, str, str]]:
    """(rat, recording, cohort) for every loadable, non-held-out recording."""
    if which == "merge":
        return [(r, MERGE[r], COHORT[r]) for r in rats]
    from analysis.unit_stability.run_unit_stability import cohort_recordings
    out = []
    for cohort in sorted({COHORT[r] for r in rats}):
        for animal, rec in cohort_recordings(cohort):
            if animal in rats and rec[:8] not in HELD_OUT_DAYS:
                out.append((animal, rec, cohort))
    return sorted(out, key=lambda x: (RATS.index(x[0]), x[1]))


def gate(rat: str, rec: str, cohort: str) -> None:
    from database.lab_notebook import LabNotebook
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort=cohort, multi_animal=False)


def _cache(kind: str, rat: str, rec: str, variant: str = "") -> Path:
    return CACHE / f"{kind}_{rat}_{rec}{'_' + variant if variant else ''}.pkl"


def _save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _load(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Stage: extract
# ---------------------------------------------------------------------------

def extract_one(rat: str, rec: str, cohort: str) -> dict:
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import _locate_ks_folder, load_kilosort_data

    gate(rat, rec, cohort)
    t0 = time.time()
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=CONFIG[cohort])
    ks = load_kilosort_data(dsm.get_kilosort_path())
    ks_folder = _locate_ks_folder(Path(dsm.get_kilosort_path()))
    res = ks.filter_cells_by_firing_patterns()
    passed = set(int(c) for c in res["passed_clusters"])
    only_ceiling = [c for c, r in res["failed_clusters"].items()
                    if len(r) == 1 and r[0].startswith("firing_rate_too_high")]
    lo, hi = ks.quality_ephys_window()
    hi = min(hi, TRUNCATE_S.get((rat, rec), np.inf))
    if hi - lo < MIN_DURATION_S:
        raise RuntimeError(f"window {hi - lo:.0f} s < {MIN_DURATION_S:.0f} s")
    index = {int(c): i for i, c in enumerate(ks.ks_ids)}
    cids = [int(c) for c in ks.ks_ids if int(c) in passed]
    spikes, dv, xx = [], [], []
    for c in cids:
        st = np.asarray(ks.spike_times_by_cell[index[c]], dtype=np.float64)
        st = np.sort(st[(st >= lo) & (st <= hi)])
        spikes.append(st)
        dv.append(float(ks.DV[index[c]]))
        xx.append(float(ks.XX[index[c]]))
    units, waves = wf.waveform_table(ks_folder, cids, spikes)
    units["dv_um"], units["xx_um"] = dv, xx
    units["n_spikes"] = [s.size for s in spikes]
    units["rate_hz"] = units.n_spikes / (hi - lo)
    units.insert(0, "unit", np.arange(len(cids)))
    t1 = time.time()
    conn = cc.connectivity_tests(spikes, np.array(dv), np.array(xx), min_dist_um=MIN_DIST_UM,
                                 min_spikes=MIN_SPIKES, alpha=ALPHA)
    pairs = conn.pop("pairs")
    for col in ("obs", "pred", "mirror", "z", "p_exc", "p_inh", "q_exc", "q_inh",
                "dist_um", "ddepth_um", "lag_peak_ms", "lag_trough_ms"):
        pairs[col] = pairs[col].astype(np.float32)
    for col in ("pre", "post", "pair"):
        pairs[col] = pairs[col].astype(np.int32)
    n_e, n_i = int((pairs.conn == "exc").sum()), int((pairs.conn == "inh").sum())
    print(f"  {rat} {rec}: {len(cids)} quality cells, window [{lo:.0f}, {hi:.0f}] s, "
          f"{conn['n_eligible_pairs']} eligible pairs, {n_e} exc / {n_i} inh edges "
          f"(load+waveforms {t1 - t0:.0f} s, CCG {time.time() - t1:.0f} s)", flush=True)
    return {"rat": rat, "recording": rec, "cohort": cohort, "date": rec[:8],
            "window": (float(lo), float(hi)), "truncated": (rat, rec) in TRUNCATE_S,
            "n_clusters": len(ks.ks_ids), "n_quality": len(cids),
            "n_failed_only_rate_ceiling": len(only_ceiling),
            "units": units, "waveforms": waves, "pairs": pairs, **conn}


def stage_extract(tg, refresh: bool = False) -> list:
    failures = []
    for rat, rec, cohort in tg:
        path = _cache("extract", rat, rec)
        if path.exists() and not refresh:
            continue
        try:
            _save(extract_one(rat, rec, cohort), path)
        except Exception as exc:                        # noqa: BLE001 - recorded, run continues
            if exc.__class__.__name__ in ("HoldoutViolation", "HoldoutIndeterminate"):
                raise
            failures.append({"rat": rat, "recording": rec, "error": repr(exc)})
            print(f"  FAILED {rat} {rec}: {exc!r}", flush=True)
            traceback.print_exc()
    if failures:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(OUT / "extract_failures.csv", index=False)
    return failures


def _extracted(tg) -> List[dict]:
    out = []
    for rat, rec, _ in tg:
        p = _cache("extract", rat, rec)
        if p.exists():
            out.append(_load(p))
    return out


# ---------------------------------------------------------------------------
# Stage: classify
# ---------------------------------------------------------------------------

def stage_classify(tg) -> dict:
    ex = _extracted(tg)
    units = pd.concat([d["units"].assign(rat=d["rat"], recording=d["recording"],
                                         cohort=d["cohort"]) for d in ex], ignore_index=True)
    fits = {}
    for cohort, sub in units.groupby("cohort"):
        fits[cohort] = wf.fit_fs_rs(sub.t2p_ms.to_numpy())
        merge = sub[sub.apply(lambda r: MERGE.get(r.rat) == r.recording, axis=1)]
        fits[cohort + "_merge_only"] = (wf.fit_fs_rs(merge.t2p_ms.to_numpy())
                                        if len(merge) >= 20 else None)
    units["type"] = "unclassified"
    for cohort, sub in units.groupby("cohort"):
        units.loc[sub.index, "type"] = wf.apply_fs_rs(sub.t2p_ms.to_numpy(), fits[cohort])
    units["type_ref04"] = wf.apply_reference_cut(units.t2p_ms.to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    units.to_csv(OUT / "units.csv", index=False)
    with open(OUT / "classifier.json", "w") as fh:
        json.dump({k: _jsonable(v) for k, v in fits.items()}, fh, indent=2)
    _save({"fits": fits}, CACHE / "classifier.pkl")
    for cohort in sorted(units.cohort.unique()):
        f = fits[cohort]
        s = units[units.cohort == cohort]
        print(f"  {cohort}: n={f['n']} BIC1={f['bic1']:.0f} BIC2={f['bic2']:.0f} "
              f"valley={f['valley']} cut={f['cut']:.3f} band=[{f['fs_max']:.3f}, {f['rs_min']:.3f}] "
              f"-> {s.type.value_counts().to_dict()}; 0.4 ms: {s.type_ref04.value_counts().to_dict()}")
    return fits


def _jsonable(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def _fit_key(cohort: str) -> tuple:
    f = _load(CACHE / "classifier.pkl")["fits"][cohort]
    return (round(f["cut"], 6), round(f["fs_max"], 6), round(f["rs_min"], 6), f["n"])


def _types_for(d: dict, units_all: pd.DataFrame, variant: str) -> np.ndarray:
    u = units_all[(units_all.rat == d["rat"]) & (units_all.recording == d["recording"])]
    u = u.set_index("unit").loc[d["units"].unit]
    return u["type_ref04" if variant == "ref04" else "type"].to_numpy(dtype=object)


# ---------------------------------------------------------------------------
# Stage: declare / network
# ---------------------------------------------------------------------------

def family_keys() -> List[str]:
    return [f"{tier}:{rat}:{m}" for tier in TIERS for rat in RATS for m in nw.MOTIFS]


def stage_declare(declared_by: str = "Misha Proskurin (via Claude)") -> int:
    from analysis._common._stats_utils import fdr_resolution
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    keys = family_keys()
    res = fdr_resolution(len(keys), N_NULL, ALPHA)
    print(f"  fdr_resolution({len(keys)}, {N_NULL}): {res}")
    fam = nb.get_or_create_test_family(
        FAMILY_NAME, alpha=ALPHA,
        notes=("Two-sided enrichment of directed (FS->FS, FS->RS, RS->FS, RS->RS) and "
               "reciprocal (FS<->FS, RS<->RS, FS<->RS) motifs over a degree-, sign-, "
               "eligibility- and distance-preserving rewiring null, pooled per rat over "
               "all non-held-out recordings; tiers waveform and confirmed (2/3 sign rule). "
               "Declared before any null was drawn. The 0.4 ms cut is a sensitivity "
               "analysis, not in the family."))
    existing = nb.family_denominator(fam.id)
    if existing.get("n_declared"):
        print(f"  family {fam.id} already declared: {existing}")
        return fam.id
    nb.declare_family_tests(fam.id, keys, declared_by=declared_by,
                            notes="cell_type_network enrichment, declared 2026-12-06")
    print(f"  declared family {fam.id} with {len(keys)} tests")
    return fam.id


def split_pairs(d: dict) -> Tuple[np.ndarray, pd.DataFrame]:
    """Pair ids flagged by the split-unit rule among the stored CCGs, and the features.

    Every pair significant in either direction has a stored CCG, so every edge is
    checked; untested non-edges stay eligible.
    """
    nsp = d["units"].n_spikes.to_numpy()
    k = d["ccg_pairs"]
    f = cc.split_unit_features(d["ccg"], d["pred"], nsp[d["pair_i"][k]], nsp[d["pair_j"][k]],
                               d["params"])
    f.insert(0, "pair", k)
    return k[f.flag.to_numpy()], f


def edge_source(d: dict, variant: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """(pairs table, pair ids removed from eligibility) for a variant."""
    if variant.endswith("nosplit"):
        drop, _ = split_pairs(d)
        return cc.exclude_pairs(d["pairs"], drop, ALPHA), drop
    return d["pairs"], np.zeros(0, np.int64)


def _network_inputs(d: dict, types: np.ndarray, strict: bool, variant: str) -> tuple:
    """Distances, eligibility, edges, sign status and tiers of one recording/variant."""
    units = d["units"]
    dv, xx = units.dv_um.to_numpy(float), units.xx_um.to_numpy(float)
    D = np.hypot(dv[:, None] - dv[None, :], xx[:, None] - xx[None, :])
    elig = nw.eligible_pairs(units.n_spikes.to_numpy(), D, d["min_spikes"], d["min_dist_um"])
    pairs, drop = edge_source(d, variant)
    if drop.size:
        elig[d["pair_i"][drop], d["pair_j"][drop]] = False
        elig[d["pair_j"][drop], d["pair_i"][drop]] = False
    edges = nw.edge_table(pairs)
    if strict:
        edges = edges[edges.p_asym < STRICT_P_ASYM].reset_index(drop=True)
    cons = nw.sign_consistency(edges, types, MIN_EDGES, MIN_FRAC)
    tiers = nw.tier_types(types, cons)
    return D, elig, drop, edges, cons, tiers


def network_one(d: dict, types: np.ndarray, n_null: int, seed: int,
                strict: bool = False, variant: str = "main") -> dict:
    units = d["units"]
    n = len(units)
    D, elig, drop, edges, cons, tiers = _network_inputs(d, types, strict, variant)
    ns = nw.null_stats(edges, n, elig, D, tiers, n_null=n_null,
                       thin_per_edge=THIN_PER_EDGE,
                       burn_in_per_edge=BURN_IN_PER_EDGE, seed=seed)
    rb = nw.rate_bins(units.rate_hz.to_numpy(float))
    ns_rate = nw.null_stats(edges, n, elig, D, tiers, n_null=n_null,
                            thin_per_edge=THIN_PER_EDGE,
                            burn_in_per_edge=BURN_IN_PER_EDGE, seed=seed + 7919 * n_null,
                            rate_bin=rb)
    ns["null_rate"] = ns_rate["null"]
    ns["accepted_swaps_rate"] = ns_rate["accepted_swaps"]
    dbin = nw.distance_bins(D)
    nd = len(nw.DIST_BINS_UM) - 1
    denom = {t: nw.eligible_counts(elig, nw._type_code(v), dbin, nd) for t, v in tiers.items()}
    return {"rat": d["rat"], "recording": d["recording"], "cohort": d["cohort"],
            "date": d["date"], "edges": edges, "consistency": cons, "tiers": tiers,
            "types": types, "denominators": denom, "n_split_pairs_dropped": int(drop.size),
            **ns}


def stage_network(tg, n_null: int = N_NULL, refresh: bool = False, variants=VARIANTS) -> None:
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    fam = nb.get_or_create_test_family(FAMILY_NAME, alpha=ALPHA)
    if not nb.family_denominator(fam.id).get("n_declared"):
        raise RuntimeError("declare the family first: --stage declare")
    units_all = pd.read_csv(OUT / "units.csv")
    all_recs = targets(RATS, "all")
    for d in _extracted(tg):
        # seed fixed by (rat, recording), whatever subset this process runs
        own = [rec for r, rec, _ in all_recs if r == d["rat"]]
        k = own.index(d["recording"]) if d["recording"] in own else 99
        for variant in variants:
            path = _cache("network", d["rat"], d["recording"], variant)
            fit = _fit_key(d["cohort"]) + ((variant,) if variant != "main" else ())                 if variant != "ref04" else "ref04"
            if path.exists() and not refresh and _load(path).get("classifier") == fit                     and _load(path)["null"]["waveform"].shape[0] == n_null                     and "null_rate" in _load(path):
                continue
            t = time.time()
            seed = 1000 * RATS.index(d["rat"]) + k * 10 + VARIANTS.index(variant)
            res = network_one(d, _types_for(d, units_all, variant), n_null, seed * 100003,
                              strict=variant.startswith("strict"), variant=variant)
            res["variant"], res["seed"], res["classifier"] = variant, seed, fit
            _save(res, path)
            st = res["consistency"].status.value_counts().to_dict()
            print(f"  {d['rat']} {d['recording']} [{variant}]: {res['n_edges']} edges, "
                  f"sign status {st}, mean accepted swaps {res['accepted_swaps'].mean():.0f} "
                  f"(rate-matched {res['accepted_swaps_rate'].mean():.0f}) /"
                  f"{res['n_swaps_attempted']} ({time.time() - t:.0f} s)", flush=True)


RECIP_VARIANTS = ("main", "nosplit")


def stage_recipdist(tg, refresh: bool = False, variants=RECIP_VARIANTS) -> None:
    """Reciprocal pairs per distance bin, observed and under the main null.

    The network caches keep only summary statistics of each null graph, so the main
    null chain is replayed from its stored seed with ``recip_dist_stats`` added. The
    replay must reproduce the cached null of every tier exactly, or nothing is saved:
    that is the proof that these are the same 5000 graphs behind the enrichment
    results. The rate-matched chain is not replayed.
    """
    units_all = pd.read_csv(OUT / "units.csv")
    for d in _extracted(tg):
        for variant in variants:
            src = _cache("network", d["rat"], d["recording"], variant)
            out = _cache("recipdist", d["rat"], d["recording"], variant)
            if not src.exists() or (out.exists() and not refresh):
                continue
            t = time.time()
            net = _load(src)
            types = _types_for(d, units_all, variant)
            D, elig, _, edges, _, tiers = _network_inputs(d, types, variant.startswith("strict"),
                                                         variant)
            if len(edges) != net["n_edges"]:
                raise RuntimeError(f"{src.name}: {len(edges)} edges now, {net['n_edges']} cached")
            n_null = net["null"]["waveform"].shape[0]
            ns = nw.null_stats(edges, len(d["units"]), elig, D, tiers, n_null=n_null,
                               thin_per_edge=THIN_PER_EDGE, burn_in_per_edge=BURN_IN_PER_EDGE,
                               seed=net["seed"] * 100003, extra_fn=nw.recip_dist_stats)
            for tier in tiers:
                if not (np.array_equal(ns["null"][tier], net["null"][tier]) and
                        np.array_equal(ns["observed"][tier], net["observed"][tier])):
                    raise RuntimeError(f"{src.name} [{tier}]: replayed chain differs from the cache")
            nd = len(nw.DIST_BINS_UM) - 1
            _save({"rat": d["rat"], "recording": d["recording"], "variant": variant,
                   "seed": net["seed"], "names": nw.recip_dist_names(nd),
                   "observed": ns["extra_observed"], "null": ns["extra_null"],
                   "n_testable": {tier: nw.eligible_counts(elig, nw._type_code(v),
                                                           nw.distance_bins(D),
                                                           nd)["reciprocal_by_dist"]
                                  for tier, v in tiers.items()},
                   "verified_against": src.name}, out)
            tot = {t: int(ns["extra_observed"][t].sum()) for t in tiers}
            print(f"  {d['rat']} {d['recording']} [{variant}]: replay verified, reciprocal pairs "
                  f"{tot} ({time.time() - t:.0f} s)", flush=True)


def summarize_recipdist(tg, variants=RECIP_VARIANTS) -> pd.DataFrame:
    """Rows like ``distance_profiles.csv`` for the reciprocal motifs (null mode main)."""
    nd = len(nw.DIST_BINS_UM) - 1
    rows = []
    for variant in variants:
        rd = [_load(_cache("recipdist", r, rec, variant)) for r, rec, _ in tg
              if _cache("recipdist", r, rec, variant).exists()]
        for rat in RATS + ("all",):
            sel = [x for x in rd if rat == "all" or x["rat"] == rat]
            if not sel:
                continue
            for tier in TIERS:
                obs = np.sum([x["observed"][tier] for x in sel], axis=0).reshape(3, nd)
                null = np.sum([x["null"][tier] for x in sel], axis=0).reshape(-1, 3, nd)
                den = np.sum([x["n_testable"][tier] for x in sel], axis=0)
                for mi, m in enumerate(nw.RECIPROCAL):
                    for b in range(nd):
                        nl = null[:, mi, b]
                        rows.append({"variant": variant, "null_mode": "main", "rat": rat,
                                     "tier": tier, "motif": m, "n_recordings": len(sel),
                                     "bin_lo_um": nw.DIST_BINS_UM[b],
                                     "bin_hi_um": nw.DIST_BINS_UM[b + 1],
                                     "n_testable": int(den[mi, b]), "obs": int(obs[mi, b]),
                                     "null_mean": float(nl.mean()),
                                     "null_lo": float(np.percentile(nl, 2.5)),
                                     "null_hi": float(np.percentile(nl, 97.5)),
                                     "p_two_sided": float(min(1.0, 2 * min(
                                         (1 + np.sum(nl >= obs[mi, b])) / (nl.size + 1),
                                         (1 + np.sum(nl <= obs[mi, b])) / (nl.size + 1))))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "distance_profiles_reciprocal.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Stage: summarize
# ---------------------------------------------------------------------------

def _drift_flags() -> pd.DataFrame:
    p = results_dir("unit_stability") / "drift_by_recording.csv"
    if not p.exists():
        return pd.DataFrame(columns=["rat", "recording", "drift_flag"])
    d = pd.read_csv(p, dtype={"recording": str})
    d["drift_flag"] = ((d.p95_step_um >= DRIFT_FLAG["p95_step_um"]) |
                       (d.range_1min_um >= DRIFT_FLAG["range_1min_um"]))
    return d.rename(columns={"animal": "rat"})[["rat", "recording", "drift_flag",
                                                "p95_step_um", "range_1min_um"]]


def _pooled(nets: List[dict], tier: str) -> tuple:
    obs = np.sum([n["observed"][tier] for n in nets], axis=0)
    null = np.sum([n["null"][tier] for n in nets], axis=0)
    return obs, null


COMBOS = (("main", "main"), ("main", "rate_matched"), ("ref04", "main"), ("strict", "main"),
          ("strict", "rate_matched"), ("nosplit", "main"), ("nosplit", "rate_matched"),
          ("strict_nosplit", "main"), ("strict_nosplit", "rate_matched"))


def _net(path: Path, mode: str) -> dict:
    n = _load(path)
    if mode == "rate_matched":
        n["null"] = n["null_rate"]
    return n


def stage_summarize(tg, combos=COMBOS) -> None:
    from analysis._common._stats_utils import benjamini_hochberg
    from scipy.stats import kendalltau

    ex = {(d["rat"], d["recording"]): d for d in _extracted(tg)}
    drift = _drift_flags()
    drift_set = {(r.rat, r.recording) for r in drift.itertuples() if r.drift_flag}
    OUT.mkdir(parents=True, exist_ok=True)
    rec_rows, rat_rows, lag_rows, dist_rows, cons_rows, het_rows = [], [], [], [], [], []
    for variant, mode in combos:
        nets = [_net(_cache("network", r, rec, variant), mode) for (r, rec) in ex
                if _cache("network", r, rec, variant).exists()]
        if not nets:
            continue
        names = nets[0]["names"]
        nd = len(nw.DIST_BINS_UM) - 1
        for n in nets:
            d = ex[(n["rat"], n["recording"])]
            base = {"variant": variant, "null_mode": mode, "rat": n["rat"], "recording": n["recording"],
                    "date": n["date"], "cohort": n["cohort"],
                    "drift_flag": (n["rat"], n["recording"]) in drift_set,
                    "n_quality": d["n_quality"], "n_FS": int((n["types"] == "FS").sum()),
                    "n_RS": int((n["types"] == "RS").sum()),
                    "n_unclassified": int((n["types"] == "unclassified").sum()),
                    "n_eligible_pairs": d["n_eligible_pairs"], "n_edges": n["n_edges"],
                    "n_exc": int((n["edges"].sign == "exc").sum()),
                    "n_inh": int((n["edges"].sign == "inh").sum()),
                    "window_s": d["window"][1] - d["window"][0]}
            c = n["consistency"]
            for t in nw.TYPES:
                ct = c[c.type == t].status.value_counts()
                for s in ("confirmed", "violating", "mixed", "too_few"):
                    base[f"{t}_{s}"] = int(ct.get(s, 0))
            for tier in TIERS:
                en = nw.enrichment(n["observed"][tier], n["null"][tier]).assign(stat=names)
                den = n["denominators"][tier]
                for m in nw.MOTIFS:
                    r = en[en.stat == m].iloc[0]
                    if m in nw.DIRECTED:
                        nden = int(den["directed"][nw.DIRECTED.index(m)])
                    else:
                        nden = int(den["reciprocal"][nw.RECIPROCAL.index(m)])
                    rec_rows.append({**base, "tier": tier, "motif": m, "n_testable": nden,
                                     **r.drop("stat").to_dict()})
            # lags of every edge, by presynaptic type
            e = n["edges"].assign(pre_type=n["types"][n["edges"].pre],
                                  post_type=n["types"][n["edges"].post],
                                  pre_status=c.status.to_numpy()[n["edges"].pre])
            if mode != "main":
                continue
            lag_rows.append(e.assign(variant=variant, rat=n["rat"], recording=n["recording"]))
            cons_rows.append(c.assign(variant=variant, rat=n["rat"], recording=n["recording"],
                                      cluster_id=d["units"].cluster_id.to_numpy(),
                                      t2p_ms=d["units"].t2p_ms.to_numpy(),
                                      rate_hz=d["units"].rate_hz.to_numpy()))
        # per-rat pooled (+ all-rats pooled), and distance profiles
        for rat in RATS + ("all",):
            rn = [n for n in nets if rat == "all" or n["rat"] == rat]
            if not rn:
                continue
            for subset, sel in (("all_recordings", rn),
                                ("no_drift", [n for n in rn
                                              if (n["rat"], n["recording"]) not in drift_set])):
                if not sel:
                    continue
                for tier in TIERS:
                    obs, null = _pooled(sel, tier)
                    en = nw.enrichment(obs, null).assign(stat=names)
                    for m in nw.MOTIFS:
                        r = en[en.stat == m].iloc[0]
                        rat_rows.append({"variant": variant, "null_mode": mode,
                                         "subset": subset, "rat": rat,
                                         "tier": tier, "motif": m, "n_recordings": len(sel),
                                         **r.drop("stat").to_dict()})
                    if subset != "all_recordings":
                        continue
                    den = np.sum([n["denominators"][tier]["directed_by_dist"] for n in sel], axis=0)
                    for mi, m in enumerate(nw.DIRECTED):
                        cols = [names.index(f"{m}|d{b}") for b in range(nd)]
                        o, nl = obs[cols], null[:, cols]
                        for b in range(nd):
                            dist_rows.append({"variant": variant, "null_mode": mode,
                                              "rat": rat, "tier": tier,
                                              "motif": m, "bin_lo_um": nw.DIST_BINS_UM[b],
                                              "bin_hi_um": nw.DIST_BINS_UM[b + 1],
                                              "n_testable": int(den[mi, b]), "obs": int(o[b]),
                                              "null_mean": float(nl[:, b].mean()),
                                              "null_lo": float(np.percentile(nl[:, b], 2.5)),
                                              "null_hi": float(np.percentile(nl[:, b], 97.5))})
    rec = pd.DataFrame(rec_rows)
    rat_df = pd.DataFrame(rat_rows)
    # BH over the declared family: main variant, all recordings, the five rats
    fam = rat_df[(rat_df.variant == "main") & (rat_df.null_mode == "main") &
                 (rat_df.subset == "all_recordings") & (rat_df.rat != "all")].copy()
    # pad to the declared denominator: a declared test with no result enters as p = 1
    n_declared = len(family_keys())
    p = fam.p_two_sided.to_numpy()
    fam["q_family"] = benjamini_hochberg(np.concatenate([p, np.ones(max(0, n_declared - p.size))]))[:p.size]
    keys = ["variant", "null_mode", "subset", "rat", "tier", "motif"]
    rat_df = rat_df.merge(fam[keys + ["q_family"]], how="left", on=keys)
    # chronic: heterogeneity across recordings within rat, across rats, trend over days
    for variant, mode in combos:
        for tier in TIERS:
            for m in nw.MOTIFS:
                sub = rec[(rec.variant == variant) & (rec.null_mode == mode) &
                          (rec.tier == tier) & (rec.motif == m)]
                for rat in RATS:
                    s = sub[sub.rat == rat].sort_values("recording")
                    if len(s) < 2:
                        continue
                    q = nw.cochran_q(s.log2_ratio, s.log2_ratio_null_sd)
                    day = pd.to_datetime(s.date).map(pd.Timestamp.toordinal)
                    tau = kendalltau(day, s.log2_ratio) if s.log2_ratio.nunique() > 1 else None
                    pooled = rat_df[(rat_df.variant == variant) & (rat_df.null_mode == mode) &
                                    (rat_df.rat == rat) &
                                    (rat_df.tier == tier) & (rat_df.motif == m) &
                                    (rat_df.subset == "all_recordings")].log2_ratio
                    sign = np.sign(pooled.iloc[0]) if len(pooled) else np.nan
                    het_rows.append({"variant": variant, "null_mode": mode, "tier": tier,
                                     "motif": m, "scope": rat,
                                     "test": "across_recordings", **q,
                                     "frac_same_sign_as_pooled": float(np.mean(
                                         np.sign(s.log2_ratio) == sign)) if sign else np.nan,
                                     "kendall_tau_vs_day": tau.statistic if tau else np.nan,
                                     "kendall_p": tau.pvalue if tau else np.nan})
                rr = rat_df[(rat_df.variant == variant) & (rat_df.null_mode == mode) &
                            (rat_df.tier == tier) &
                            (rat_df.motif == m) & (rat_df.subset == "all_recordings") &
                            (rat_df.rat != "all")]
                q = nw.cochran_q(rr.log2_ratio, rr.log2_ratio_null_sd)
                het_rows.append({"variant": variant, "null_mode": mode, "tier": tier,
                                 "motif": m, "scope": "rats",
                                 "test": "across_rats", **q})
    rec.to_csv(OUT / "enrichment_by_recording.csv", index=False)
    rat_df.to_csv(OUT / "enrichment_by_rat.csv", index=False)
    pd.DataFrame(het_rows).to_csv(OUT / "heterogeneity.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(OUT / "distance_profiles.csv", index=False)
    pd.concat(lag_rows, ignore_index=True).to_csv(OUT / "edges.csv", index=False)
    pd.concat(cons_rows, ignore_index=True).to_csv(OUT / "sign_consistency.csv", index=False)
    meta = pd.DataFrame([{"rat": d["rat"], "recording": d["recording"], "cohort": d["cohort"],
                          "window_lo": d["window"][0], "window_hi": d["window"][1],
                          "truncated": d["truncated"], "n_clusters": d["n_clusters"],
                          "n_quality": d["n_quality"],
                          "n_failed_only_rate_ceiling": d["n_failed_only_rate_ceiling"],
                          "n_eligible_pairs": d["n_eligible_pairs"]} for d in ex.values()])
    meta.to_csv(OUT / "recordings.csv", index=False)
    print(f"  wrote {len(rec)} recording rows, {len(rat_df)} rat rows to {OUT}")


# ---------------------------------------------------------------------------
# Stage: log
# ---------------------------------------------------------------------------

def stage_log(tg) -> None:
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    nb = LabNotebook()
    fam = nb.get_or_create_test_family(FAMILY_NAME, alpha=ALPHA)
    rat_df = pd.read_csv(OUT / "enrichment_by_rat.csv")
    fam_rows = rat_df[(rat_df.variant == "main") & (rat_df.null_mode == "main") &
                      (rat_df.subset == "all_recordings") & (rat_df.rat != "all")]
    recs = pd.read_csv(OUT / "recordings.csv", dtype={"recording": str})
    for rat in RATS:
        sub = fam_rows[fam_rows.rat == rat]
        if sub.empty:
            continue
        rr = recs[recs.rat == rat]
        fps = []
        for rec, cohort in zip(rr.recording, rr.cohort):
            dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=CONFIG[cohort])
            fps.append(fingerprint_session(kilosort_path=dsm.get_kilosort_path())[0] or "")
        import hashlib
        fp = hashlib.sha256("|".join(fps).encode()).hexdigest()[:16]
        summary = {"status": "ok", "n_recordings": int(len(rr)),
                   "recordings": rr.recording.tolist(),
                   "p_value": float(sub.p_two_sided.min()),
                   **{f"{r.tier}:{r.motif}": {"obs": r.obs, "null_mean": round(r.null_mean, 2),
                                              "ratio": r.ratio, "p": r.p_two_sided,
                                              "q_family": r.q_family}
                      for r in sub.itertuples()}}
        it = nb.log_iteration(ANALYSIS_ID, {"n_null": N_NULL, "min_dist_um": MIN_DIST_UM,
                                            "min_spikes": MIN_SPIKES, "alpha": ALPHA,
                                            "min_edges": MIN_EDGES, "min_frac": MIN_FRAC,
                                            "thin_per_edge": THIN_PER_EDGE, "burn_in_per_edge": BURN_IN_PER_EDGE,
                                            "recordings": "all non-held-out"},
                              summary, animal_id=rat.removeprefix("rat"),
                              session_id=MERGE[rat], test_family_id=fam.id,
                              seed=f"rat-index*1000 (see network cache)",
                              dataset_fingerprint=fp, fingerprint_method="sha256 of per-recording kilosort fingerprints")
        for r in sub.itertuples():
            nb.record_family_test(fam.id, f"{r.tier}:{rat}:{r.motif}", iteration_id=it.id,
                                  p_value=float(r.p_two_sided))
        print(f"  logged iteration {it.id} for {rat} ({len(sub)} family tests)")


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["extract", "classify", "declare", "network", "recipdist",
                             "summarize", "log", "all"])
    ap.add_argument("--recordings", choices=["merge", "all"], default="all")
    ap.add_argument("--rats", nargs="+", default=list(RATS))
    ap.add_argument("--n_null", type=int, default=N_NULL)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    tg = targets(tuple(args.rats), args.recordings)
    print(f"{len(tg)} recordings: " + ", ".join(f"{r}/{rec}" for r, rec, _ in tg), flush=True)
    st = args.stage
    if st in ("extract", "all"):
        stage_extract(tg, args.refresh)
    if st in ("classify", "all"):
        stage_classify(targets(RATS, args.recordings))
    if st == "declare":
        stage_declare()
    if st in ("network", "all"):
        stage_network(tg, args.n_null, args.refresh, tuple(args.variants))
    if st == "recipdist":
        rv = tuple(args.variants) if args.variants != list(VARIANTS) else RECIP_VARIANTS
        stage_recipdist(tg, args.refresh, rv)
    if st in ("summarize", "all"):
        stage_summarize(targets(RATS, args.recordings))
        summarize_recipdist(targets(RATS, args.recordings))
    if st == "log":
        stage_log(targets(RATS, "all"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
