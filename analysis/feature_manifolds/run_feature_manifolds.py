#!/usr/bin/env python3
"""Feature manifolds: do subpopulations of units, or subspaces of population
activity, selectively encode different behavioural features, and how much do those
subspaces overlap? Merge day of the five rats (631, 630, 4678, 4679, 5675).

Stages (each resumes from ``results/feature_manifolds/cache/``):

``load``     covariates on a 0.2 s grid sharing ``t0`` with the Part 3 load
             (``p3load``). Cohort 7: APT keypoints for every animal, giving focal
             position, heading, speed and nearest-partner identity, distance and
             bearing. Cohort 9: headstage IMU. Both: the canonical event table
             synced to ephys. No spikes are read.
``design``   the ridge design per rat: feature groups, nuisance, valid bins and the
             declared inclusion rules (event and opponent counts). No spikes.
``declare``  families "encoding" (per rat x group) and "geometry" (per rat: pair
             overlap, pair sharing, specialisation), before any neural result.
``test``     per rat: unique variance, shift nulls, subspaces, subpopulation tests.
``summarize`` CSVs and BH within each family over the declared tests.
``log``      family tests and one iteration per rat.

Decisions 2026-12-07: ``~/.claude/plans/feature-manifolds.md``. The FS/RS labels
are not used.
"""

from __future__ import annotations

import argparse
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

from analysis._paths import results_dir                                     # noqa: E402
from analysis.cell_type_network import manifolds as mf                      # noqa: E402
from analysis.cell_type_network import run_cell_type_network as ctn         # noqa: E402
from analysis.cell_type_network import run_manifolds as rm                  # noqa: E402
from analysis.feature_manifolds import fm_core as fc                        # noqa: E402

ANALYSIS_ID = "ephys.feature_manifolds"
RATS = ctn.RATS
COHORT7 = ("rat631", "rat630")
DT = 0.2
SUB = int(round(DT / rm.DT))                     # 100 ms load bins per design bin
OUT = results_dir("feature_manifolds")
CACHE = OUT / "cache"

# --- design (declared before any spikes were read)
EVENT_FAMILIES = rm.FAMILIES                     # encounter_initiated / _received, agonistic
MIN_EVENTS = 15                                  # an event family's kernels enter with >= this
MIN_OPP_EVENTS = 8                               # an opponent's identity regressor enters with >= this
MIN_OPPONENTS = 2                                # identity_event exists with >= this many opponents
KERNEL_S = (-2.0, 3.0)
N_KERNEL_BASIS = 6
ID_BOX_S = (-1.0, 2.0)
MOVE_LAGS = (-2, -1, 0, 1, 2)
POSTURE_LAGS = (-1, 0, 1)
STATE_WIN_S = 30.0
POSTURE_HP_S = 60.0
NUIS_EVERY_S = 1200.0
SPACE_GRID = (8, 4)
PROX_RBF = 5
NEAREST_MIN_FRAC = 0.02
GAP_FILL_BINS = 5
IMU_FEATURES = ("vedba", "gyro_mag", "gyro_x", "gyro_y", "gyro_z", "pitch", "roll")

# --- statistics
N_BLOCKS = 10
PURGE_S = 30.0
N_SHIFT = 1000
MIN_SHIFT_S = 60.0
N_DRAW = 10000
N_PERM = 10000
DIM_FRAC = 0.8
K_MAX = 10
RATE_STRATA = 5
ALPHA = 0.05

FAM_ENC = "feature_manifolds: unique encoding per feature group (merge day)"
FAM_GEO = "feature_manifolds: subspace overlap, unit sharing and specialisation (merge day)"
FAM_NOTES = {
    FAM_ENC: "Per rat x feature group: mean over units of cross-validated unique R^2 (full minus "
             "drop-group ridge model, 10 blocked folds, 30 s purge), against 1000 circular shifts "
             "(>= 60 s) of that group's rows; one-sided add-one p. Declared 2026-12-07.",
    FAM_GEO: "Per rat: for each group pair, cross-half alignment index of the groups' unique "
             "predicted covariances vs random subspaces drawn from the activity covariance "
             "(10000 draws), and cross-half within-rate-stratum Spearman correlation of unit "
             "unique variance vs within-stratum permutation (10000); plus a cross-half "
             "specialisation index vs the same permutation. Two-sided add-one p. Declared "
             "2026-12-07.",
}
logger = logging.getLogger(__name__)

# --- smoothing sensitivity (decision 2026-12-08). The primary run (families 27/28) has
# smooth_s = 0. Each width is a separate run with its own result cache, output directory and
# pair of families, declared before any smoothed result exists; design, seeds, CV and nulls are
# the same as the primary, so the comparison is paired.
SMOOTH_SIGMAS_S = (0.25, 0.5)


def _tag(smooth_s: float) -> str:
    return f"_s{int(round(smooth_s * 1000))}ms" if smooth_s else ""


def out_dir(smooth_s: float = 0.0) -> Path:
    return OUT / f"smooth_{int(round(smooth_s * 1000))}ms" if smooth_s else OUT


def family_names(smooth_s: float = 0.0):
    if not smooth_s:
        return FAM_ENC, FAM_GEO
    sfx = f" [sensitivity: Gaussian-smoothed counts, sigma {smooth_s:g} s]"
    return FAM_ENC + sfx, FAM_GEO + sfx


def family_notes(smooth_s: float = 0.0) -> Dict[str, str]:
    enc, geo = family_names(smooth_s)
    if not smooth_s:
        return {enc: FAM_NOTES[FAM_ENC], geo: FAM_NOTES[FAM_GEO]}
    pre = (f"Sensitivity re-run of the '{{}}' family: the 0.2 s spike counts are smoothed with a "
           f"symmetric Gaussian, sigma {smooth_s:g} s ({smooth_s / DT:g} bins, truncated at 4 sigma, "
           "normalised at the ends) before the sqrt and z-score. Design, test keys, seeds, folds and "
           "nulls are those of the primary family. Declared 2026-12-08, before any smoothed result. ")
    return {enc: pre.format(FAM_ENC) + FAM_NOTES[FAM_ENC], geo: pre.format(FAM_GEO) + FAM_NOTES[FAM_GEO]}


def _cache(kind: str, rat: str, smooth_s: float = 0.0) -> Path:
    tag = _tag(smooth_s) if kind == "fmresult" else ""
    return CACHE / f"{kind}{tag}_{rat}_{ctn.MERGE[rat]}.pkl"


def _grid(rat: str):
    L = ctn._load(rm._cache(rat))
    n2 = L["counts"].shape[0] // SUB
    edges = L["t0"] + np.arange(n2 + 1) * DT
    return L, n2, edges


# ---------------------------------------------------------------------------
# Stage: load (covariates only)
# ---------------------------------------------------------------------------

def _bin_mean(t: np.ndarray, v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of ``v`` (n, k) over samples in each bin; NaN for empty bins."""
    v = np.atleast_2d(np.asarray(v, float).T).T
    b = np.searchsorted(edges, t, side="right") - 1
    ok = (b >= 0) & (b < len(edges) - 1) & np.isfinite(v).all(1)
    n = len(edges) - 1
    cnt = np.bincount(b[ok], minlength=n).astype(float)
    out = np.column_stack([np.bincount(b[ok], weights=v[ok, j], minlength=n) for j in range(v.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out / cnt[:, None]
    out[cnt == 0] = np.nan
    return out


def _fill_gaps(v: np.ndarray, max_gap: int) -> np.ndarray:
    s = pd.Series(v)
    return s.interpolate(limit=max_gap, limit_area="inside").to_numpy()


def _apt_keypoint_tracks(dsm, sync, lo, hi) -> Dict[str, pd.DataFrame]:
    from video.tracking_import import is_apt_format, load_tracking_data
    parts: Dict[str, list] = {}
    files = []
    for path in dsm.get_tracking_files():
        if not str(path).endswith(".csv"):
            continue
        tr = load_tracking_data(path)
        if not is_apt_format(tr.tracking_format) or tr.timestamps is None:
            continue
        if not tr.synchronize_with_ephys(sync):
            raise RuntimeError(f"could not sync {path}")
        n = 0
        for a, df in tr.parsed_data.items():
            if "ephys_timestamps" not in df.columns:
                continue
            cols = ["ephys_timestamps", "center_x", "center_y"] + \
                   [c for c in df.columns if c.startswith("kp")]
            d = df[cols].rename(columns={"ephys_timestamps": "t"})
            d = d[(d.t >= lo) & (d.t <= hi)]
            if len(d):
                parts.setdefault(a, []).append(d)
                n += len(d)
        if n:
            files.append(str(path))
    return {a: pd.concat(v).sort_values("t").drop_duplicates("t").reset_index(drop=True)
            for a, v in parts.items()}, files


def load_c7(rat: str) -> dict:
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from scipy.ndimage import gaussian_filter1d
    rec = ctn.MERGE[rat]
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort="cohort7", multi_animal=True)
    L, n2, edges = _grid(rat)
    lo, hi = edges[0], edges[-1]
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG["cohort7"])
    sync = DataSyncManager(dsm, dio_channel=1)
    tracks, files = _apt_keypoint_tracks(dsm, sync, lo, hi)
    focal = rm._focal_name(rat, tracks)
    pos = {}
    for a, df in tracks.items():
        P = _bin_mean(df.t.to_numpy(), df[["center_x", "center_y"]].to_numpy(), edges)
        pos[a] = np.column_stack([_fill_gaps(P[:, j], GAP_FILL_BINS) for j in range(2)])
    f = tracks[focal]
    kp = sorted({c[:-2] for c in f.columns if c.startswith("kp")})
    rel = {k: _bin_mean(f.t.to_numpy(), np.column_stack([f[f"{k}_x"] - f.center_x,
                                                         f[f"{k}_y"] - f.center_y]), edges)
           for k in kp}
    x, y = pos[focal][:, 0], pos[focal][:, 1]
    xs, ys = (gaussian_filter1d(np.nan_to_num(v, nan=np.nanmean(v)), 1.0) for v in (x, y))
    vx, vy = np.gradient(xs) / DT, np.gradient(ys) / DT
    speed = np.where(np.isfinite(x) & np.isfinite(y), np.hypot(vx, vy), np.nan)
    fast = np.isfinite(speed) & (speed > np.nanpercentile(speed, 75))
    mv = np.arctan2(vy[fast], vx[fast])
    agree = {k: float(np.nanmean(np.cos(np.arctan2(rel[k][fast, 1], rel[k][fast, 0]) - mv))) for k in kp}
    head, tail = max(agree, key=agree.get), min(agree, key=agree.get)
    hv = rel[head] - rel[tail]
    heading = np.arctan2(hv[:, 1], hv[:, 0])
    hd_ok = np.isfinite(heading)
    ang = np.full(n2, np.nan)
    if hd_ok.sum() > 10:
        u = np.interp(np.arange(n2), np.flatnonzero(hd_ok), np.unwrap(heading[hd_ok]))
        ang = np.abs(np.gradient(gaussian_filter1d(u, 1.0))) / DT
        ang[~hd_ok] = np.nan
    print(f"  {rat}: {len(files)} APT files, {len(tracks)} animals, focal {focal}; head kp {head} "
          f"(cos {agree[head]:+.2f}), tail {tail} ({agree[tail]:+.2f}); focal tracked "
          f"{np.isfinite(x).mean():.0%} of bins", flush=True)
    ev = _event_table(rat)
    return {"rat": rat, "recording": rec, "cohort": "cohort7", "t0": float(edges[0]), "dt": DT,
            "n_bins": n2, "focal": focal, "pos": pos, "speed": speed, "heading": heading,
            "ang_speed": ang, "head_kp": head, "tail_kp": tail, "kp_agreement": agree,
            "tracking_files": files, "events": ev, "units": "pixels"}


def load_c9(rat: str) -> dict:
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    from ingestion.imu_import import bin_imu, load_imu_for_session
    rec = ctn.MERGE[rat]
    LabNotebook().assert_not_held_out(rec, rat.removeprefix("rat"), purpose="exploratory",
                                      cohort="cohort9", multi_animal=False)
    L, n2, edges = _grid(rat)
    dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG["cohort9"])
    imu = load_imu_for_session(dsm)
    _, M = bin_imu(imu, DT, edges[0], edges[-1] - DT / 2, features=IMU_FEATURES)
    M = M[:, :n2]
    if M.shape[1] != n2:
        raise RuntimeError(f"{rat}: IMU grid {M.shape[1]} != {n2}")
    print(f"  {rat}: IMU {M.shape}, finite {np.isfinite(M).all(0).mean():.1%}", flush=True)
    return {"rat": rat, "recording": rec, "cohort": "cohort9", "t0": float(edges[0]), "dt": DT,
            "n_bins": n2, "imu": {k: M[i] for i, k in enumerate(IMU_FEATURES)},
            "events": _event_table(rat)}


def _event_table(rat: str) -> pd.DataFrame:
    from analysis.cell_type_network import run_manifolds_ext as rme
    p = rme._events_cache(rat)
    if not p.exists():
        ctn._save(rme.load_events(rat), p)
    return ctn._load(p)


def stage_load(rats, refresh=False):
    for rat in rats:
        if _cache("fmload", rat).exists() and not refresh:
            continue
        ctn._save(load_c7(rat) if rat in COHORT7 else load_c9(rat), _cache("fmload", rat))


# ---------------------------------------------------------------------------
# Stage: design (no spikes)
# ---------------------------------------------------------------------------

def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _onset_bins(t: np.ndarray, t0: float, n: int) -> np.ndarray:
    b = np.floor((np.asarray(t, float) - t0) / DT).astype(int)
    return b[(b >= 0) & (b < n)]


def event_regressors(rat: str, ev: pd.DataFrame, t0: float, n: int, valid: np.ndarray):
    """Event kernels per family and opponent boxcars, with the declared inclusion rules."""
    lo, hi = int(round(KERNEL_S[0] / DT)), int(round(KERNEL_S[1] / DT))
    blo, bhi = int(round(ID_BOX_S[0] / DT)), int(round(ID_BOX_S[1] / DT))
    t1 = t0 + n * DT
    fam_cols, fam_info, opp_on = [], {}, {}
    for fam, (types, role) in EVENT_FAMILIES.items():
        e = ev[ev["type"].isin(types)]
        ini, vic = e["initiator"] == rat, e["victim"] == rat
        sel = ini if role == "initiator" else vic if role == "victim" else (ini | vic)
        on = mf.dedupe_onsets(e.loc[sel, "ts_start_ephys"].to_numpy(float), rm.MIN_GAP_S)
        on = on[np.isfinite(on) & (on >= t0) & (on < t1)]
        b = _onset_bins(on, t0, n)
        n_ok = int(valid[b].sum())
        fam_info[fam] = {"n_onsets": int(b.size), "n_valid": n_ok, "included": n_ok >= MIN_EVENTS}
        if n_ok >= MIN_EVENTS:
            fam_cols.append(fc.event_kernels(b, n, lo, hi, N_KERNEL_BASIS))
        # opponents, any of the three families and either role
        sub = e[ini | vic]
        opp = np.where(sub["initiator"] == rat, sub["victim"], sub["initiator"])
        for o, tt in zip(opp, sub["ts_start_ephys"].to_numpy(float)):
            if o in ("nan", "None", "", rat) or not np.isfinite(tt):
                continue
            opp_on.setdefault(o, []).append(tt)
    opp_info, opp_cols = {}, []
    for o in sorted(opp_on):
        on = mf.dedupe_onsets(np.sort(np.asarray(opp_on[o])), rm.MIN_GAP_S)
        on = on[(on >= t0) & (on < t1)]
        b = _onset_bins(on, t0, n)
        k = int(valid[b].sum())
        opp_info[o] = {"n_valid": k, "included": k >= MIN_OPP_EVENTS}
        if k >= MIN_OPP_EVENTS:
            opp_cols.append(fc.boxcar(b, n, blo, bhi))
    if len(opp_cols) < MIN_OPPONENTS:
        opp_cols = []
    return (np.column_stack(fam_cols) if fam_cols else None,
            np.column_stack(opp_cols) if opp_cols else None, fam_info, opp_info)


def build_design(rat: str) -> dict:
    F = ctn._load(_cache("fmload", rat))
    n, t0 = F["n_bins"], F["t0"]
    blocks: Dict[str, np.ndarray] = {}
    info: Dict[str, object] = {}
    state_src = None
    if F["cohort"] == "cohort7":
        foc = F["pos"][F["focal"]]
        x, y = foc[:, 0], foc[:, 1]
        blocks["movement"] = fc.lagged(np.column_stack([np.log1p(F["speed"]), F["ang_speed"]]), MOVE_LAGS)
        blocks["space"] = fc.rbf_grid_2d(x, y, *SPACE_GRID)
        others = [a for a in F["pos"] if a != F["focal"]]
        D = np.column_stack([np.hypot(F["pos"][a][:, 0] - x, F["pos"][a][:, 1] - y) for a in others])
        Dm = np.where(np.isfinite(D), D, np.inf)
        dnear = Dm.min(1)
        has = np.isfinite(dnear)
        dnear = np.where(has, dnear, np.nan)
        near = np.array(others, dtype=object)[Dm.argmin(1)]
        d0 = float(np.nanmedian(dnear))
        w = np.exp(-dnear / d0)
        ld = np.log(dnear)
        q1, q99 = np.nanpercentile(ld, [1, 99])
        c = np.linspace(q1, q99, PROX_RBF)
        blocks["proximity"] = np.column_stack([fc.rbf(ld, c, c[1] - c[0]),
                                               np.where(has, (D < d0).sum(1), np.nan),
                                               np.where(has, (D < d0 / 2).sum(1), np.nan)])
        idx = Dm.argmin(1)
        px = np.array([F["pos"][a][:, 0] for a in others])[idx, np.arange(n)]
        py = np.array([F["pos"][a][:, 1] for a in others])[idx, np.arange(n)]
        th = _wrap(np.arctan2(py - y, px - x) - F["heading"])
        blocks["bearing"] = np.column_stack([np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]) * w[:, None]
        frac = {a: float(np.mean(near[has] == a)) for a in others}
        keep = [a for a in others if frac[a] >= NEAREST_MIN_FRAC]
        oh = [np.where(has, (near == a).astype(float), np.nan) * w for a in keep]
        rest = [a for a in others if a not in keep]
        if rest:
            oh.append(np.where(has, np.isin(near, rest).astype(float), np.nan) * w)
        blocks["identity_nearest"] = np.column_stack(oh)
        info.update({"d0_px": d0, "nearest_frac": frac, "nearest_kept": keep, "nearest_other": rest})
        state_src = np.log1p(F["speed"])
    else:
        m = F["imu"]
        mv = np.column_stack([np.log1p(m["vedba"]), np.log1p(m["gyro_mag"]), m["gyro_x"], m["gyro_y"],
                              m["gyro_z"]])
        blocks["movement"] = fc.lagged(mv, MOVE_LAGS)
        w = int(round(POSTURE_HP_S / DT))
        pr = np.column_stack([m[k] - fc.rolling_nanmedian(m[k], w) for k in ("pitch", "roll")])
        blocks["posture"] = fc.lagged(pr, POSTURE_LAGS)
        state_src = np.log1p(m["vedba"])
    sm = fc.rolling_nanmean(state_src, int(round(STATE_WIN_S / DT)))
    blocks["state"] = np.column_stack([sm, fc.rest_indicator(sm)])
    nuis = fc.bspline_basis(n, int(round(NUIS_EVERY_S / DT)))
    valid = np.isfinite(np.column_stack(list(blocks.values()))).all(1)
    ek, ob, fam_info, opp_info = event_regressors(rat, F["events"], t0, n, valid)
    order = ["movement", "posture", "space", "proximity", "bearing", "identity_nearest", "events",
             "identity_event", "state"]
    if ek is not None:
        blocks["events"] = ek
    if ob is not None:
        blocks["identity_event"] = ob
    blocks = {g: blocks[g] for g in order if g in blocks}
    cols, groups, start = [], {}, 0
    for g, B in blocks.items():
        B = B[valid]
        sd = B.std(0)
        B = B[:, sd > 1e-9]
        if B.shape[1] == 0:
            continue
        groups[g] = np.arange(start, start + B.shape[1])
        start += B.shape[1]
        cols.append(B)
    Nu = nuis[valid]
    Nu = Nu[:, Nu.std(0) > 1e-9]
    nuisance = np.arange(start, start + Nu.shape[1])
    X = np.column_stack(cols + [Nu])
    X = (X - X.mean(0)) / X.std(0)
    info.update({"event_families": fam_info, "opponents": opp_info,
                 "n_valid": int(valid.sum()), "frac_valid": float(valid.mean()),
                 "group_sizes": {g: int(c.size) for g, c in groups.items()},
                 "n_nuisance": int(nuisance.size)})
    return {"rat": rat, "X": X.astype(np.float64), "groups": groups, "nuisance": nuisance,
            "valid": valid, "t0": t0, "n_bins": n, "info": info}


def stage_design(rats, refresh=False):
    for rat in rats:
        if _cache("fmdesign", rat).exists() and not refresh:
            D = ctn._load(_cache("fmdesign", rat))
        else:
            D = build_design(rat)
            ctn._save(D, _cache("fmdesign", rat))
        i = D["info"]
        print(f"  {rat}: {i['n_valid']} valid bins ({i['frac_valid']:.0%}), groups "
              + ", ".join(f"{g}={s}" for g, s in i["group_sizes"].items())
              + f", nuisance={i['n_nuisance']}")
        print("     events: " + ", ".join(f"{f}={v['n_valid']}{'' if v['included'] else ' (out)'}"
                                         for f, v in i["event_families"].items()))
        print("     opponents: " + ", ".join(f"{o}={v['n_valid']}{'' if v['included'] else ' (out)'}"
                                            for o, v in i["opponents"].items()))
        if "nearest_kept" in i:
            print(f"     nearest partner kept {i['nearest_kept']}, other {i['nearest_other']}, "
                  f"d0 {i['d0_px']:.0f} px")


# ---------------------------------------------------------------------------
# Stage: declare
# ---------------------------------------------------------------------------

def _pairs(groups) -> List[tuple]:
    g = list(groups)
    return [(g[i], g[j]) for i in range(len(g)) for j in range(i + 1, len(g))]


def keys_encoding(rats=RATS) -> List[str]:
    return [f"enc:{rat}:{g}" for rat in rats
            for g in ctn._load(_cache("fmdesign", rat))["groups"]]


def keys_geometry(rats=RATS) -> List[str]:
    out = []
    for rat in rats:
        gs = ctn._load(_cache("fmdesign", rat))["groups"]
        out += [f"overlap:{rat}:{a}|{b}" for a, b in _pairs(gs)]
        out += [f"sharing:{rat}:{a}|{b}" for a, b in _pairs(gs)]
        out.append(f"special:{rat}")
    return out


def stage_declare(declared_by="Misha Proskurin (via Claude)", smooth_s: float = 0.0):
    from analysis._common._stats_utils import fdr_resolution
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    enc_name, geo_name = family_names(smooth_s)
    notes = family_notes(smooth_s)
    when = ("declared 2026-12-08 before any smoothed result was computed" if smooth_s
            else "declared 2026-12-07 before any neural data was read")
    for name, keys, n_null in ((enc_name, keys_encoding(), N_SHIFT), (geo_name, keys_geometry(), N_PERM)):
        fam = nb.get_or_create_test_family(name, alpha=ALPHA, notes=notes[name])
        den = nb.family_denominator(fam.id)
        if den.get("n_declared"):
            print(f"  family {fam.id} already declared ({den['n_declared']} tests)")
            continue
        res = fdr_resolution(len(keys), n_null, ALPHA)
        print(f"  fdr_resolution({len(keys)}, {n_null}) = {res}")
        if not res["resolvable"]:
            raise RuntimeError(f"family {name!r} is not resolvable at {n_null} null draws")
        nb.declare_family_tests(fam.id, keys, declared_by=declared_by, notes=when)
        print(f"  family {fam.id} ({name}): {len(keys)} tests")


# ---------------------------------------------------------------------------
# Stage: test
# ---------------------------------------------------------------------------

def neural(rat: str, D: dict, smooth_s: float = 0.0):
    """sqrt, z-scored spike counts on the design grid, valid bins only.

    ``smooth_s > 0`` smooths the 0.2 s counts with a Gaussian of that sigma *before* the
    sqrt and z-score, over the whole recording grid (spikes exist in every bin; ``valid``
    marks covariate coverage), and only then drops the invalid bins. Rates (and so the
    rate strata) are always from the raw counts.
    """
    L = ctn._load(rm._cache(rat))
    n = D["n_bins"]
    C = L["counts"][:n * SUB].reshape(n, SUB, -1).sum(1).astype(np.float64)
    if abs(L["t0"] - D["t0"]) > 1e-9:
        raise RuntimeError("grid mismatch")
    rates = C.sum(0) / (n * DT)
    if smooth_s:
        C = fc.gaussian_smooth(C, smooth_s / DT)
    Y = np.sqrt(C[D["valid"]])
    sd = Y.std(0)
    keep = sd > 0
    Y = (Y[:, keep] - Y[:, keep].mean(0)) / sd[keep]
    return Y, rates[keep], np.flatnonzero(keep)


def analyze(rat: str, n_shift=N_SHIFT, n_draw=N_DRAW, n_perm=N_PERM, seed=None, smooth_s: float = 0.0) -> dict:
    t_start = time.time()
    seed = 27000 + 100 * RATS.index(rat) if seed is None else seed
    D = ctn._load(_cache("fmdesign", rat))
    Y, rates, unit_idx = neural(rat, D, smooth_s)
    purge = int(round(PURGE_S / DT))
    enc = fc.Encoder(D["X"], Y, D["groups"], D["nuisance"], n_blocks=N_BLOCKS, purge=purge)
    names = list(D["groups"])
    U = enc.unique_r2()
    print(f"  {rat}: {Y.shape[1]} units, {Y.shape[0]} bins; full R2 median {np.median(U['r2_full']):.4f}; "
          + ", ".join(f"{g} {U['delta'][g].mean():.5f}" for g in names) + f" [{time.time() - t_start:.0f} s]",
          flush=True)
    H = enc.half_unique_r2(U["alpha_full"], U["alpha_drop"])
    # shift null per group
    rng = np.random.default_rng(seed)
    ms = int(round(MIN_SHIFT_S / DT))
    enc_rows, unit_p = [], {}
    for gi, g in enumerate(names):
        shifts = rng.integers(ms, enc.n - ms, n_shift)
        null = enc.shift_null(g, shifts, U["r2_drop"][g])
        obs = U["delta"][g]
        pop_null = null.mean(1)
        unit_p[g] = (1 + (null >= obs[None, :] - 1e-15).sum(0)) / (1 + n_shift)
        enc_rows.append({"rat": rat, "group": g, "n_cols": int(D["groups"][g].size),
                         "mean_delta_r2": float(obs.mean()), "median_delta_r2": float(np.median(obs)),
                         "null_mean": float(pop_null.mean()), "null_p95": float(np.percentile(pop_null, 95)),
                         "p": fc.p_upper(float(obs.mean()), pop_null),
                         "frac_units_p05": float((unit_p[g] < 0.05).mean())})
        print(f"    {g}: mean dR2 {obs.mean():.5f} vs null p95 {np.percentile(pop_null, 95):.5f}, "
              f"p {enc_rows[-1]['p']:.4f} [{time.time() - t_start:.0f} s]", flush=True)
    # subspaces
    Mfull = enc.group_factors(None, U["alpha_full"])
    k = {g: fc.n_dims(Mfull[g], DIM_FRAC, K_MAX) for g in names}
    MA, MB = enc.group_factors(0, U["alpha_full"]), enc.group_factors(1, U["alpha_full"])
    acv = fc.cv_alignment(MA, MB, k)
    covA, covB = enc.activity_cov(0), enc.activity_cov(1)
    kmax = max(k.values())
    nullA = fc.random_alignments(MB, covA, kmax, n_draw, seed + 1)    # C^B into half-A subspaces
    nullB = fc.random_alignments(MA, covB, kmax, n_draw, seed + 2)
    rng2 = np.random.default_rng(seed + 3)
    geo_rows = []
    for g, h in _pairs(names):
        nul = fc.pair_null(nullA, nullB, g, h, k, rng2)
        obs = acv[(g, h)]
        ceil = np.sqrt(max(acv[(g, g)], 0) * max(acv[(h, h)], 0))
        Ug, Uh = fc.top_subspace(Mfull[g], k[g])[0], fc.top_subspace(Mfull[h], k[h])[0]
        geo_rows.append({"rat": rat, "a": g, "b": h, "k_a": k[g], "k_b": k[h],
                         "alignment": obs, "null_mean": float(nul.mean()),
                         "null_lo": float(np.percentile(nul, 2.5)), "null_hi": float(np.percentile(nul, 97.5)),
                         "p": mf.p_two_sided(obs, nul), "ceiling_a": acv[(g, g)], "ceiling_b": acv[(h, h)],
                         "normalised": obs / ceil if ceil > 0 else np.nan,
                         "isotropic": 0.5 * (k[g] + k[h]) / Y.shape[1],
                         "min_angle_deg": float(fc.principal_angles_deg(Ug, Uh)[0])})
    ceil_rows = [{"rat": rat, "group": g, "k": k[g], "ceiling": acv[(g, g)],
                  "ceiling_null_mean": float(fc.pair_null(nullA, nullB, g, g, k, rng2).mean()),
                  "var_unique": float((Mfull[g] ** 2).sum())} for g in names]
    # subpopulations
    strata = mf.rate_strata(rates, RATE_STRATA)
    DA = np.column_stack([H[0][g] for g in names])
    DB = np.column_stack([H[1][g] for g in names])
    sp = fc.subpopulation_tests(DA, DB, names, strata, n_perm, seed + 4)
    share_rows = [{"rat": rat, "a": a, "b": b, **v} for (a, b), v in sp["sharing"].items()]
    spec_row = {"rat": rat, "specialisation": sp["specialisation"],
                "null_mean": float(sp["specialisation_null"].mean()),
                "null_lo": float(np.percentile(sp["specialisation_null"], 2.5)),
                "null_hi": float(np.percentile(sp["specialisation_null"], 97.5)),
                "p": sp["p_specialisation"], "n_groups": len(names), "floor": 1 / len(names)}
    units = pd.DataFrame({"rat": rat, "unit": unit_idx, "rate_hz": rates, "stratum": strata,
                          "r2_full": U["r2_full"], "r2_nuisance": U["r2_nuisance"],
                          **{f"dr2_{g}": U["delta"][g] for g in names},
                          **{f"p_{g}": unit_p[g] for g in names},
                          **{f"dr2A_{g}": H[0][g] for g in names},
                          **{f"dr2B_{g}": H[1][g] for g in names}})
    print(f"  {rat}: done [{time.time() - t_start:.0f} s]", flush=True)
    return {"rat": rat, "seed": seed, "groups": names, "k": k, "encoding": enc_rows,
            "geometry": geo_rows, "ceilings": ceil_rows, "sharing": share_rows,
            "specialisation": spec_row, "units": units,
            "M_full": Mfull, "n_units": int(Y.shape[1]), "n_bins": int(Y.shape[0]),
            "design_info": D["info"],
            "params": {"dt": DT, "n_blocks": N_BLOCKS, "purge_s": PURGE_S, "n_shift": n_shift,
                       "min_shift_s": MIN_SHIFT_S, "n_draw": n_draw, "n_perm": n_perm,
                       "dim_frac": DIM_FRAC, "k_max": K_MAX, "alphas": list(fc.ALPHAS),
                       "rate_strata": RATE_STRATA, "smooth_sigma_s": float(smooth_s)}}


def stage_test(rats, smooth_s: float = 0.0, **kw):
    if smooth_s:
        _require_declared(smooth_s)
    for rat in rats:
        p = _cache("fmresult", rat, smooth_s)
        if p.exists():
            print(f"  {rat}: result cached")
            continue
        ctn._save(analyze(rat, smooth_s=smooth_s, **kw), p)


def _require_declared(smooth_s: float):
    """Refuse a smoothed test run whose families have not been declared yet."""
    from database.lab_notebook import LabNotebook
    nb = LabNotebook()
    notes = family_notes(smooth_s)
    for name in family_names(smooth_s):
        fam = nb.get_or_create_test_family(name, alpha=ALPHA, notes=notes[name])
        if not nb.family_denominator(fam.id).get("n_declared"):
            raise RuntimeError(f"declare first: --stage declare --smooth-s {smooth_s:g}")


# ---------------------------------------------------------------------------
# Stage: summarize / log
# ---------------------------------------------------------------------------

def stage_summarize(rats=RATS, smooth_s: float = 0.0):
    from analysis._common._stats_utils import benjamini_hochberg
    from database.lab_notebook import LabNotebook
    res = [ctn._load(_cache("fmresult", r, smooth_s)) for r in rats if _cache("fmresult", r, smooth_s).exists()]
    if not res:
        return
    nb = LabNotebook()
    enc = pd.DataFrame([row for r in res for row in r["encoding"]])
    geo = pd.DataFrame([row for r in res for row in r["geometry"]])
    sha = pd.DataFrame([row for r in res for row in r["sharing"]])
    spe = pd.DataFrame([r["specialisation"] for r in res])
    cei = pd.DataFrame([row for r in res for row in r["ceilings"]])
    enc["key"] = "enc:" + enc.rat + ":" + enc.group
    geo["key"] = "overlap:" + geo.rat + ":" + geo.a + "|" + geo.b
    sha["key"] = "sharing:" + sha.rat + ":" + sha.a + "|" + sha.b
    spe["key"] = "special:" + spe.rat
    enc_name, geo_name = family_names(smooth_s)
    notes = family_notes(smooth_s)
    for name, parts in ((enc_name, [enc]), (geo_name, [geo, sha, spe])):
        fam = nb.get_or_create_test_family(name, alpha=ALPHA, notes=notes[name])
        declared = [t.test_key for t in nb.family_tests(fam.id)]
        p, refs = [], []
        for pi, df in enumerate(parts):
            df["q_family"] = np.nan
            for i, r in df.iterrows():
                if r.key in declared:
                    refs.append((pi, i))
                    p.append(r.p)
        p = np.asarray(p, float)
        q = benjamini_hochberg(np.r_[p, np.ones(max(0, len(declared) - p.size))])[:p.size]
        for (pi, i), qq in zip(refs, q):
            parts[pi].loc[i, "q_family"] = qq
        print(f"  family {fam.id}: {p.size} of {len(declared)} declared tests have results; "
              f"{int((q < ALPHA).sum())} at q < {ALPHA}")
    out = out_dir(smooth_s)
    out.mkdir(parents=True, exist_ok=True)
    enc.to_csv(out / "encoding.csv", index=False)
    geo.to_csv(out / "overlap.csv", index=False)
    sha.to_csv(out / "sharing.csv", index=False)
    spe.to_csv(out / "specialisation.csv", index=False)
    cei.to_csv(out / "ceilings.csv", index=False)
    pd.concat([r["units"] for r in res]).to_csv(out / "units.csv", index=False)
    print(f"  CSVs in {out}")


def stage_log(rats=RATS, smooth_s: float = 0.0):
    from database.dataset_fingerprint import fingerprint_session
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    nb = LabNotebook()
    enc_name, geo_name = family_names(smooth_s)
    notes = family_notes(smooth_s)
    fe = nb.get_or_create_test_family(enc_name, alpha=ALPHA, notes=notes[enc_name])
    fg = nb.get_or_create_test_family(geo_name, alpha=ALPHA, notes=notes[geo_name])
    out = out_dir(smooth_s)
    enc = pd.read_csv(out / "encoding.csv")
    geo, sha, spe = (pd.read_csv(out / f) for f in ("overlap.csv", "sharing.csv", "specialisation.csv"))
    for rat in rats:
        if not _cache("fmresult", rat, smooth_s).exists():
            continue
        r = ctn._load(_cache("fmresult", rat, smooth_s))
        rec = ctn.MERGE[rat]
        dsm = DataStorageManager(rat.removeprefix("rat"), rec, config_path=ctn.CONFIG[ctn.COHORT[rat]])
        fp = fingerprint_session(kilosort_path=dsm.get_kilosort_path())[0] or ""
        for fam, dfs in ((fe, [enc]), (fg, [geo, sha, spe])):
            rows = pd.concat([d[d.rat == rat] for d in dfs])
            summary = {"status": "ok", "recording": rec, "n_units": r["n_units"], "n_bins": r["n_bins"],
                       "groups": r["groups"], "k": r["k"], "p_value": float(rows.p.min()),
                       "n_q05": int((rows.q_family < ALPHA).sum()),
                       "tests": {row.key: {"p": row.p, "q_family": row.q_family} for row in rows.itertuples()}}
            it = nb.log_iteration(ANALYSIS_ID, r["params"], summary, animal_id=rat.removeprefix("rat"),
                                  session_id=rec, test_family_id=fam.id, seed=r["seed"],
                                  dataset_fingerprint=fp, fingerprint_method="kilosort fingerprint")
            for row in rows.itertuples():
                nb.record_family_test(fam.id, row.key, iteration_id=it.id, p_value=float(row.p))
            print(f"  {rat}: iteration {it.id}, family {fam.id}, {len(rows)} tests")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["load", "design", "declare", "test", "summarize", "log"])
    ap.add_argument("--rats", nargs="+", default=list(RATS))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--n-shift", type=int, default=N_SHIFT)
    ap.add_argument("--n-draw", type=int, default=N_DRAW)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smooth-s", type=float, default=0.0,
                    help="Gaussian sigma (s) on the 0.2 s counts before sqrt/z-score; 0 = the primary run. "
                         f"Declared sensitivity widths: {SMOOTH_SIGMAS_S}")
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)
    logging.basicConfig(level=logging.WARNING)
    rats = [r if r.startswith("rat") else f"rat{r}" for r in args.rats]
    if args.stage == "load":
        stage_load(rats, args.refresh)
    elif args.stage == "design":
        stage_design(rats, args.refresh)
    sm = args.smooth_s
    if sm and not any(abs(sm - s) < 1e-9 for s in SMOOTH_SIGMAS_S):
        ap.error(f"--smooth-s {sm} is not one of the declared widths {SMOOTH_SIGMAS_S}")
    if args.stage == "declare":
        stage_declare(smooth_s=sm)
    elif args.stage == "test":
        stage_test(rats, smooth_s=sm, n_shift=args.n_shift, n_draw=args.n_draw, n_perm=args.n_perm)
    elif args.stage == "summarize":
        stage_summarize(rats, smooth_s=sm)
    elif args.stage == "log":
        stage_log(rats, smooth_s=sm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
