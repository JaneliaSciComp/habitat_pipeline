"""Group decoding v group mixing across the days after the merge (cohort 7).

Question (Misha, 2026-12-10): does own-v-other housing-group decoding in mPFC fall over
the days after the merge on the same time course as the groups stop keeping apart in
space (manuscript section 2.2, Fig 1g)?

Stages (each caches under ``results/group_mixing_days/cache/``; ``--refresh`` recomputes):

  behaviour  per APT chunk of every analysed day: pairwise centre distances at 5 Hz and
             per-rat nose-to-tail-base lengths (tracking only, no ephys)
  load       per (rat, recording block): FERAL reciprocal EC encounters with a partner of
             known group, own/other labels, quality-cell spikes clipped around encounters,
             and the block's quality window on the video clock. Dec 16 blocks are also
             loaded with the hand-scored events (sensitivity only).
  decode     per block, full n: population (10 PCs, [0, 2) s) and per-cell decoding with
             time-contiguous folds and a 15-min block shuffle (one declared family);
             then matched n: 50 balanced draws of the same encounters per class in every
             block, 200 block shuffles each
  summary    behaviour per block and per day, the declared per-rat test (Spearman of the
             block-level neural excess against the behavioural own - other index,
             one-sided, exact permutation), the Dec 16 -> Dec 17 drop, sensitivities,
             figure and tables

    python -m analysis.group_mixing_days.run_group_mixing_days behaviour load --jobs 4
    python -m analysis.group_mixing_days.run_group_mixing_days decode --jobs 4
    python -m analysis.group_mixing_days.run_group_mixing_days summary

Held-out days (Dec 19 and 22) are never read, tracking included; every ephys load goes
through ``LabNotebook.assert_not_held_out`` first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402
from analysis.group_mixing_days import group_mixing_days as gm  # noqa: E402

OUT = results_dir("group_mixing_days")
CACHE = OUT / "cache"
FERAL = REPO / "results" / "feral_import" / "feral_dyadic_events.csv"
MODULE = "ephys.group_mixing_days"
DECLARED_BY = "Misha Proskurin (plan approved 2026-12-10; entered by Claude)"

# fixed before any run (plan approved 2026-12-10)
DAYS = ("20251216", "20251217", "20251218", "20251220", "20251221")
HELD_OUT_DAYS = ("20251212", "20251215", "20251219", "20251222")
MERGE_DAY = "20251216"
RATS = ("rat630", "rat631")
WINDOW = (0.0, 2.0)                # post-onset decoding window
BIN = 0.5                          # per-cell feature bins inside WINDOW
N_COMPONENTS = 10
N_SPLITS = 5
BLOCK_S = 900.0
N_PERM = 1000                      # full-n tests
N_DRAWS = 50                       # matched-n draws
N_PERM_DRAW = 200                  # block shuffles per draw
MIN_EVENTS_GROUP = 10              # per class, as run_controls.MIN_EVENTS_GROUP
# Sensitivity added 2026-12-10 after the load stage, before any decode: the declared
# matched n (smallest qualifying class) came out at 10 per class, set by one block; this
# second level uses only blocks with >= 30 per class. Chosen from class counts alone.
N_MATCH_HI = 30
SEED = 0
FRAME_STEP = 8                     # 40 Hz APT -> 5 Hz proximity samples
MIN_VALID_S = 120.0                # a pair needs >= 2 min of joint tracking in a window
RECORDING_EVENT_S = 7769.0         # rat631 20251216_094334 acute event (unit_stability)
TZ = "America/New_York"

FAMILY_BLOCKS = ("group mixing days: per-block own-v-other group decoding, FERAL reciprocal "
                 "EC, full n (cohort 7, Dec 16-21)")
FAMILY_MAIN = ("group mixing days: does block-level group decoding follow the behavioural "
               "group preference (per rat)")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


def _load(path: Path):
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _aid(animal: str) -> str:
    return animal.replace("rat", "")


def _groups() -> Dict[str, str]:
    from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS
    return GROUPS["cohort7"]


def _notebook():
    from database.lab_notebook import LabNotebook
    return LabNotebook()


def _declare(name: str, keys: List[str], notes: str) -> int:
    nb = _notebook()
    fam = nb.get_or_create_test_family(name, notes=notes)
    if nb.family_denominator(fam.id)["n_declared"] == 0:
        nb.declare_family_tests(fam.id, keys, declared_by=DECLARED_BY)
        print(f"declared family {fam.id}: {len(keys)} tests", flush=True)
    return fam.id


def _fingerprint(dsm):
    try:
        from database.dataset_fingerprint import fingerprint_session
        return fingerprint_session(dsm)
    except Exception as exc:                       # noqa: BLE001 - provenance is best-effort
        print(f"  fingerprint failed: {exc!r}", flush=True)
        return (None, None)


def _days_since_merge(unix_s: float) -> float:
    t0 = pd.Timestamp(MERGE_DAY, tz=TZ).timestamp()
    return (float(unix_s) - t0) / 86400.0


def blocks() -> List[Tuple[str, str]]:
    """(rat, recording) for the two rats on the analysed days, loadable with quality cells."""
    with open(REPO / ".gui_cache" / "session_browser" / "index_cohort7.pkl", "rb") as fh:
        idx = pickle.load(fh)
    out = []
    for rec, det in idx["details"].items():
        date = str(det["date"])
        if date not in DAYS or date in HELD_OUT_DAYS:
            continue
        for a in det.get("animals") or []:
            if (a["animal"] in RATS and a.get("loadable")
                    and (a.get("n_quality_cells") or 0) > 0):
                out.append((a["animal"], rec))
    return sorted(out, key=lambda x: (x[0], x[1]))


# --------------------------------------------------------------------------
# behaviour
# --------------------------------------------------------------------------
def _apt_chunks(date: str) -> List[Path]:
    from ingestion.data_paths import get_tracking_files_by_date
    from video.tracking_import import (detect_tracking_format, is_apt_format,
                                       read_tracking_header)
    return [f for f in get_tracking_files_by_date(date)
            if is_apt_format(detect_tracking_format(read_tracking_header(f)))]


def behaviour_chunk(path: Path) -> Dict:
    """Pairwise centre distances (5 Hz) and per-rat nose-to-tail lengths for one chunk."""
    from video.tracking_import import load_tracking_data
    td = load_tracking_data(path)
    if td.timestamps is None:
        raise RuntimeError(f"{path}: no frame timestamps")
    ts = np.asarray(td.timestamps, dtype=np.int64)
    grid = np.arange(0, ts.size, FRAME_STEP)
    pos, body = {}, {}
    for name in td.get_object_names():
        d = td.get_object_data(name)
        frames = d["frame"].to_numpy(np.int64)
        xy = np.full((ts.size, 2), np.nan)
        ok = (frames >= 0) & (frames < ts.size)
        xy[frames[ok], 0] = d["center_x"].to_numpy(float)[ok]
        xy[frames[ok], 1] = d["center_y"].to_numpy(float)[ok]
        pos[name] = xy[grid]
        nose = d[[f"kp{gm.NOSE_KP}_x", f"kp{gm.NOSE_KP}_y"]].to_numpy(float)
        tail = d[[f"kp{gm.TAIL_KP}_x", f"kp{gm.TAIL_KP}_y"]].to_numpy(float)
        try:
            body[name] = (gm.body_length_px(nose, tail), int(len(d)))
        except ValueError:
            pass
    names = sorted(pos)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    dist = np.stack([np.linalg.norm(pos[a] - pos[b], axis=1) for a, b in pairs]).astype(
        np.float32) if pairs else np.zeros((0, grid.size), np.float32)
    return {"movie": path.parent.name, "path": str(path), "t_unix": ts[grid] / 1e9,
            "pairs": pairs, "dist": dist, "body": body,
            "timestamp_source": td.timestamp_source, "frame_step": FRAME_STEP}


def stage_behaviour(refresh: bool, jobs: int) -> None:
    todo = []
    for date in DAYS:
        for f in _apt_chunks(date):
            out = CACHE / "behaviour" / f"{f.parent.name}.pkl"
            if refresh or not out.exists():
                todo.append((f, out))
    print(f"behaviour: {len(todo)} chunks to process", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(behaviour_chunk, f): (f, out) for f, out in todo}
        for fut in as_completed(futs):
            f, out = futs[fut]
            try:
                _save(out, fut.result())
                print(f"  {f.parent.name}", flush=True)
            except Exception as exc:               # noqa: BLE001 - one chunk must not stop the rest
                print(f"  {f.parent.name}: FAILED {exc!r}", flush=True)


def load_behaviour() -> Tuple[List[Dict], float]:
    """Every cached chunk and the cohort body length (median of per-rat-per-chunk medians)."""
    chunks = [_load(p) for p in sorted((CACHE / "behaviour").glob("*.pkl"))]
    chunks = [c for c in chunks if c is not None and c["movie"].split("_")[1] in DAYS]
    groups = _groups()
    lengths = [v[0] for c in chunks for r, v in c["body"].items() if r in groups and v[1] > 1000]
    return chunks, float(np.median(lengths))


def behaviour_in_window(chunks: List[Dict], lo_unix: float, hi_unix: float,
                        threshold: float, focal: Optional[str] = None) -> Dict:
    """Preference index over ``[lo_unix, hi_unix)``, plus the tracked seconds inside it."""
    together, valid = {}, {}
    covered = 0.0
    dt_s = None
    for c in chunks:
        t = c["t_unix"]
        if t.size < 2 or t[-1] < lo_unix or t[0] >= hi_unix:
            continue
        dt_s = float(np.median(np.diff(t)))
        sel = (t >= lo_unix) & (t < hi_unix)
        covered += sel.sum() * dt_s
        for k, pair in enumerate(c["pairs"]):
            d = c["dist"][k, sel]
            v = np.isfinite(d)
            together[pair] = together.get(pair, 0.0) + float(np.sum(v & (d < threshold))) * dt_s
            valid[pair] = valid.get(pair, 0.0) + float(np.sum(v)) * dt_s
    res = gm.preference_index(together, valid, _groups(), focal=focal, min_valid=MIN_VALID_S)
    res["tracked_s"] = covered
    return res


# --------------------------------------------------------------------------
# load
# --------------------------------------------------------------------------
def load_block(animal: str, rec: str, source: str) -> Dict:
    """Holdout gate, then encounters, own/other labels and clipped spikes for one block."""
    from analysis.identity_controls.run_identity_controls import select_identity_events
    from database.lab_notebook import LabNotebook
    LabNotebook().assert_not_held_out(rec, _aid(animal), purpose="exploratory",
                                      multi_animal=False)
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.feral_import import load_feral_events
    from ingestion.kilosort_data_import import load_kilosort_data
    from video.behavioral_events import load_behavioral_events

    dsm = DataStorageManager(_aid(animal), rec)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    if source == "feral":
        events = load_feral_events(FERAL, date=rec[:8], min_support="reciprocal",
                                   behaviors="EC", session_id=dsm.session_id)
        events_file = f"{FERAL.name} (reciprocal, EC)"
    else:
        files = dsm.get_behavioral_event_files()
        if not files:
            raise ValueError("no scored event file for this date")
        events = load_behavioral_events(files, session_id=dsm.session_id)
        events_file = Path(files[0]).name
    sync = DataSyncManager(dsm, dio_channel=1)
    if not events.synchronize_with_ephys(sync, create_new_columns=True):
        raise RuntimeError("could not synchronise events with ephys")
    sel = select_identity_events(ks, events, _aid(animal), behavior_type="EC",
                                 max_opponents=None, min_events_per_class=1,
                                 time_window=WINDOW)
    t = np.asarray(sel["event_times"], float)
    partners = np.asarray(sel["labels"]).astype(str)
    labels, known = gm.own_other_labels(partners, animal, _groups())
    t, partners = t[known], partners[known]
    order = np.argsort(t)
    t, partners, labels = t[order], partners[order], labels[order]
    lo, hi = sel["ephys_time_range"]
    win_unix = (float(sync.convert_ephys_to_behavior(lo)),
                float(sync.convert_ephys_to_behavior(hi)))
    ev_unix = sync.convert_ephys_to_behavior(t) if t.size else np.zeros(0)
    spikes = gm.clip_spikes(sel["spike_times_list"], t, WINDOW[0] - 0.5, WINDOW[1] + 0.5) \
        if t.size else []
    return {"animal": animal, "recording": rec, "date": rec[:8], "source": source,
            "events_file": events_file, "event_times": t, "event_unix": np.asarray(ev_unix),
            "partners": partners, "labels": labels,
            "class_counts": {lab: int((labels == lab).sum()) for lab in (gm.OWN, gm.OTHER)},
            "n_unknown_partner": int((~known).sum()), "cluster_ids": list(sel["cluster_ids"]),
            "spikes": spikes, "n_cells": len(sel["cluster_ids"]),
            "ephys_time_range": (float(lo), float(hi)), "window_unix": win_unix,
            "fingerprint": _fingerprint(dsm)}


def _load_worker(animal: str, rec: str, source: str) -> Dict:
    try:
        return load_block(animal, rec, source)
    except Exception as exc:                       # noqa: BLE001 - one block must not stop the rest
        from database.lab_notebook import HoldoutIndeterminate, HoldoutViolation
        if isinstance(exc, (HoldoutViolation, HoldoutIndeterminate)):
            raise
        return {"animal": animal, "recording": rec, "date": rec[:8], "source": source,
                "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}


def _block_path(animal: str, rec: str, source: str) -> Path:
    return CACHE / "blocks" / f"{source}_{animal}_{rec}.pkl"


def stage_load(refresh: bool, jobs: int) -> None:
    todo = []
    for animal, rec in blocks():
        for source in ("feral",) + (("scored",) if rec.startswith(MERGE_DAY) else ()):
            if refresh or not _block_path(animal, rec, source).exists():
                todo.append((animal, rec, source))
    print(f"load: {len(todo)} blocks to load, {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_load_worker, *x) for x in todo]
        for fut in as_completed(futs):
            b = fut.result()
            _save(_block_path(b["animal"], b["recording"], b["source"]), b)
            msg = b.get("error") or f"{b['class_counts']}, {b['n_cells']} cells"
            print(f"  {b['source']} {b['animal']} {b['recording']}: {msg}", flush=True)


def all_blocks(source: str = "feral") -> List[Dict]:
    out = [_load(p) for p in sorted((CACHE / "blocks").glob(f"{source}_*.pkl"))]
    return [b for b in out if b is not None]


# --------------------------------------------------------------------------
# decode
# --------------------------------------------------------------------------
def _tests(spikes, t, labels, n_perm: int, seed: int) -> Dict:
    """Population and per-cell tests plus the time-only decoder, one set of events."""
    from analysis.identity_controls import identity_controls as ic
    folds = ic.time_block_folds(t, N_SPLITS)
    perms = ic.block_label_permutations(labels, t, BLOCK_S, n_perm, seed=seed)
    pop = ic.time_resolved_population_test(spikes, t, labels, folds, perms,
                                           np.array([np.mean(WINDOW)]),
                                           win_s=WINDOW[1] - WINDOW[0],
                                           n_components=N_COMPONENTS)
    X = ic.event_features(spikes, t, WINDOW, BIN)
    cell = ic.label_permutation_test(X, labels, folds, perms, keep_null_per_cell=False)
    tz = (t - t.mean()) / (t.std() or 1.0)
    time_only = float(ic.per_cell_scores(tz[:, None, None], labels, folds)[0])
    return {"pop_observed": float(pop["observed"][0]), "pop_null_mean": float(pop["null_mean"][0]),
            "pop_excess": float(pop["observed"][0] - pop["null_mean"][0]),
            "pop_p": float(pop["p_pointwise"][0]),
            "cell_observed": float(cell["observed_score"]), "cell_null_mean": float(cell["null_mean"]),
            "cell_excess": float(cell["effect"]), "cell_p": float(cell["p_population"]),
            "cell_resolvable": bool(cell["resolvable"]),
            "time_only_balanced_accuracy": time_only,
            "label_time_cramers_v": gm.label_time_clustering(labels, t, BLOCK_S),
            "n_events": int(t.size), "n_perm": int(n_perm)}


def decode_block(b: Dict, n_match: int, t_max: Optional[float] = None) -> Dict:
    import warnings
    t, labels, spikes = b["event_times"], b["labels"], b["spikes"]
    if t_max is not None:
        keep = t + WINDOW[1] < t_max
        t, labels = t[keep], labels[keep]
    counts = {lab: int((labels == lab).sum()) for lab in (gm.OWN, gm.OTHER)}
    out = {"animal": b["animal"], "recording": b["recording"], "source": b["source"],
           "class_counts": counts, "n_cells": b["n_cells"], "t_max": t_max,
           "window_unix": b["window_unix"]}
    if min(counts.values()) < MIN_EVENTS_GROUP:
        out["status"] = "below_floor"
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["full"] = _tests(spikes, t, labels, N_PERM, SEED)
        draws = []
        n = min(n_match, min(counts.values()))
        for k, idx in enumerate(gm.matched_draws(labels, n, N_DRAWS, seed=SEED)):
            draws.append(_tests(spikes, t[idx], labels[idx], N_PERM_DRAW, SEED + 1 + k))
        draws_hi = []
        if min(counts.values()) >= N_MATCH_HI:
            for k, idx in enumerate(gm.matched_draws(labels, N_MATCH_HI, N_DRAWS,
                                                     seed=SEED + 1000)):
                draws_hi.append(_tests(spikes, t[idx], labels[idx], N_PERM_DRAW,
                                       SEED + 1001 + k))
    out["n_match"] = n
    out["draws"] = pd.DataFrame(draws)
    out["draws_hi"] = pd.DataFrame(draws_hi)
    out["status"] = "success"
    return out


def _decode_path(b: Dict, tag: str = "") -> Path:
    return CACHE / "decode" / f"{b['source']}_{b['animal']}_{b['recording']}{tag}.pkl"


def _decode_worker(b: Dict, n_match: int, t_max, tag: str) -> Tuple[Dict, str]:
    t0 = time.time()
    try:
        r = decode_block(b, n_match, t_max)
    except Exception as exc:                       # noqa: BLE001
        r = {"animal": b["animal"], "recording": b["recording"], "source": b["source"],
             "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
    r["seconds"] = time.time() - t0
    return r, tag


def matched_n(feral: List[Dict]) -> int:
    ok = [min(b["class_counts"].values()) for b in feral
          if "error" not in b and min(b["class_counts"].values()) >= MIN_EVENTS_GROUP]
    if not ok:
        raise RuntimeError("no block reaches the per-class floor")
    return int(min(ok))


def stage_decode(refresh: bool, jobs: int) -> None:
    feral = all_blocks("feral")
    n_match = matched_n(feral)
    print(f"decode: {len(feral)} FERAL blocks, matched n = {n_match} per class", flush=True)
    keys = [f"{b['animal']}|{b['recording']}|group_fullN" for b in feral]
    fam = _declare(FAMILY_BLOCKS, keys, notes=(
        "One test per (rat 630/631, recording block) on Dec 16, 17, 18, 20, 21 (Dec 19/22 "
        "held out): own v other housing group, FERAL reciprocal EC, every partner of known "
        f"group; population LDA on {N_COMPONENTS} PCs of [0, 2) s rates, time-contiguous "
        f"folds ({N_SPLITS}), 15-min block shuffle, {N_PERM} permutations; p = pointwise "
        f"population p. Blocks with fewer than {MIN_EVENTS_GROUP} encounters in a class are "
        "abandoned (rule fixed before the run). Exploratory: the published per-cell group "
        "decode on these blocks (shuffled folds, free shuffle) had been seen."))
    todo = []
    for b in feral:
        if refresh or not _decode_path(b).exists():
            todo.append((b, n_match, None, ""))
    for b in all_blocks("scored"):
        if refresh or not _decode_path(b).exists():
            todo.append((b, n_match, None, ""))
    for b in feral:      # sensitivity: rat631 merge-day morning before the recording event
        if b["animal"] == "rat631" and b["recording"] == "20251216_094334":
            tag = f"_pre{int(RECORDING_EVENT_S)}"
            if refresh or not _decode_path(b, tag).exists():
                todo.append((b, n_match, RECORDING_EVENT_S, tag))
    print(f"decode: {len(todo)} jobs, {jobs} workers", flush=True)
    nb = _notebook()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_decode_worker, *x) for x in todo]
        for fut in as_completed(futs):
            r, tag = fut.result()
            _save(_decode_path(r, tag), r)
            print(f"  {r['source']} {r['animal']} {r['recording']}{tag}: {r['status']} "
                  f"{r.get('class_counts')} ({r['seconds']:.0f} s)"
                  + (f" pop excess {r['full']['pop_excess']:+.3f} p {r['full']['pop_p']:.3f}; "
                     f"matched median {r['draws']['pop_excess'].median():+.3f}"
                     if r["status"] == "success" else f" {r.get('error', '')}"), flush=True)
    # record the family (idempotent: only tests still open are written)
    den = nb.family_denominator(fam)
    for b in feral:
        r = _load(_decode_path(b))
        key = f"{b['animal']}|{b['recording']}|group_fullN"
        _record(nb, fam, key, b, r)
    print(f"family {fam}: {nb.family_denominator(fam)}", flush=True)


def _record(nb, fam: int, key: str, b: Dict, r: Optional[Dict]) -> None:
    from database.lab_notebook import FamilyTest
    with nb.get_db_session() as db:
        ft = db.query(FamilyTest).filter(FamilyTest.test_family_id == fam,
                                         FamilyTest.test_key == key).first()
        state = None if ft is None else ft.status
    if state not in (None, "declared"):
        return
    if r is None or "error" in b or r["status"] == "failed":
        nb.abandon_family_test(fam, key, outcome_dependent=False,
                               criterion_available_a_priori=True,
                               reason=f"failed to load or decode: "
                                      f"{(b.get('error') or (r or {}).get('error'))!s:.300}")
        return
    if r["status"] == "below_floor":
        nb.abandon_family_test(fam, key, outcome_dependent=False,
                               criterion_available_a_priori=True,
                               reason=f"fewer than {MIN_EVENTS_GROUP} encounters in a class "
                                      f"{r['class_counts']} (rule fixed before the run)")
        return
    f = r["full"]
    it = nb.log_iteration(
        MODULE, {"animal_id": _aid(b["animal"]), "session_id": b["recording"],
                 "labels": "housing_group_own_v_other", "events": b["events_file"],
                 "window": list(WINDOW), "n_components": N_COMPONENTS, "n_splits": N_SPLITS,
                 "block_s": BLOCK_S, "n_shuffles": N_PERM},
        {"status": "success", "p_value": f["pop_p"], **{k: v for k, v in f.items()},
         "class_counts": r["class_counts"], "n_cells": r["n_cells"],
         "matched_n_per_class": r["n_match"],
         "matched_pop_excess_median": float(r["draws"]["pop_excess"].median()),
         "matched_cell_excess_median": float(r["draws"]["cell_excess"].median())},
        animal_id=_aid(b["animal"]), session_id=b["recording"], test_family_id=fam, seed=SEED,
        dataset_fingerprint=(b.get("fingerprint") or (None, None))[0],
        fingerprint_method=(b.get("fingerprint") or (None, None))[1])
    nb.record_family_test(fam, key, iteration_id=it.id, p_value=f["pop_p"])


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def block_table(source: str = "feral", tag: str = "") -> pd.DataFrame:
    chunks, body = load_behaviour()
    thr = gm.TOGETHER_BODY_LENGTHS * body
    rows = []
    for b in all_blocks(source):
        r = _load(_decode_path(b, tag))
        row = {"animal": b["animal"], "recording": b["recording"], "date": b["date"],
               "source": source}
        if "error" in b or r is None:
            row["status"] = "failed"
            rows.append(row)
            continue
        lo, hi = b["window_unix"]
        if tag:
            hi = min(hi, lo + (RECORDING_EVENT_S - b["ephys_time_range"][0]))
        colony = behaviour_in_window(chunks, lo, hi, thr)
        focal = behaviour_in_window(chunks, lo, hi, thr, focal=b["animal"])
        start_local = pd.Timestamp(lo, unit="s", tz="UTC").tz_convert(TZ)
        row.update({
            "status": r["status"], "n_cells": r["n_cells"],
            "n_own": r["class_counts"][gm.OWN], "n_other": r["class_counts"][gm.OTHER],
            "start_local": start_local.strftime("%m-%d %H:%M"),
            "morning": start_local.hour < 12,
            "x_days": _days_since_merge((lo + hi) / 2),
            "window_h": (hi - lo) / 3600.0, "tracked_h": colony["tracked_s"] / 3600.0,
            "beh_own": colony["own"], "beh_other": colony["other"],
            "beh_own_minus_other": colony["own_minus_other"],
            "beh_focal_own_minus_other": focal["own_minus_other"],
            "beh_other_fraction_share": colony["other_fraction"] /
                                        (colony["own_fraction"] + colony["other_fraction"]),
        })
        if r["status"] == "success":
            f, d = r["full"], r["draws"]
            row.update({
                "pop_observed": f["pop_observed"], "pop_null_mean": f["pop_null_mean"],
                "pop_excess": f["pop_excess"], "pop_p": f["pop_p"],
                "cell_excess": f["cell_excess"], "cell_p": f["cell_p"],
                "time_only_ba": f["time_only_balanced_accuracy"],
                "label_time_v": f["label_time_cramers_v"], "n_match": r["n_match"],
                "m_pop_excess": d["pop_excess"].median(),
                "m_pop_excess_lo": d["pop_excess"].quantile(0.025),
                "m_pop_excess_hi": d["pop_excess"].quantile(0.975),
                "m_pop_observed": d["pop_observed"].median(),
                "m_cell_excess": d["cell_excess"].median(),
                "m_cell_observed": d["cell_observed"].median(),
            })
            dh = r.get("draws_hi")
            if dh is not None and len(dh):
                row.update({"m30_pop_excess": dh["pop_excess"].median(),
                            "m30_pop_excess_lo": dh["pop_excess"].quantile(0.025),
                            "m30_pop_excess_hi": dh["pop_excess"].quantile(0.975),
                            "m30_cell_excess": dh["cell_excess"].median()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["animal", "recording"]).reset_index(drop=True)


def day_behaviour() -> pd.DataFrame:
    """Whole-day (all tracked chunks) preference index per analysed day."""
    chunks, body = load_behaviour()
    thr = gm.TOGETHER_BODY_LENGTHS * body
    rows = []
    for date in DAYS:
        lo = pd.Timestamp(date, tz=TZ).timestamp()
        res = behaviour_in_window(chunks, lo, lo + 86400, thr)
        row = {"date": date, "x_days": _days_since_merge(lo + 43200), "own": res["own"],
               "other": res["other"], "own_minus_other": res["own_minus_other"],
               "tracked_h": res["tracked_s"] / 3600.0, "n_own_pairs": res["n_own_pairs"],
               "n_other_pairs": res["n_other_pairs"]}
        for rat in RATS:
            row[f"{rat}_own_minus_other"] = behaviour_in_window(
                chunks, lo, lo + 86400, thr, focal=rat)["own_minus_other"]
        rows.append(row)
    return pd.DataFrame(rows)


def draw_drop(animal: str) -> Dict:
    """Merge day minus day 2, matched-n population excess, pooled over each day's blocks.

    The interval is the 2.5-97.5 percentile of (mean over Dec 16 blocks of draw k) minus
    (mean over Dec 17 blocks of draw k), pairing draws by index; draws are independent
    across blocks, so this is a spread of subsampling noise, not a test.
    """
    per_day = {}
    for b in all_blocks("feral"):
        if b["animal"] != animal or b["date"] not in (MERGE_DAY, "20251217"):
            continue
        r = _load(_decode_path(b))
        if r is not None and r.get("status") == "success":
            per_day.setdefault(b["date"], []).append(r["draws"]["pop_excess"].to_numpy())
    if len(per_day) < 2:
        return {"animal": animal, "drop": float("nan")}
    a = np.mean(per_day[MERGE_DAY], axis=0)
    c = np.mean(per_day["20251217"], axis=0)
    d = a - c
    return {"animal": animal, "drop": float(np.median(d)),
            "drop_lo": float(np.quantile(d, 0.025)), "drop_hi": float(np.quantile(d, 0.975)),
            "n_blocks_merge": len(per_day[MERGE_DAY]), "n_blocks_day2": len(per_day["20251217"])}


def stage_summary() -> None:
    tab = block_table("feral")
    scored = block_table("scored") if all_blocks("scored") else pd.DataFrame()
    pre = block_table("feral", tag=f"_pre{int(RECORDING_EVENT_S)}")
    pre = pre[(pre["animal"] == "rat631") & (pre["recording"] == "20251216_094334")] \
        if len(pre) else pre
    days = day_behaviour()
    _, body = load_behaviour()

    fam = _declare(FAMILY_MAIN, [f"{r}|neural_v_behaviour" for r in RATS], notes=(
        "One test per rat (630, 631): Spearman rho between each block's matched-n population "
        "group-decoding excess (median over 50 draws of observed minus block-shuffle null mean) "
        "and the colony behavioural own-minus-other preference index in the same block window; "
        "one-sided (rho > 0), exact permutation over block pairings when <= 8 blocks. "
        "Prediction declared before the decode stage ran: if group coding follows group "
        "mixing, rho > 0. Exploratory, 2 rats; blocks below the per-class floor excluded."))
    nb = _notebook()
    tests = {}
    for rat in RATS:
        sub = tab[(tab["animal"] == rat) & (tab["status"] == "success")]
        res = gm.spearman_permutation(sub["m_pop_excess"], sub["beh_own_minus_other"],
                                      alternative="greater", seed=SEED)
        tests[rat] = res
        key = f"{rat}|neural_v_behaviour"
        from database.lab_notebook import FamilyTest
        with nb.get_db_session() as db:
            ft = db.query(FamilyTest).filter(FamilyTest.test_family_id == fam,
                                             FamilyTest.test_key == key).first()
            open_ = ft is None or ft.status == "declared"
        if open_ and np.isfinite(res["p"]):
            it = nb.log_iteration(
                MODULE, {"animal_id": _aid(rat), "test": "spearman_neural_v_behaviour",
                         "blocks": sub["recording"].tolist(), "alternative": "greater",
                         "behaviour": f"colony own-other preference index, together < 1.5 "
                                      f"body lengths ({body:.0f} px)"},
                {"status": "success", "p_value": res["p"], "rho": res["rho"], "n_blocks": res["n"],
                 "exact": res["exact"]},
                animal_id=_aid(rat), session_id="20251216..20251221", test_family_id=fam,
                seed=SEED)
            nb.record_family_test(fam, key, iteration_id=it.id, p_value=res["p"])
    fdr = nb.family_fdr(fam)
    fdr_blocks = nb.family_fdr(nb.get_or_create_test_family(FAMILY_BLOCKS).id)

    # sensitivities (descriptive)
    sens = {}
    for rat in RATS:
        sub = tab[(tab["animal"] == rat) & (tab["status"] == "success")]
        sens[f"{rat} morning blocks"] = gm.spearman_permutation(
            sub.loc[sub["morning"], "m_pop_excess"], sub.loc[sub["morning"], "beh_own_minus_other"])
        sens[f"{rat} focal-rat behaviour"] = gm.spearman_permutation(
            sub["m_pop_excess"], sub["beh_focal_own_minus_other"])
        sens[f"{rat} per-cell excess"] = gm.spearman_permutation(
            sub["m_cell_excess"], sub["beh_own_minus_other"])
        s30 = sub.dropna(subset=["m30_pop_excess"]) if "m30_pop_excess" in sub else sub.iloc[:0]
        sens[f"{rat} matched n = {N_MATCH_HI} (blocks with >= {N_MATCH_HI} per class)"] = \
            gm.spearman_permutation(s30["m30_pop_excess"], s30["beh_own_minus_other"])
        sens[f"{rat} full n, population excess"] = gm.spearman_permutation(
            sub["pop_excess"], sub["beh_own_minus_other"])
        sens[f"{rat} days since merge (rho < 0)"] = gm.spearman_permutation(
            sub["m_pop_excess"], sub["x_days"], alternative="less")
    if len(pre) and pre.iloc[0].get("status") == "success":
        sub = tab[(tab["animal"] == "rat631") & (tab["status"] == "success")].copy()
        sub.loc[sub["recording"] == "20251216_094334",
                ["m_pop_excess", "beh_own_minus_other"]] = \
            pre.iloc[0][["m_pop_excess", "beh_own_minus_other"]].to_numpy()
        sens[f"rat631 Dec 16 morning cut at {int(RECORDING_EVENT_S)} s"] = \
            gm.spearman_permutation(sub["m_pop_excess"], sub["beh_own_minus_other"])
    drops = [draw_drop(r) for r in RATS]

    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "blocks_feral.csv", index=False)
    if len(scored):
        scored.to_csv(OUT / "blocks_scored_dec16.csv", index=False)
    if len(pre):
        pre.to_csv(OUT / "block_rat631_dec16_pre_event.csv", index=False)
    days.to_csv(OUT / "days_behaviour.csv", index=False)
    summary = {"body_length_px": body, "threshold_px": gm.TOGETHER_BODY_LENGTHS * body,
               "matched_n_per_class": int(tab["n_match"].dropna().min()) if "n_match" in tab else None,
               "tests": tests, "family_main": fdr, "family_blocks": fdr_blocks,
               "sensitivities": sens, "drop_dec16_minus_dec17": drops}
    with open(OUT / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    from analysis.group_mixing_days.group_mixing_plots import plot_summary
    plot_summary(tab, days, scored, OUT / "group_mixing_days")
    print(json.dumps({"tests": tests, "drops": drops}, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=["behaviour", "load", "decode", "summary"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args(argv)
    for s in a.stages:
        t0 = time.time()
        if s == "behaviour":
            stage_behaviour(a.refresh, a.jobs)
        elif s == "load":
            stage_load(a.refresh, a.jobs)
        elif s == "decode":
            stage_decode(a.refresh, a.jobs)
        else:
            stage_summary()
        print(f"[{s}] {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
