"""Meet-and-greet sessions: loading, schedule slots and visits.

In a meet-and-greet session one implanted rat stays in the arena while
opponents are brought in one at a time, each for a ~15-min slot. The
schedule (``schedule.csv``: local wall-clock ``time``, ``opponent``,
``notes``) runs through every opponent twice, so each opponent has two
blocks, one per *visit*, about 2.5 h apart. A partner's identity is then
confounded with time in session within a visit but not across visits. The
time control is to train on one visit and test on the other, against a null
that re-pairs the blocks
(:func:`analysis.identity_controls.identity_controls.visit_folds`,
:func:`~analysis.identity_controls.identity_controls.block_pairing_permutations`).

These sessions are outside every config: ``DataStorageManager`` cannot
address them. :func:`load_meet_and_greet_session` therefore loads the three
streams from explicit paths:

- spikes: ``load_kilosort_data`` on ``<root>/ephys/<rat>/<stamp>_merged.kilosort/kilosort4``;
- events: ``<root>/behavior_event_df.csv``, the file Misha named on
  2026-12-03. It is outside a date-named directory, the documented
  ``HZ-DATA-007`` exception, and the run parameters say so;
- clock: ``<root>/ephys/<rat>/sync_results.pkl``, through
  :class:`ingestion.sync_results_pkl.SyncResultsPklSync`.

Cell and event selection are those of the published per-cell decode, via
:func:`analysis.identity_controls.run_identity_controls.select_identity_events`.

Units: seconds on the ephys clock (the absolute sample clock / 30000). The
schedule's wall-clock times are read in ``SCHEDULE_TZ``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path(r"\\nearline.hhmi.org\karpova\TervoLab\data\RatCity\cohort9\meetandgreet\rat4679")
DEFAULT_ANIMAL = "4679"
DEFAULT_RECORDING = "20261022_155923"
COHORT = "cohort9"
SCHEDULE_TZ = "America/New_York"

#: Fraction of events that must fall in their own opponent's schedule slot
#: (with ``SLOT_TOLERANCE_S`` either side) before anything is decoded.
MIN_FRAC_IN_SLOT = 0.95
SLOT_TOLERANCE_S = 60.0


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

def read_schedule(path: Union[str, Path], date: str, sync, *,
                  last_slot_s: float = 900.0, tz: str = SCHEDULE_TZ) -> pd.DataFrame:
    """Schedule slots on the ephys clock.

    ``date`` is ``YYYYMMDD``. ``sync`` must expose ``mapping['slope']`` and
    ``mapping['intercept_pulse_clock']`` (true Unix time = slope * ephys +
    intercept), which :class:`~ingestion.sync_results_pkl.SyncResultsPklSync`
    does. A slot ends where the next one starts, and the last slot lasts
    ``last_slot_s``. Returns one row per slot with ``slot``, ``opponent``
    (``rat<id>``), ``start_s``, ``end_s``, ``visit`` (1 or 2, the opponent's
    first or second slot) and ``wall_time``.
    """
    sch = pd.read_csv(path, encoding="utf-8-sig")
    day = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]}")
    wall = [(day + pd.Timedelta(f"{t}:00")).tz_localize(tz) for t in sch["time"].astype(str)]
    unix = np.array([w.timestamp() for w in wall])
    slope = float(sync.mapping["slope"])
    icpt = float(sync.mapping["intercept_pulse_clock"])
    start = (unix - icpt) / slope
    out = pd.DataFrame({
        "slot": np.arange(len(sch)),
        "opponent": ["rat" + str(o).strip().removeprefix("rat") for o in sch["opponent"]],
        "wall_time": sch["time"].astype(str),
        "start_s": start,
        "end_s": np.append(start[1:], start[-1] + last_slot_s),
    })
    if np.any(np.diff(out["start_s"]) <= 0):
        raise ValueError("schedule times are not increasing")
    out["visit"] = out.groupby("opponent").cumcount() + 1
    counts = out["opponent"].value_counts()
    if not (counts == 2).all():
        raise ValueError(f"every opponent must have exactly two slots: {counts.to_dict()}")
    return out


def assign_visits(event_times: np.ndarray, labels: np.ndarray, schedule: pd.DataFrame,
                  tolerance_s: float = SLOT_TOLERANCE_S) -> Dict:
    """Visit, slot and schedule agreement per event.

    An event of opponent ``k`` is put in whichever of ``k``'s two slots is
    nearer in time (distance 0 inside a slot). ``in_slot`` is True when the
    event lies within ``tolerance_s`` of that slot. ``in_scheduled_slot`` is
    the stricter check, that the slot containing the event belongs to ``k``.
    Events of an opponent the schedule does not list raise.
    """
    t = np.asarray(event_times, dtype=np.float64)
    labels = np.asarray(labels)
    visit = np.zeros(t.size, dtype=np.int64)
    slot = np.zeros(t.size, dtype=np.int64)
    dist = np.zeros(t.size, dtype=np.float64)
    for k in np.unique(labels):
        rows = schedule[schedule["opponent"] == k].sort_values("start_s")
        if len(rows) != 2:
            raise ValueError(f"{k} has {len(rows)} schedule slots, expected 2")
        idx = np.flatnonzero(labels == k)
        d = np.stack([np.maximum(0.0, np.maximum(r.start_s - t[idx], t[idx] - r.end_s))
                      for r in rows.itertuples()])
        pick = np.argmin(d, axis=0)
        visit[idx] = rows["visit"].to_numpy()[pick]
        slot[idx] = rows["slot"].to_numpy()[pick]
        dist[idx] = d[pick, np.arange(idx.size)]
    containing = np.searchsorted(schedule["start_s"].to_numpy(), t, side="right") - 1
    containing_opp = np.where(containing >= 0,
                              schedule["opponent"].to_numpy()[np.clip(containing, 0, None)], "")
    return {
        "visit": visit,
        "slot": slot,
        "distance_to_slot_s": dist,
        "in_slot": dist <= tolerance_s,
        "in_scheduled_slot": containing_opp == labels,
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def session_paths(root: Union[str, Path] = DEFAULT_ROOT, animal_id: str = DEFAULT_ANIMAL,
                  recording_id: str = DEFAULT_RECORDING) -> Dict[str, Path]:
    root = Path(root)
    rat = "rat" + str(animal_id).removeprefix("rat")
    ephys = root / "ephys" / rat
    return {
        "root": root,
        "kilosort": ephys / f"{recording_id}_merged.kilosort" / "kilosort4",
        "events": root / "behavior_event_df.csv",
        "sync": ephys / "sync_results.pkl",
        "schedule": root / "schedule.csv",
    }


def load_meet_and_greet_session(root: Union[str, Path] = DEFAULT_ROOT,
                                animal_id: str = DEFAULT_ANIMAL, *,
                                recording_id: str = DEFAULT_RECORDING,
                                behavior_type: Optional[Union[str, Iterable[str]]] = ("SN", "EC"),
                                max_opponents: Optional[int] = None,
                                min_events_per_class: int = 5,
                                time_window: Tuple[float, float] = (-1.0, 2.0),
                                baseline_window: Optional[Tuple[float, float]] = (-2.0, -1.0),
                                quality_thresholds: Optional[Dict] = None,
                                min_frac_in_slot: float = MIN_FRAC_IN_SLOT,
                                on_thin_visit: str = "raise",
                                ks_data=None) -> Dict:
    """Holdout gate, then load and select one meet-and-greet session.

    Returns the dict of ``select_identity_events`` (``cluster_ids``,
    ``spike_times_list``, ``event_times``, ``labels``, ``ephys_time_range``,
    ``class_counts`` ...) plus ``visit``, ``slot``, the schedule check,
    ``schedule``, ``sync``, ``ks_data``, ``behavior_data``, ``paths``,
    ``n_event_rows`` and ``n_quality_cells``.

    Raises ``RuntimeError`` (sanity gate) if fewer than ``min_frac_in_slot``
    of the selected events lie in their own opponent's slot. A class with
    fewer than ``min_events_per_class`` events in either visit raises with
    ``on_thin_visit='raise'``. With ``'drop'`` it is removed from every
    returned array and listed in ``dropped_thin_visit``. That choice rests on
    event counts alone, so it is outcome-independent. ``ks_data`` can be
    passed in to avoid reloading spikes across calls.
    """
    if on_thin_visit not in ("raise", "drop"):
        raise ValueError(f"on_thin_visit must be 'raise' or 'drop', got {on_thin_visit!r}")
    from database.lab_notebook import LabNotebook

    LabNotebook().assert_not_held_out(recording_id, str(animal_id).removeprefix("rat"),
                                      cohort=COHORT)

    from analysis.identity_controls.run_identity_controls import select_identity_events
    from ingestion.kilosort_data_import import load_kilosort_data
    from ingestion.sync_results_pkl import SyncResultsPklSync
    from video.behavioral_events import load_behavioral_events

    paths = session_paths(root, animal_id, recording_id)
    if ks_data is None:
        ks_data = load_kilosort_data(paths["kilosort"])
    behavior = load_behavioral_events(paths["events"], session_id=recording_id)
    n_event_rows = int(len(behavior.events_data))
    sync = SyncResultsPklSync(paths["sync"])
    if not behavior.synchronize_with_ephys(sync, create_new_columns=True):
        raise RuntimeError("could not synchronize behavioural events with the ephys clock")

    selected = select_identity_events(
        ks_data, behavior, str(animal_id).removeprefix("rat"),
        behavior_type=list(behavior_type) if isinstance(behavior_type, (list, tuple))
        else behavior_type,
        max_opponents=max_opponents, min_events_per_class=min_events_per_class,
        time_window=time_window, baseline_window=baseline_window,
        quality_thresholds=quality_thresholds)

    schedule = read_schedule(paths["schedule"], recording_id[:8], sync)
    v = assign_visits(selected["event_times"], selected["labels"], schedule)
    frac_in_slot = float(np.mean(v["in_slot"]))
    if frac_in_slot < min_frac_in_slot:
        raise RuntimeError(f"only {frac_in_slot:.1%} of events lie in their opponent's schedule "
                           f"slot (need {min_frac_in_slot:.0%}); check the sync")
    labels = np.asarray(selected["labels"])
    per_visit = {str(k): {int(vi): int(np.sum((labels == k) & (v["visit"] == vi)))
                          for vi in (1, 2)} for k in np.unique(labels)}
    thin = {k: c for k, c in per_visit.items() if min(c.values()) < min_events_per_class}
    if thin and on_thin_visit == "raise":
        raise RuntimeError(f"classes with < {min_events_per_class} events in a visit: {thin}")
    out = dict(selected)
    if thin:
        keep = ~np.isin(labels, list(thin))
        if len(np.unique(labels[keep])) < 2:
            raise RuntimeError(f"fewer than 2 classes left after dropping {sorted(thin)}")
        for key in ("event_times", "event_end_times", "labels"):
            out[key] = np.asarray(out[key])[keep]
        v = {k: np.asarray(a)[keep] for k, a in v.items()}
        per_visit = {k: c for k, c in per_visit.items() if k not in thin}
        classes, counts = np.unique(out["labels"], return_counts=True)
        out["class_counts"] = {str(c): int(n) for c, n in zip(classes, counts)}
        logger.warning("dropped %s: < %d events in a visit (%s)", sorted(thin),
                       min_events_per_class, thin)

    out.update({
        "status": "success",
        "animal_id": str(animal_id).removeprefix("rat"),
        "recording_id": recording_id,
        "visit": v["visit"],
        "slot": v["slot"],
        "distance_to_slot_s": v["distance_to_slot_s"],
        "dropped_thin_visit": thin,
        "frac_in_slot": frac_in_slot,
        "frac_in_scheduled_slot": float(np.mean(v["in_scheduled_slot"])),
        "events_per_visit": per_visit,
        "schedule": schedule,
        "sync": sync,
        "ks_data": ks_data,
        "behavior_data": behavior,
        "paths": {k: str(p) for k, p in paths.items()},
        "n_event_rows": n_event_rows,
        "n_quality_cells": len(selected["cluster_ids"]),
        "behavior_type": list(behavior_type) if isinstance(behavior_type, (list, tuple))
        else behavior_type,
    })
    return out
