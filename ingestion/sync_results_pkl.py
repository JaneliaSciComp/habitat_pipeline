"""Ephys <-> behaviour clock map from a precomputed ``sync_results.pkl``.

Some recordings, the cohort-9 meet-and-greet sessions among them, are outside
every config: ``DataStorageManager`` cannot address them and the Greyware fit
file does not cover them. They come with a per-rat ``sync_results.pkl``
written by the lab's pulse-matching tool. It holds DIO pulse sample counts
matched to timekeeper pulse-log times, plus ``pulse_clock_offset``, the
offset between the pulse-log clock and the video clock that behavioural
events are scored on. This module turns that pickle into a sync object with
the interface of :class:`ingestion.ephys_sync.DataSyncManager`
(``slope``, ``intercept``, ``mapping``, ``convert_behavior_to_ephys``,
``convert_ephys_to_behavior``; the same duck type as
:class:`ingestion.nwb_import.IdentitySyncManager`).

Pickle fields used
------------------
``matched_frame_ids``
    DIO pulse times in samples on the day's absolute sample clock: the clock
    ``load_kilosort_data`` maps spikes onto, so ``/ sample_rate`` is
    ephys seconds.
``matched_timestamps``
    The matched pulse-log times, Unix seconds on the timekeeper clock.
``pulse_clock_offset``
    ``pulse_log_s = video_s + pulse_clock_offset``. The sign was checked on
    the rat4679 meet-and-greet (2026-12-03): with it, 97% of scored events fall
    in the schedule slot of the right opponent.
``sample_rate``
    Optional, default 30000.

The map
-------
``behaviour_s = slope * ephys_s + intercept``, the convention of
``DataSyncManager``, with behaviour on the video clock (what
``synchronize_with_ephys`` hands in, ns / 1e9). The fit regresses pulse-log
time on ephys time over the matched pairs, then shifts the intercept by
``-pulse_clock_offset``.

The matcher's output can end in spurious matches whose offset jumps by
thousands of seconds; the rat4679 pickle has 12 of 1285. Inliers are therefore
chosen first against a slope-1 line through the median offset, within
``inlier_tol_s``, and then refitted. ``mapping`` records how many survived
and the residuals, and construction raises if fewer than ``min_inliers`` do.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Union

import numpy as np

DEFAULT_SAMPLE_RATE = 30000


def fit_sync_results(matched_samples, matched_pulse_s, *, sample_rate: float = DEFAULT_SAMPLE_RATE,
                     inlier_tol_s: float = 0.05, min_inliers: int = 20) -> dict:
    """Robust linear fit ``pulse_s = slope * ephys_s + intercept`` on matched pairs.

    Two passes. Inliers are pairs within ``inlier_tol_s`` of a slope-1 line
    through the median offset. Least squares on those gives a line, and the
    inliers are chosen again against that line with the same tolerance. The
    second pass keeps a few-ppm clock drift from rejecting the ends of a long
    recording.
    Returns the fit and its diagnostics. Raises ``ValueError`` if fewer than
    ``min_inliers`` pairs survive.
    """
    e = np.asarray(matched_samples, dtype=np.float64).ravel() / float(sample_rate)
    b = np.asarray(matched_pulse_s, dtype=np.float64).ravel()
    if e.shape != b.shape:
        raise ValueError("matched_samples and matched_pulse_s must have the same length")
    if e.size < min_inliers:
        raise ValueError(f"only {e.size} matched pairs (need >= {min_inliers})")

    inlier = np.abs((b - e) - np.median(b - e)) < inlier_tol_s
    for _ in range(2):
        if inlier.sum() < min_inliers:
            raise ValueError(f"only {int(inlier.sum())} inlier pairs within {inlier_tol_s} s "
                             f"(need >= {min_inliers})")
        slope, intercept = np.polyfit(e[inlier], b[inlier], 1)
        inlier = np.abs(b - (slope * e + intercept)) < inlier_tol_s
    if inlier.sum() < min_inliers:
        raise ValueError(f"only {int(inlier.sum())} inlier pairs after refit")
    slope, intercept = np.polyfit(e[inlier], b[inlier], 1)

    resid = b[inlier] - (slope * e[inlier] + intercept)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((b[inlier] - b[inlier].mean()) ** 2))
    abs_ms = np.abs(resid) * 1e3
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "n_matches": int(e.size),
        "n_inliers": int(inlier.sum()),
        "n_outliers": int((~inlier).sum()),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "residual_ms_median": float(np.median(abs_ms)),
        "residual_ms_p95": float(np.percentile(abs_ms, 95)),
        "residual_ms_max": float(abs_ms.max()),
        "inlier_span_ephys_s": (float(e[inlier].min()), float(e[inlier].max())),
        "inlier_tol_s": float(inlier_tol_s),
        "inlier_mask": inlier,
    }


class SyncResultsPklSync:
    """``DataSyncManager``-compatible map built from a ``sync_results.pkl``.

    ``slope`` and ``intercept`` map ephys seconds to *video-clock* seconds,
    the clock of ``ts_start`` / ``ts_end`` in the behavioural event CSV.
    """

    def __init__(self, pkl_path: Union[str, Path], *, sample_rate: float = None,
                 inlier_tol_s: float = 0.05, min_inliers: int = 20):
        self.pkl_path = str(pkl_path)
        with open(pkl_path, "rb") as fh:
            raw = pickle.load(fh)
        for key in ("matched_frame_ids", "matched_timestamps", "pulse_clock_offset"):
            if key not in raw:
                raise KeyError(f"{pkl_path}: no {key!r} in sync results")
        sr = float(sample_rate if sample_rate is not None
                   else raw.get("sample_rate", DEFAULT_SAMPLE_RATE))
        fit = fit_sync_results(raw["matched_frame_ids"], raw["matched_timestamps"],
                               sample_rate=sr, inlier_tol_s=inlier_tol_s,
                               min_inliers=min_inliers)
        offset = float(raw["pulse_clock_offset"])
        self.slope = fit["slope"]
        # pulse = slope*e + c and pulse = video + offset  =>  video = slope*e + c - offset
        self.intercept = fit["intercept"] - offset
        self.pulse_clock_offset = offset
        self.sample_rate = sr
        self.mapping = {k: v for k, v in fit.items() if k != "inlier_mask"}
        self.mapping.update({
            "intercept_pulse_clock": fit["intercept"],
            "intercept": self.intercept,
            "pulse_clock_offset": offset,
            "sample_rate": sr,
            "method_used": raw.get("method_used"),
            "source": "sync_results_pkl",
            "pkl_path": self.pkl_path,
        })
        self.session_id = Path(pkl_path).parent.name

    def convert_ephys_to_behavior(self, ephys_timestamps):
        return self.slope * np.asarray(ephys_timestamps, dtype=float) + self.intercept

    def convert_behavior_to_ephys(self, behavior_timestamps):
        return (np.asarray(behavior_timestamps, dtype=float) - self.intercept) / self.slope

    def __repr__(self) -> str:
        return (f"SyncResultsPklSync({self.pkl_path}, slope={self.slope:.9f}, "
                f"n_inliers={self.mapping['n_inliers']}/{self.mapping['n_matches']})")
