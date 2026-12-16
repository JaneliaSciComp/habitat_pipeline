"""'One second in RatCity': a 15-s looping opening video at 2x speed (30 s of recording).

Left: the APT arena footage of recording ``20251216_094334`` with every tracked rat marked
(the four implanted rats in their own colours with a 2-s trail). Right: one scrolling spike
raster per implanted rat (613, 615, 630, 631; Kilosort 4 quality units): a fixed "now" line in
the middle, spikes moving right to left, the past half coloured, the coming half grey.
Everything is on one ephys clock. No date or wall clock is drawn; the footage gets one fixed
linear contrast stretch for the whole clip.
No numbers are drawn into the video: every callout number goes to ``summary.json``.

Real data only:

* a rat is drawn in an output frame only if APT tracked it in that frame's source frame
  (placeholder rows dropped, no gap filling, trails break across gaps);
* output frames take the nearest APT frame on the movie's own ``_ts.npy`` clock, |dt| <= 25 ms;
* spikes are drawn as single ticks, unsmoothed.

Stages (``scan`` stops for a human to pick the window; ``render`` never reads the share)::

    python -m analysis.trajectory_exports.export_one_second_video --stage scan
    python -m analysis.trajectory_exports.export_one_second_video --stage prepare --t-start T0
    python -m analysis.trajectory_exports.export_one_second_video --stage render --t-start T0 \\
        --preview 0,150,300,449
    python -m analysis.trajectory_exports.export_one_second_video --stage render --t-start T0

Positions stay in APT pixels (no calibration exists for the APT frame; CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402
from analysis.trajectory_exports import export_arena_video as av  # noqa: E402

SESSION = "20251216_094334"
DATE = SESSION[:8]
IMPLANTED = ["613", "615", "630", "631"]
EVENT_FILE_NAME = f"{DATE}_behavior_event_df.csv"
EXPECTED_EVENT_ROWS = 1141
FERAL_CSV = results_dir("feral_import") / "feral_dyadic_events.csv"

OUT_S = 15.0                            # output duration (s)
SPEED = 2.0                             # recording seconds per output second
WIN_S = OUT_S * SPEED                   # recording span shown (30 s)
STEP_S = 1.0
FPS = 30
N_FRAMES = int(round(OUT_S * FPS))      # 450
RASTER_HALF_S = 5.0                     # raster shows now +- this (recording s)
MIN_UNITS = 30                          # per implanted rat, firing in the window
TRACK_FRAC = 0.90
TOP_K = 5
FRAME_TOL_S = 0.025                     # output frame -> nearest APT frame
VIS_TOL_S = 0.005                       # a track row belongs to a source frame (40 Hz grid)
MIN_FRAME_COVER = 0.98                  # a scan window needs >= this share of expected frames
PRE_TRACK_S = 3.0
SORT_SPAN_S = 300.0                     # unit sort fitted on the 5 min centred on the window
SORT_BIN_S = 0.25
TRAIL_S = 2.0
TRAIL_GAP_S = 0.1                       # trails never bridge a missing frame
EVENT_LINE_S = 1.0 * SPEED              # recording s: event line stays ~1 s on screen
FADE_S = 0.3                            # output s
STRETCH_PCT = (0.5, 99.5)               # footage grey levels mapped to black / white
STRETCH_SAMPLE = 20                     # every Nth cached frame sets the stretch
SAMPLE_RATE = 30000

# rat615's units fire only from 377 s to ~1320 s (09:50-10:05 local); after that the
# population is silent (<40 spikes/min, mostly 0) up to stray spikes at 4003 s. The standard
# filter measures presence over the cell's first spike + duration_seconds (3651 s), so all
# 269 clusters fail it. Decision (2026-12-15, Misha): apply the same thresholds over the span
# it actually recorded; the other rats keep the standard filter. Recorded in summary.json.
QUALITY_SPAN_OVERRIDE = {"615": (377.0, 1320.0)}

# Four colours from the dataviz reference light palette (slots 1, 3, 4, 8), validated with
# the skill's validate_palette.py --mode light --pairs all: worst CVD dE 10.2, normal 21.8.
# Aqua and yellow are below 3:1 on white, so every marker carries a dark outline and an ID.
RAT_COLORS = dict(zip(IMPLANTED, ["#257de0", "#00b894", "#f2a600", "#ec4647"]))
OTHER_RING = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
MIN_PT = 13

OUT = results_dir("one_second")
CACHE = OUT / "cache"
FRAMES_DIR = CACHE / "frames"
SUMMARY = OUT / "summary.json"
FOOTER = (f"real data, {SPEED:g}× speed · APT tracking (pixels) · "
          "Kilosort 4 quality units · scored events")


# --------------------------------------------------------------------------
# pure helpers (tested in tests/test_one_second_video.py)
# --------------------------------------------------------------------------
def _rat(a: str) -> str:
    a = str(a).strip()
    return a if a.startswith("rat") else f"rat{a}"


def involvement_weight(initiator, victim, implanted: Sequence[str]) -> int:
    """0 if no implanted rat is involved, 1 if one is, 2 if both are."""
    imp = {_rat(a) for a in implanted}
    ok = [isinstance(v, str) and v.strip() not in ("", "nan") and _rat(v) in imp
          for v in (initiator, victim)]
    if ok[0] and ok[1] and _rat(initiator) != _rat(victim):
        return 2
    return int(any(ok))


def span_quality_units(spike_times: Sequence[np.ndarray], span: Tuple[float, float],
                       min_firing_rate: float, min_presence_ratio: float, max_cv_isi: float,
                       max_firing_rate: float = 100.0, time_bin_sec: float = 60.0) -> List[int]:
    """Indices of units passing the standard quality thresholds measured over ``span`` only.

    Same criteria as ``KilosortData.filter_cells_by_firing_patterns`` (rate, presence in
    ``time_bin_sec`` bins, CV of ISIs), computed on the spikes inside ``span`` with a common
    bin grid starting at ``span[0]``.
    """
    a, b = span
    dur = b - a
    edges = np.linspace(a, b, int(np.ceil(dur / time_bin_sec)) + 1)
    keep = []
    for i, st in enumerate(spike_times):
        st = np.asarray(st, float)
        s = st[(st >= a) & (st < b)]
        if s.size < 2:
            continue
        fr = s.size / dur
        pr = float((np.histogram(s, edges)[0] > 0).mean())
        isi = np.diff(s)
        cv = isi.std() / isi.mean() if isi.mean() > 0 else np.inf
        if min_firing_rate <= fr <= max_firing_rate and pr >= min_presence_ratio and cv <= max_cv_isi:
            keep.append(i)
    return keep


def window_counts(sorted_t: np.ndarray, starts: np.ndarray, win: float) -> np.ndarray:
    """How many of ``sorted_t`` fall in ``[s, s + win)`` for each start."""
    sorted_t = np.asarray(sorted_t, float)
    return (np.searchsorted(sorted_t, starts + win, side="left")
            - np.searchsorted(sorted_t, starts, side="left"))


def presence(track_t: np.ndarray, frame_t: np.ndarray, tol: float = VIS_TOL_S) -> np.ndarray:
    """Per source frame: does the track have a row for that exact frame?"""
    _, ok = av.nearest_index(np.asarray(track_t, float), np.asarray(frame_t, float), tol)
    return ok if len(track_t) else np.zeros(len(frame_t), bool)


def score_windows(starts: np.ndarray, win: float, ev_t: np.ndarray, ev_w: np.ndarray,
                  spikes_by_rat: Dict[str, Sequence[np.ndarray]],
                  track_t_by_rat: Dict[str, np.ndarray], frame_t: np.ndarray,
                  fs: float, min_units: int = MIN_UNITS, frac: float = TRACK_FRAC,
                  min_cover: float = MIN_FRAME_COVER) -> pd.DataFrame:
    """Score every window ``[s, s + win)``.

    ``event_score``: weighted count of event onsets in the window (``ev_w`` from
    :func:`involvement_weight`). ``n_tracked90``: rats present in >= ``frac`` of the
    window's source frames. ``units_<rat>``: quality units with >= 1 spike. A window is
    ``valid`` when every implanted rat has >= ``min_units`` firing units and the source
    frames cover >= ``min_cover`` of the window.
    """
    starts = np.asarray(starts, float)
    frame_t = np.sort(np.asarray(frame_t, float))
    order = np.argsort(ev_t)
    ev_t, ev_w = np.asarray(ev_t, float)[order], np.asarray(ev_w, float)[order]
    cw = np.r_[0.0, np.cumsum(ev_w)]
    lo = np.searchsorted(ev_t, starts, side="left")
    hi = np.searchsorted(ev_t, starts + win, side="left")
    df = pd.DataFrame({"start": starts, "event_score": cw[hi] - cw[lo],
                       "n_events": [int((ev_w[a:b] > 0).sum()) for a, b in zip(lo, hi)]})

    n_fr = window_counts(frame_t, starts, win)
    df["frame_cover"] = n_fr / (win * fs)
    fl = np.searchsorted(frame_t, starts, side="left")
    fh = np.searchsorted(frame_t, starts + win, side="left")
    n90 = np.zeros(starts.size, int)
    for rat, tt in track_t_by_rat.items():
        c = np.r_[0, np.cumsum(presence(tt, frame_t))]
        f = np.where(n_fr > 0, (c[fh] - c[fl]) / np.maximum(n_fr, 1), 0.0)
        df[f"track_{rat}"] = f
        n90 += f >= frac
    df["n_tracked90"] = n90

    total = np.zeros(starts.size, int)
    valid = df["frame_cover"].to_numpy() >= min_cover
    for rat, units in spikes_by_rat.items():
        firing = np.zeros(starts.size, int)
        for st in units:
            k = window_counts(st, starts, win)
            firing += k > 0
            total += k
        df[f"units_{rat}"] = firing
        valid &= firing >= min_units
    df["spikes_total"] = total
    df["valid"] = valid
    return df


def pick_top(df: pd.DataFrame, k: int, win: float) -> pd.DataFrame:
    """Top ``k`` valid windows by (event_score, n_tracked90, spikes_total), non-overlapping."""
    d = df[df["valid"]].sort_values(["event_score", "n_tracked90", "spikes_total", "start"],
                                    ascending=[False, False, False, True])
    picked: List[int] = []
    starts: List[float] = []
    for i, s in zip(d.index, d["start"]):
        if all(abs(s - p) >= win for p in starts):
            picked.append(i)
            starts.append(s)
            if len(picked) == k:
                break
    return df.loc[picked]


def match_frames(unix_s: np.ndarray, chunk_ts: Sequence[np.ndarray],
                 tol: float = FRAME_TOL_S) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(chunk, frame, |dt|)`` of the nearest source frame; raises if any is beyond ``tol``."""
    unix_s = np.asarray(unix_s, float)
    ci, fi = av.map_times_to_frames(unix_s, chunk_ts, max_dt=tol)
    if (ci < 0).any():
        bad = np.flatnonzero(ci < 0)
        raise ValueError(f"{bad.size} output frames have no source frame within {tol * 1e3:g} ms "
                         f"(first at output frame {bad[0]})")
    dt = np.abs(np.array([chunk_ts[c][f] for c, f in zip(ci, fi)]) - unix_s)
    if dt.max() > tol:
        raise ValueError(f"max |dt| {dt.max() * 1e3:.1f} ms > {tol * 1e3:g} ms")
    return ci, fi, dt


def visible_at(track_t: np.ndarray, src_t: np.ndarray,
               tol: float = VIS_TOL_S) -> Tuple[np.ndarray, np.ndarray]:
    """Track row for each source frame, and whether it exists. No row -> not drawn."""
    track_t = np.asarray(track_t, float)
    src_t = np.atleast_1d(np.asarray(src_t, float))
    if track_t.size == 0:
        return np.zeros(src_t.size, int), np.zeros(src_t.size, bool)
    return av.nearest_index(track_t, src_t, tol)


def raster_ticks(units: Sequence[np.ndarray], t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(x, row)`` of every spike in ``[t0, t1)``: x in s from t0, row = unit position.

    Sorted by x, so the spikes left of a cursor are the first ``searchsorted(x, cursor)``.
    """
    xs, rows = [], []
    for r, st in enumerate(units):
        st = np.asarray(st, float)
        s = st[(st >= t0) & (st < t1)] - t0
        xs.append(s)
        rows.append(np.full(s.size, r, int))
    x = np.concatenate(xs) if xs else np.zeros(0)
    row = np.concatenate(rows) if rows else np.zeros(0, int)
    o = np.argsort(x, kind="stable")
    return x[o], row[o]


def scroll_split(t_sorted: np.ndarray, now: float, half: float) -> Tuple[int, int, int]:
    """Indices ``a <= m <= b`` into sorted spike times: ``[a, m)`` is the past half
    ``[now - half, now]`` (coloured), ``[m, b)`` the coming half ``(now, now + half)`` (grey)."""
    t_sorted = np.asarray(t_sorted, float)
    return (int(np.searchsorted(t_sorted, now - half, side="left")),
            int(np.searchsorted(t_sorted, now, side="right")),
            int(np.searchsorted(t_sorted, now + half, side="left")))


_CORNERS = [(1, -1, "left", "bottom"), (-1, -1, "right", "bottom"),
            (1, 1, "left", "top"), (-1, 1, "right", "top")]


def place_labels(anchors: Sequence[Tuple[float, float]], offsets: Sequence[float],
                 obstacles: Sequence[Tuple[float, float]], text_w: float = 140.0):
    """Greedy label placement: per anchor, the corner farthest from obstacles and placed labels.

    Returns ``(x, y, ha, va)`` per anchor (image coordinates, y down). A label's centre is
    taken as its corner point pushed ``text_w / 2`` further out horizontally.
    """
    placed: List[Tuple[float, float]] = []
    obs = [tuple(o) for o in obstacles]
    out = []
    for (x, y), off in zip(anchors, offsets):
        best = None
        for sx, sy, ha, va in _CORNERS:
            px, py = x + sx * off, y + sy * off
            cx, cy = px + sx * text_w / 2, py + sy * 20
            pts = [p for p in obs if p != (x, y)] + placed
            d = min((np.hypot(cx - a, cy - b) for a, b in pts), default=np.inf)
            if best is None or d > best[0] + 1e-6:
                best = (d, (px, py, ha, va), (cx, cy))
        out.append(best[1])
        placed.append(best[2])
    return out


def stretch_limits(grey_frames, pct=STRETCH_PCT) -> tuple[float, float]:
    """Grey levels at the two percentiles, pooled over the sampled frames."""
    v = np.concatenate([np.asarray(g).ravel() for g in grey_frames])
    lo, hi = np.percentile(v, pct)
    if hi <= lo:
        raise ValueError(f"degenerate stretch [{lo}, {hi}]")
    return float(lo), float(hi)


def contrast_stretch(rgb: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear map [lo, hi] -> [0, 255], clipped. Same map for every frame."""
    out = (rgb.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def loop_alpha(k: int, n: int = N_FRAMES, fps: int = FPS, fade_s: float = FADE_S) -> float:
    """Fade in over the first ``fade_s`` and out over the last ``fade_s`` (cursor, trails)."""
    m = max(1, int(round(fade_s * fps)))
    return float(np.clip(min((k + 1) / m, (n - k) / m), 0.0, 1.0))


# --------------------------------------------------------------------------
# loading (reads the share)
# --------------------------------------------------------------------------
def _local(unix_s: float, fmt: str = "%H:%M:%S") -> str:
    ts = pd.Timestamp(float(unix_s), unit="s", tz="UTC").tz_convert(av.TZ)
    s = ts.strftime(fmt)
    if fmt.endswith("%S"):
        s += f".{int(ts.microsecond // 100000)}"
    return s


def _git_state() -> Dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None
    rel = Path(__file__).resolve().relative_to(REPO).as_posix()
    st = run("status", "--porcelain", "--", rel)
    return {"head": run("rev-parse", "HEAD"), "script": rel,
            "script_uncommitted": bool(st) if st is not None else None}


def _update_summary(key: str, value) -> None:
    S = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    S[key] = value
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(S, indent=2, default=lambda o: o.item()
                                  if hasattr(o, "item") else str(o)))


def load_all(t_lo: Optional[float] = None, t_hi: Optional[float] = None,
             pre: float = 0.0) -> Dict:
    """Holdout check, then the four rats' quality units, sync, events and APT tracking.

    Tracking is loaded for APT chunks overlapping ``[t_lo - pre, t_hi]`` (default: the
    intersection of the four quality windows), all of which must use the real ``_ts.npy``.
    """
    from analysis.event_decoding.decode_opponent_identity import DEFAULT_QUALITY_THRESHOLDS
    from database.lab_notebook import LabNotebook
    from gui import explore_cache as xc
    from ingestion._conventions import normalize_object_name
    from ingestion.data_paths import get_tracking_files_by_date, load_config
    from ingestion.multi_animal_session import MultiAnimalSession
    from video.behavioral_events import load_behavioral_events
    from video.tracking_import import (detect_tracking_format, is_apt_format,
                                       load_apt_frame_timestamps, load_tracking_data,
                                       read_tracking_header, resolve_tracking_on_ephys_clock)

    nb = LabNotebook()
    for a in IMPLANTED:
        nb.assert_not_held_out(SESSION, a, multi_animal=True)
    print(f"holdout check passed for {', '.join(_rat(a) for a in IMPLANTED)} on {SESSION}",
          flush=True)

    mas = MultiAnimalSession(SESSION, IMPLANTED)
    sync = mas.sync
    thr = dict(DEFAULT_QUALITY_THRESHOLDS)
    rats: Dict[str, Dict] = {}
    for a in IMPLANTED:
        ks = mas.get_ks(a)
        if a in QUALITY_SPAN_OVERRIDE:
            span = QUALITY_SPAN_OVERRIDE[a]
            n_std = len(ks.get_filtered_cells_spike_times(**thr)[0])
            idx = span_quality_units(ks.spike_times_by_cell, span, **thr)
            cids = [ks.ks_ids[i] for i in idx]
            spikes = [np.asarray(ks.spike_times_by_cell[i], float) for i in idx]
            spikes = [s[(s >= span[0]) & (s < span[1])] for s in spikes]
            qlo, qhi = span
            quality = (f"standard thresholds measured over [{span[0]:g}, {span[1]:g}] s only "
                       f"(the span this rat recorded); standard filter passes {n_std} of "
                       f"{len(ks.ks_ids)}")
        else:
            cids, spikes = ks.get_filtered_cells_spike_times(**thr)
            n_xc = len(xc.quality_indices(ks))
            if len(cids) != n_xc:
                raise SystemExit(f"rat{a}: {len(cids)} units under DEFAULT_QUALITY_THRESHOLDS "
                                 f"but {n_xc} under explore_cache.quality_indices")
            qlo, qhi = ((float(v) for v in ks.quality_ephys_window(**thr)) if cids else (0, 0))
            quality = "standard filter (DEFAULT_QUALITY_THRESHOLDS)"
        if not cids:
            raise SystemExit(f"rat{a}: 0 of {len(ks.ks_ids)} clusters pass the quality filter "
                             f"{thr}; no quality window exists")
        cm = getattr(ks, "channel_map", None)
        if cm is None:                           # cached pkls may lack it; read the KS output
            f_cm = Path(mas.dsm_by_animal[a].get_kilosort_path()) / "channel_map.npy"
            cm = np.load(f_cm) if f_cm.exists() else None
        rats[a] = {"cluster_ids": list(cids), "quality": quality,
                   "spikes": [np.sort(np.asarray(s, float)) for s in spikes],
                   "window": (float(qlo), float(qhi)),
                   "n_channels": int(np.asarray(cm).size) if cm is not None else None,
                   "ks_path": str(mas.dsm_by_animal[a].get_kilosort_path())}
        print(f"  rat{a}: {len(cids)} quality units, quality window [{qlo:.1f}, {qhi:.1f}] s; "
              f"{quality}", flush=True)
    lo = max(r["window"][0] for r in rats.values())
    hi = min(r["window"][1] for r in rats.values())
    print(f"common quality window [{lo:.1f}, {hi:.1f}] s ({hi - lo:.0f} s)", flush=True)
    t_lo = lo if t_lo is None else t_lo
    t_hi = hi if t_hi is None else t_hi

    # ---- scored events (canonical file only) ---------------------------------------------
    dsm = mas.dsm_by_animal[IMPLANTED[-1]]
    files = dsm.get_behavioral_event_files()
    if len(files) != 1 or Path(files[0]).name != EVENT_FILE_NAME:
        raise SystemExit(f"expected exactly one {EVENT_FILE_NAME}, got {files}")
    ev = load_behavioral_events(files, session_id=dsm.session_id)
    n_rows = int(len(ev.events_data))
    if n_rows != EXPECTED_EVENT_ROWS:
        print(f"!!! WARNING: event file has {n_rows} rows, expected {EXPECTED_EVENT_ROWS} "
              "(HZ-DATA-007)", flush=True)
    ev.synchronize_with_ephys(sync, create_new_columns=True)
    names = type(ev).BEHAVIOR_TYPES
    edf = ev.events_data.copy()

    # ---- FERAL reciprocal (automatic) ----------------------------------------------------
    fdf = None
    if FERAL_CSV.exists():
        from ingestion.feral_import import load_feral_events
        fe = load_feral_events(FERAL_CSV, date=DATE, min_support="reciprocal")
        fe.synchronize_with_ephys(sync, create_new_columns=True)
        fdf = fe.events_data.copy()
        print(f"FERAL reciprocal events on {DATE}: {len(fdf)}", flush=True)
    else:
        print(f"no FERAL output at {FERAL_CSV}; skipped", flush=True)

    # ---- APT tracking --------------------------------------------------------------------
    cfg = load_config()
    tracks: Dict[str, List[pd.DataFrame]] = {}
    chunks = []                                  # (movie, avi, unix_s, ephys_s, path)
    for p in get_tracking_files_by_date(DATE):
        p = Path(p)
        if p.suffix.lower() != ".csv" or not is_apt_format(detect_tracking_format(read_tracking_header(p))):
            continue
        span = xc._apt_chunk_epoch_span(p)
        if span is not None:
            a_, b_ = sync.convert_behavior_to_ephys(np.array(span, float))
            if b_ < t_lo - pre - 60 or a_ > t_hi + 60:
                continue
        td = load_tracking_data(p)
        if td.timestamp_source != "apt_ts_npy":
            raise SystemExit(f"{p}: frame clock is {td.timestamp_source!r}, not the video's own "
                             "_ts.npy; video frames could not be matched exactly")
        objs = sorted(td.get_object_names())
        res = resolve_tracking_on_ephys_clock(td, sync, objs, pixels_per_cm=None,
                                              t_start_ephys=t_lo - pre, t_end_ephys=t_hi)
        for n, d in res.items():
            if len(d):
                tracks.setdefault(normalize_object_name(n), []).append(d[["t", "x", "y"]])
        ts, _src = load_apt_frame_timestamps(p)
        unix = np.asarray(ts, float) / 1e9
        movie = p.parent.name
        avi = Path(cfg["video"]) / "social_videos4APT" / f"{movie}.avi"
        if not avi.exists():
            raise SystemExit(f"no video for {movie}: {avi}")
        eph = np.asarray(sync.convert_behavior_to_ephys(unix), float)
        chunks.append((movie, avi, unix, eph, p))
        print(f"  tracking {movie}: {len(objs)} rats, frames [{eph[0]:.1f}, {eph[-1]:.1f}] s",
              flush=True)
    if not chunks:
        raise SystemExit("no APT tracking with a real _ts.npy overlaps the window")
    chunks.sort(key=lambda c: c[2][0])
    trk = {}
    for n, parts in tracks.items():
        d = pd.concat(parts, ignore_index=True).sort_values("t").drop_duplicates("t")
        trk[n] = {k: d[k].to_numpy(np.float64 if k == "t" else np.float32) for k in ("t", "x", "y")}
    roster = sorted(normalize_object_name(v) for v in cfg.get("apt_tracklet_names", {}).values())
    return {"sync": sync, "rats": rats, "common": (lo, hi), "events": edf, "names": names,
            "event_file": str(files[0]), "n_event_rows": n_rows, "feral": fdf,
            "tracks": trk, "chunks": chunks, "roster": roster, "thr": thr}


def _event_rows(edf: pd.DataFrame, names: Dict[str, str], t0: float, t1: float,
                overlap: bool = True) -> pd.DataFrame:
    on = edf["ts_start_ephys"].to_numpy(float)
    off = edf["ts_end_ephys"].to_numpy(float) if "ts_end_ephys" in edf else on
    off = np.where(np.isfinite(off), off, on)
    m = (on < t1) & (off >= t0) if overlap else (on >= t0) & (on < t1)
    d = edf[m]
    out = pd.DataFrame({
        "type": d["type"].astype(str).to_numpy(),
        "name": [names.get(t, t) for t in d["type"].astype(str)],
        "initiator": d["initiator"].astype(str).to_numpy(),
        "victim": d["victim"].astype(str).to_numpy(),
        "t_on": on[m], "t_off": off[m]})
    return out.sort_values("t_on").reset_index(drop=True)


# --------------------------------------------------------------------------
# stage 1: scan
# --------------------------------------------------------------------------
def scan(win: float = WIN_S, step: float = STEP_S, k: int = TOP_K) -> pd.DataFrame:
    L = load_all()
    lo, hi = L["common"]
    frame_t = np.sort(np.concatenate([c[3] for c in L["chunks"]]))
    fs = 1.0 / float(np.median(np.diff(L["chunks"][0][2])))
    f_lo, f_hi = max(lo, frame_t[0]), min(hi, frame_t[-1])
    starts = np.arange(np.ceil(f_lo), f_hi - win + 1e-9, step)
    print(f"scanning {starts.size} windows of {win:g} s in [{f_lo:.1f}, {f_hi:.1f}] s "
          f"(source {fs:.2f} Hz)", flush=True)

    edf = L["events"]
    on = edf["ts_start_ephys"].to_numpy(float)
    w = np.array([involvement_weight(i, v, IMPLANTED)
                  for i, v in zip(edf["initiator"], edf["victim"])], float)
    keep = np.isfinite(on) & (w > 0)
    spikes = {_rat(a): r["spikes"] for a, r in L["rats"].items()}
    df = score_windows(starts, win, on[keep], w[keep], spikes, {n: d["t"] for n, d in L["tracks"].items()},
                       frame_t, fs)
    top = pick_top(df, k, win)
    sync = L["sync"]
    rows = []
    print(f"\n{int(df['valid'].sum())} of {len(df)} windows valid "
          f"(every implanted rat >= {MIN_UNITS} units firing, frames cover >= {MIN_FRAME_COVER:.0%})")
    print(f"top {len(top)} non-overlapping, ranked by (event score, rats tracked >= 90 %, spikes):\n")
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        t0 = float(r["start"])
        unix0 = float(sync.convert_ephys_to_behavior(np.array([t0]))[0])
        ev = _event_rows(edf, L["names"], t0, t0 + win, overlap=False)
        tracked_any = [n for n in sorted(L["tracks"]) if r.get(f"track_{n}", 0) > 0]
        tracked90 = [n for n in sorted(L["tracks"]) if r.get(f"track_{n}", 0) >= TRACK_FRAC]
        units = {_rat(a): int(r[f"units_{_rat(a)}"]) for a in IMPLANTED}
        print(f"#{rank}  t0 = {t0:.1f} s  ({_local(unix0)} local)   event score {r['event_score']:g}, "
              f"{len(tracked90)} rats tracked >= 90 %, {int(r['spikes_total'])} spikes")
        for _, e in ev.iterrows():
            print(f"      {e['t_on'] - t0:5.1f} s  {e['type']:>3} ({e['name']})  "
                  f"{e['initiator']} -> {e['victim']}")
        print(f"      tracked >= 90 %: {', '.join(tracked90)}")
        print(f"      tracked >= 1 frame: {len(tracked_any)} rats")
        print(f"      units firing: {units}\n", flush=True)
        rows.append({"rank": rank, "t0": t0, "local_start": _local(unix0),
                     "event_score": float(r["event_score"]), "n_events": int(r["n_events"]),
                     "events": "; ".join(f"{e['type']} {e['initiator']}->{e['victim']} "
                                         f"@{e['t_on'] - t0:.1f}s" for _, e in ev.iterrows()),
                     "n_tracked90": int(r["n_tracked90"]), "tracked90": " ".join(tracked90),
                     "n_tracked_any": len(tracked_any), "spikes_total": int(r["spikes_total"]),
                     **{f"units_{k_}": v for k_, v in units.items()}})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "scan_candidates.csv", index=False)
    df.to_csv(OUT / "scan_all_windows.csv", index=False)
    _update_summary("scan", {"n_windows": int(len(df)), "n_valid": int(df["valid"].sum()),
                             "common_quality_window": [lo, hi], "win_s": win, "step_s": step,
                             "ranking": "event_score, n_tracked90, spikes_total (desc)",
                             "candidates": rows})
    print(f"wrote {OUT / 'scan_candidates.csv'}\nSTOP: pick a candidate and run "
          f"--stage prepare --t-start <t0>", flush=True)
    return out


# --------------------------------------------------------------------------
# stage 2: prepare
# --------------------------------------------------------------------------
def _cache_path(t0: float) -> Path:
    return CACHE / f"one_second_{t0:.1f}_{SPEED:g}x.pkl"


def _sort_units(units: Sequence[np.ndarray], tc: float, lo: float, hi: float) -> Tuple[np.ndarray, str]:
    """Rastermap order on 0.25-s rates over 5 min centred on the window; PC1 fallback."""
    a = max(lo, tc - SORT_SPAN_S / 2)
    b = min(hi, tc + SORT_SPAN_S / 2)
    edges = np.arange(a, b + SORT_BIN_S / 2, SORT_BIN_S)
    fr = np.stack([np.histogram(st, edges)[0] / SORT_BIN_S for st in units]).astype(np.float64)
    span = f"{SORT_BIN_S:g}-s bins over [{a:.1f}, {b:.1f}] s"
    try:
        _, isort = av._fit_rastermap(fr)
        isort = np.asarray(isort, int)
        if sorted(isort.tolist()) != list(range(len(units))):
            raise ValueError("rastermap isort is not a permutation")
        return isort, f"rastermap (as gui.explore_cache.fit_rastermap), {span}"
    except Exception as e:                       # noqa: BLE001
        print(f"  rastermap failed ({e!r}); sorting by PC1 loading", flush=True)
    z = fr - fr.mean(axis=1, keepdims=True)
    sd = z.std(axis=1, keepdims=True)
    z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 0)
    u, _, _ = np.linalg.svd(z, full_matrices=False)
    return np.argsort(u[:, 0], kind="stable"), f"PC1 loading of z-scored rates, {span}"


def prepare(t0: float) -> Path:
    t1 = t0 + WIN_S
    L = load_all(t_lo=t0, t_hi=t1, pre=PRE_TRACK_S)
    sync = L["sync"]
    s0, s1 = t0 - RASTER_HALF_S, t1 + RASTER_HALF_S          # spikes the scrolling raster shows
    for a, r in L["rats"].items():
        if not (r["window"][0] <= s0 and s1 <= r["window"][1]):
            raise SystemExit(f"rat{a}: raster span [{s0}, {s1}] leaves its quality window "
                             f"{r['window']}")

    # ---- frames -------------------------------------------------------------------------
    T = t0 + np.arange(N_FRAMES) * SPEED / FPS
    unix = np.asarray(sync.convert_ephys_to_behavior(T), float)
    chunks = L["chunks"]
    ci, fi, dt = match_frames(unix, [c[2] for c in chunks], FRAME_TOL_S)
    src_unix = np.array([chunks[c][2][f] for c, f in zip(ci, fi)])
    src_t = np.array([chunks[c][3][f] for c, f in zip(ci, fi)])
    jobs, jpgs = [], []
    for c, f in zip(ci, fi):
        movie, avi = chunks[c][0], chunks[c][1]
        out = FRAMES_DIR / movie / f"{int(f):06d}.jpg"
        jobs.append((avi, int(f), out))
        jpgs.append(str(out))
    av._extract_frames(jobs)
    missing = [j for j in jpgs if not Path(j).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames could not be read (first {missing[0]})")
    fs = 1.0 / float(np.median(np.diff(chunks[0][2])))
    all_ft = np.concatenate([c[3] for c in chunks])
    n_src = int(((all_ft >= t0) & (all_ft < t1)).sum())
    movies = sorted({chunks[c][0] for c in ci})
    print(f"{N_FRAMES} output frames from {len(set(zip(ci, fi)))} source frames in "
          f"{movies}; max |dt| {dt.max() * 1e3:.1f} ms", flush=True)

    # ---- tracks (no fill) ---------------------------------------------------------------
    tracks = {}
    for n, d in L["tracks"].items():
        m = (d["t"] >= t0 - PRE_TRACK_S) & (d["t"] <= t1)
        if m.any():
            tracks[n] = {k: v[m] for k, v in d.items()}
    win_ft = np.sort(all_ft[(all_ft >= t0) & (all_ft < t1)])
    track_frac = {n: float(presence(d["t"], win_ft).mean()) for n, d in tracks.items()}
    track_frac = {n: f for n, f in sorted(track_frac.items()) if f > 0}

    # ---- spikes, sorted ------------------------------------------------------------------
    spikes, sort_method, n_spk = {}, {}, {}
    for a, r in L["rats"].items():
        lo, hi = r["window"]
        isort, meth = _sort_units(r["spikes"], (t0 + t1) / 2, lo, hi)
        units = [r["spikes"][i] for i in isort]
        spikes[_rat(a)] = [st[(st >= s0) & (st < s1)] for st in units]
        sort_method[_rat(a)] = meth
        inwin = [st[(st >= t0) & (st < t1)] for st in units]
        n_spk[_rat(a)] = int(sum(s.size for s in inwin))
        print(f"  rat{a}: {len(units)} units, {n_spk[_rat(a)]} spikes in [t0, t1), "
              f"{sum(s.size > 0 for s in inwin)} firing; sort: {meth}", flush=True)

    # ---- events --------------------------------------------------------------------------
    scored = _event_rows(L["events"], L["names"], t0, t1)
    feral = None
    if L["feral"] is not None:
        feral = _event_rows(L["feral"], L["names"], t0, t1)
        feral["source"] = "automatic (FERAL, reciprocal)"
    print(f"scored events overlapping the window: {len(scored)}; FERAL reciprocal: "
          f"{0 if feral is None else len(feral)}", flush=True)

    meta = {
        "session": SESSION, "t0": t0, "t1": t1, "fps": FPS, "n_frames": N_FRAMES,
        "speed": SPEED, "raster_half_s": RASTER_HALF_S, "spike_span": [s0, s1],
        "local_start": _local(unix[0]), "local_end": _local(float(
            sync.convert_ephys_to_behavior(np.array([t1]))[0])),
        "movies": movies, "max_frame_dt_ms": float(dt.max() * 1e3),
        "source_rate_hz": fs, "n_source_frames": n_src,
        "event_file": L["event_file"], "n_event_rows": L["n_event_rows"],
        "implanted": [_rat(a) for a in IMPLANTED], "colors": {_rat(a): c for a, c in RAT_COLORS.items()},
        "n_units": {_rat(a): len(r["spikes"]) for a, r in L["rats"].items()},
        "n_channels": {_rat(a): r["n_channels"] for a, r in L["rats"].items()},
        "quality_windows": {_rat(a): list(r["window"]) for a, r in L["rats"].items()},
        "quality_method": {_rat(a): r["quality"] for a, r in L["rats"].items()},
        "n_spikes": n_spk, "sort_method": sort_method, "roster": L["roster"],
        "rats_in_loaded_tracking": sorted(L["tracks"]), "track_frac": track_frac,
        "quality_thresholds": L["thr"],
    }
    prep = {"meta": meta,
            "frames": {"T": T, "unix": unix, "src_unix": src_unix, "src_t": src_t, "dt": dt,
                       "chunk": ci, "frame": fi, "jpg": jpgs},
            "tracks": tracks, "spikes": spikes, "scored": scored, "feral": feral}
    path = _cache_path(t0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(prep, fh)
    tmp.replace(path)
    print(f"wrote {path}", flush=True)
    _write_summary(prep)
    return path


def _write_summary(P: Dict) -> None:
    M = P["meta"]
    tf = M["track_frac"]
    sc, fe = P["scored"], P["feral"]
    in_win = sc[(sc["t_on"] >= M["t0"]) & (sc["t_on"] < M["t1"])]
    _update_summary("window", {
        "window": {"t0_ephys_s": M["t0"], "t1_ephys_s": M["t1"], "local_start": M["local_start"],
                   "local_end": M["local_end"], "timezone": av.TZ, "movies": M["movies"],
                   "max_frame_abs_dt_ms": M["max_frame_dt_ms"]},
        "rats": {"in_arena_that_day_apt_tracklet_names": M["roster"],
                 "n_in_arena_that_day": len(M["roster"]),
                 "in_loaded_tracking": M["rats_in_loaded_tracking"],
                 "tracked_in_window_ge_1_frame": sorted(tf),
                 "n_tracked_in_window_ge_1_frame": len(tf),
                 "tracked_in_window_ge_90pct": sorted(n for n, f in tf.items() if f >= TRACK_FRAC),
                 "n_tracked_in_window_ge_90pct": sum(f >= TRACK_FRAC for f in tf.values()),
                 "tracked_fraction": tf, "implanted": M["implanted"],
                 "n_implanted": len(M["implanted"])},
        "neurons": {"quality_units": M["n_units"], "quality_units_total": sum(M["n_units"].values()),
                    "spikes_in_window": M["n_spikes"],
                    "spikes_in_window_total": sum(M["n_spikes"].values()),
                    "quality_thresholds": M["quality_thresholds"],
                    "quality_method": M["quality_method"],
                    "quality_windows": M["quality_windows"]},
        "video": {"source_rate_hz": round(M["source_rate_hz"], 3),
                  "n_source_frames_in_window": M["n_source_frames"], "output_fps": FPS,
                  "n_output_frames": N_FRAMES, "duration_s": N_FRAMES / FPS,
                  "speed": M["speed"], "recording_span_s": M["t1"] - M["t0"],
                  "raster_shows_now_plus_minus_s": M["raster_half_s"],
                  "raster_spike_span_ephys_s": M["spike_span"]},
        "ephys": {"samples_per_s_per_channel": SAMPLE_RATE,
                  "channels_per_probe_kilosort_channel_map": M["n_channels"]},
        "events": {"scored_onsets_in_window_by_type": in_win["type"].value_counts().to_dict(),
                   "scored_overlapping_window": [
                       {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                       for r in sc.to_dict("records")],
                   "feral_reciprocal_overlapping_by_type":
                       None if fe is None else fe["type"].value_counts().to_dict(),
                   "feral_reciprocal_overlapping_n": None if fe is None else int(len(fe))},
        "provenance": {"event_file": Path(M["event_file"]).name, "event_file_path": M["event_file"],
                       "event_file_rows": M["n_event_rows"], "unit_sort": M["sort_method"],
                       "feral_file": str(FERAL_CSV) if fe is not None else None,
                       "colors": M["colors"], **_git_state()},
    })
    print(f"updated {SUMMARY}", flush=True)


# --------------------------------------------------------------------------
# stage 3: render
# --------------------------------------------------------------------------
def _ffmpeg() -> Optional[str]:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render(prep_path: Path, out: Path, preview: Optional[List[int]] = None) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection

    with open(prep_path, "rb") as fh:
        P = pickle.load(fh)
    M, FR, TR, SP = P["meta"], P["frames"], P["tracks"], P["spikes"]
    t0, t1 = M["t0"], M["t1"]
    c = av.THEMES["light"]
    imp = M["implanted"]
    col = M["colors"]

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": MIN_PT,
                         "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    W, H = av.W_PX, av.H_PX
    fig = plt.figure(figsize=(W / av.DPI, H / av.DPI), dpi=av.DPI, facecolor="white")
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]

    # ---- arena (left 58 %) ------------------------------------------------------------
    aw = 0.575
    ah = aw * W / H * av.ARENA_H / av.ARENA_W
    ay = 0.47 - ah / 2
    ax = fig.add_axes([0.012, ay, aw, ah])
    ax.set_xlim(0, av.ARENA_W)
    ax.set_ylim(av.ARENA_H, 0)
    ax.set_axis_off()
    blank = np.full((8, 8, 3), 255, np.uint8)
    im = ax.imshow(blank, extent=[0, av.ARENA_W, av.ARENA_H, 0], interpolation="bilinear", zorder=0)

    # legend: badge + label, and the four colours as the raster titles repeat them
    lg_y = ay - 0.045
    fig.text(0.012, lg_y, "●", fontsize=20, color=INK, va="center")
    fig.text(0.030, lg_y, "rat with electrophysiology", fontsize=18, color=INK, va="center")
    fig.text(0.200, lg_y, "○", fontsize=20, color=OTHER_RING, va="center")
    fig.text(0.218, lg_y, "other tracked rat", fontsize=18, color=INK2, va="center")

    others = [n for n in sorted(TR) if n not in imp]
    # other rats: small empty grey circle; implanted rats: small filled circle in their colour.
    # No ID numbers on the markers: the colour identifies the implanted rat (raster titles).
    oth_sc = ax.scatter([], [], s=24, facecolors="none", edgecolors=OTHER_RING, linewidths=1.3,
                        zorder=3, path_effects=[patheffects.withStroke(linewidth=2.4,
                                                                       foreground="white")])
    imp_ring, imp_trail = {}, {}
    for n in imp:
        imp_trail[n] = LineCollection([], linewidths=1.8, colors=[col[n]], capstyle="round",
                                      zorder=4)
        ax.add_collection(imp_trail[n])
        imp_ring[n] = ax.scatter([], [], s=38, c=col[n], edgecolors=INK, linewidths=0.9,
                                 zorder=5)
    ev_line = LineCollection([], linewidths=3.0, colors=[INK], zorder=6, linestyles="-")
    ax.add_collection(ev_line)
    ev_labs = [ax.text(0, 0, "", fontsize=16, fontweight="bold", color=INK, ha="center",
                       va="bottom", zorder=8, path_effects=halo, visible=False)
               for _ in range(6)]

    # ---- rasters (right 42 %) -----------------------------------------------------------
    rx0, rx1 = 0.632, 0.985
    top, bot, gap = 0.955, 0.105, 0.045
    ph = (top - bot - gap * (len(imp) - 1)) / len(imp)
    scored = P["scored"]
    panels = {}
    for i, n in enumerate(imp):
        y0 = top - (i + 1) * ph - i * gap
        axr = fig.add_axes([rx0, y0, rx1 - rx0, ph])
        units = SP[n]
        nu = len(units)
        s0, s1 = M["spike_span"]
        x, row = raster_ticks(units, s0, s1)
        tabs = x + s0                            # absolute spike times, sorted
        lw = 0.9
        grey = LineCollection([], linewidths=lw, colors=["#c9c9c9"], zorder=2)
        colr = LineCollection([], linewidths=lw, colors=[col[n]], zorder=3)
        axr.add_collection(grey)
        axr.add_collection(colr)
        axr.axvline(0, color=INK, lw=2.0, zorder=5)     # "now", stationary
        axr.set_xlim(-RASTER_HALF_S, RASTER_HALF_S)
        axr.set_ylim(nu, 0)
        axr.set_yticks([])
        for s in ("top", "right", "left"):
            axr.spines[s].set_visible(False)
        axr.spines["bottom"].set_color("#c2c2c2")
        if i < len(imp) - 1:
            axr.set_xticks([])
        else:
            h = RASTER_HALF_S
            axr.set_xticks([-h, -h / 2, 0, h / 2, h])
            axr.set_xticklabels([f"−{h:g} s", f"−{h / 2:g}", "now", f"+{h / 2:g}", f"+{h:g} s"],
                                fontsize=MIN_PT + 2)
            axr.set_xlabel("recording time", fontsize=MIN_PT + 2, labelpad=2)
            axr.text(1.0, -0.30, f"{SPEED:g}× speed", transform=axr.transAxes, ha="right",
                     va="top", fontsize=MIN_PT + 2, color=INK2)
        # title: colour chip + ink text (the colour carries identity, the text stays ink)
        fig.patches.append(plt.Rectangle((rx0, y0 + ph + 0.006), 0.012, 0.022, color=col[n],
                                         transform=fig.transFigure, figure=fig))
        fig.text(rx0 + 0.017, y0 + ph + 0.017, f"{n} · {M['n_units'][n]} neurons",
                 fontsize=18, fontweight="bold", color=INK, va="center")
        panels[n] = {"t": tabs, "row": row, "colr": colr, "grey": grey}

    fig.text(0.5, 0.018, FOOTER, fontsize=MIN_PT + 1, color=INK2, ha="center", va="center")

    # footage: one fixed linear stretch for the whole clip (no per-frame flicker), no wash
    lo, hi = stretch_limits([cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                             for f in sorted(set(FR["jpg"]))[::STRETCH_SAMPLE]])

    def frame_img(k: int) -> np.ndarray:
        im_ = cv2.imread(FR["jpg"][k])
        if im_ is None:
            raise SystemExit(f"missing cached frame {FR['jpg'][k]}")
        rgb = cv2.cvtColor(im_, cv2.COLOR_BGR2RGB)
        return contrast_stretch(rgb, lo, hi)

    last_jpg = [None]

    def draw(k: int) -> np.ndarray:
        st = float(FR["src_t"][k])
        T = float(FR["T"][k])
        fa = loop_alpha(k)
        if FR["jpg"][k] != last_jpg[0]:
            im.set_data(frame_img(k))
            last_jpg[0] = FR["jpg"][k]

        pos = {}
        for n, d in TR.items():
            j, ok = visible_at(d["t"], [st])
            if ok[0]:
                pos[n] = (float(d["x"][j[0]]), float(d["y"][j[0]]))
        # event lines: from onset for EVENT_LINE_S, only when both rats are in this frame
        segs, evs = [], []
        for _, e in scored.iterrows():
            dt_ = T - e["t_on"]
            if not (e["t_on"] >= t0 and 0 <= dt_ <= EVENT_LINE_S):
                continue
            a_, b_ = _rat(e["initiator"]), _rat(e["victim"])
            if a_ in pos and b_ in pos and len(evs) < len(ev_labs):
                segs.append([pos[a_], pos[b_]])
                mid = ((pos[a_][0] + pos[b_][0]) / 2, (pos[a_][1] + pos[b_][1]) / 2)
                evs.append((e["name"], mid, min(1.0, (EVENT_LINE_S - dt_) / (FADE_S * SPEED))))
        ev_line.set_segments(segs)

        # event labels only; each takes the corner farthest from the rats
        shown_oth = [n for n in others if n in pos]
        place = place_labels([m for _, m, _ in evs], [40.0] * len(evs), list(pos.values()))
        pi = iter(place)

        for n in imp:
            if n in pos:
                imp_ring[n].set_offsets([pos[n]])
            else:
                imp_ring[n].set_offsets(np.zeros((0, 2)))
            d = TR.get(n)
            if d is None:
                imp_trail[n].set_segments([])
                continue
            m = (d["t"] >= st - TRAIL_S) & (d["t"] <= st + VIS_TOL_S)
            seg, _ = av._segments(d["t"][m], d["x"][m], d["y"][m], TRAIL_GAP_S)
            imp_trail[n].set_segments(seg)
            imp_trail[n].set_alpha(0.85 * fa)
        for lab, (name, _, alpha) in zip(ev_labs, evs):
            x_, y_, ha, va = next(pi)
            lab.set_text(name)
            lab.set_position((x_, y_))
            lab.set_ha(ha)
            lab.set_va(va)
            lab.set_alpha(alpha)
            lab.set_visible(True)
        for lab in ev_labs[len(evs):]:
            lab.set_visible(False)
        xy = [pos[n] for n in shown_oth]
        oth_sc.set_offsets(np.array(xy) if xy else np.zeros((0, 2)))
        # rasters
        for n, p in panels.items():
            a_, m_, b_ = scroll_split(p["t"], T, RASTER_HALF_S)
            x = p["t"][a_:b_] - T
            r_ = p["row"][a_:b_]
            segs = np.stack([np.c_[x, r_ + 0.1], np.c_[x, r_ + 0.9]], axis=1)
            p["colr"].set_segments(segs[: m_ - a_])
            p["grey"].set_segments(segs[m_ - a_:])
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if preview:
            for k in preview:
                if not 0 <= k < N_FRAMES:
                    continue
                still = out.with_name(f"{out.stem}_frame{k:04d}.png")
                cv2.imwrite(str(still), cv2.cvtColor(draw(k), cv2.COLOR_RGB2BGR))
                print(f"  wrote {still}", flush=True)
            return
        exe = _ffmpeg()
        if exe is None:
            raise SystemExit("no ffmpeg (install imageio-ffmpeg or put ffmpeg on PATH)")
        poster_k = N_FRAMES // 2
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        print(f"{N_FRAMES} frames ({N_FRAMES / FPS:.1f} s) -> {out}", flush=True)
        for k in range(N_FRAMES):
            img = draw(k)
            proc.stdin.write(img.tobytes())
            if k == poster_k:
                cv2.imwrite(str(out.with_name(f"{out.stem}_poster.png")),
                            cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if k % 100 == 0:
                print(f"  frame {k}/{N_FRAMES}", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
        print(f"wrote {out}\nwrote {out.with_name(out.stem + '_poster.png')}", flush=True)
        _update_summary("render", {"mp4": str(out), "poster": str(out.with_name(out.stem + "_poster.png")),
                                   "poster_frame": poster_k, "width": W, "height": H, "fps": FPS,
                                   "n_frames": N_FRAMES, "codec": "libx264 crf 18 yuv420p faststart",
                                   "footage": {"wash": 0.0, "stretch_lo": lo, "stretch_hi": hi,
                                               "stretch_pct": list(STRETCH_PCT)},
                                   "panel_titles": {n: f"{n} · {M['n_units'][n]} neurons" for n in imp}})
    finally:
        plt.close(fig)


def _out_path(t0: float) -> Path:
    return OUT / f"one_second_ratcity_{t0:.1f}_{SPEED:g}x_contrast_nolabels_h264.mp4"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["scan", "prepare", "render", "all"], default="scan")
    p.add_argument("--t-start", type=float, default=None, help="window start (ephys s)")
    p.add_argument("--preview", default=None, metavar="I,J,...",
                   help="write PNG stills of these output frames and stop")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    if a.stage == "scan":
        scan()
        return 0
    if a.t_start is None:
        p.error("--t-start is required for prepare/render (run --stage scan first)")
    if a.stage in ("prepare", "all"):
        prepare(a.t_start)
    if a.stage in ("render", "all"):
        prep = _cache_path(a.t_start)
        if not prep.exists():
            raise SystemExit(f"no cache {prep}; run --stage prepare first")
        preview = [int(v) for v in a.preview.split(",")] if a.preview else None
        render(prep, a.out or _out_path(a.t_start), preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
