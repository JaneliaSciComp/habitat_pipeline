"""Sped-up arena video of one rat: real footage, its path, its encounters and its neurons.

One output frame every ``speed / fps`` recording seconds (200x at 30 fps: 6.67 s), over the
first ``--hours`` of the animal's recording, or over ``--wall HH:MM-HH:MM`` local time. Panels:

* **Arena** - the APT camera frame (``social_videos4APT/<movie>.avi``, the video APT tracked,
  so keypoints overlay without any transform), the focal rat's path coloured by time on
  viridis without its purple end (TIME_CMAP; purple vanishes on the dark frame),
  a brighter recent trail, a ring and heading line on
  the focal rat, every other rat with a short tail, and the focal rat's encounters: a dot at
  the focal rat's position at onset, coloured by partner, shaped by event type, popping in
  with a line flashed to the partner.
* **Rastermap** of the focal rat's quality units, fitted on this window only; the future is
  dimmed and a cursor sweeps; encounter ticks above; a viridis bar below ties raster time to
  path colour.
* **Population PCA** (3 PCs, z-scored, 2-s smoothed rates), slowly rotating, encounter dots.
* **Fingerprints** - per partner, the running mean response around encounter onset
  (-2..+4 s, baseline [-2, -1] s, SD units, units in rastermap order). Descriptive only.
* **Tallies** - encounters per partner so far, own group v other group.

Two stages. ``prepare`` reads the share (Kilosort, DIO sync, events, APT tracking, video
frames) and writes ``results/trajectory_exports/cache/``; ``render`` reads only that cache.
Positions stay in APT pixels (no calibration exists for the APT frame; CLAUDE.md).

    python -m analysis.trajectory_exports.export_arena_video --animal 631 --session 20251216_094334
    python -m analysis.trajectory_exports.export_arena_video --animal 631 --session 20251216_094334 \\
        --stage render --preview 0,300,700
"""
from __future__ import annotations

import argparse
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402

OUT = results_dir("trajectory_exports")
CACHE = OUT / "cache"
FRAME_CACHE = CACHE / "arena_frames"
TZ = "America/New_York"

W_PX, H_PX, DPI = 1920, 1080, 100
ARENA_W, ARENA_H = 4696, 2048          # social_videos4APT frame = APT pixel space
FRAME_W = 1200                          # cached video frames are downscaled to this width
FRAME_DARKEN = 0.6

TRACK_STRIDE = 4                        # 40 Hz APT -> 10 Hz for drawing
EVENT_SNAP_S = 1.0                      # an encounter is placed only if a frame lies this close
MAX_GAP_S = 2.0                         # no line across a tracking gap longer than this
TRAIL_S = 60.0                          # emphasised recent trail of the focal rat (recording s)
TAIL_S = 20.0                           # tail of every other rat (recording s)
POP_FRAMES = 15                         # encounter pop-in and flash length (output frames)

RASTER_BIN = 1.0                        # as gui.explore_cache.DEFAULT_RASTER_BIN
RASTER_MAX_COLS = 1200
PCA_BIN, PCA_SMOOTH_S = 0.5, 2.0
FP_PRE, FP_POST, FP_BIN = 2.0, 4.0, 0.25
FP_BASELINE = (-2.0, -1.0)              # project rule: [-2, -1] s, not [-1, 0]
FP_MIN_N = 5                            # fingerprint panels are faded below this many encounters
TIME_CMAP_START = 0.3                   # viridis from blue: its purple end is lost on the frame

# Reference dark categorical palette (dataviz skill), slots 1-8. Slots are handed out by
# final encounter count, so the three most frequent partners get the three slots that stay
# distinct under every colour-vision type; every rat also carries its number as a label.
DARK = {"bg": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#383838"}
SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
OTHER_COLOR = "#9c9c9c"
# Light theme: the same eight hues stepped for a white surface (dataviz reference palette).
SLOTS_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
               "#ec4647"]
THEMES = {
    "dark": {"bg": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#383838",
             "slots": SLOTS, "other": OTHER_COLOR, "accent": "#ffffff", "arena_bg": "black",
             "arena_ink": "#efefef", "halo": None, "mark_edge": "#191919", "mark_lw": 0.8,
             "raster_cmap": ("inferno", 1.0), "div": ("#338ced", "#383838", "#eb6263"),
             "frame": ("scale", FRAME_DARKEN), "path_alpha": 0.55},
    # white page: the arena photo is washed toward white, overlays are dark with a white halo,
    # the raster stays inferno; the time colours are darkened so the late end stays visible
    "light": {"bg": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "slots": SLOTS_LIGHT, "other": "#8a8a8a", "accent": "#191919",
              "arena_bg": "#ffffff", "arena_ink": "#191919", "halo": "#ffffff",
              "mark_edge": "#191919", "mark_lw": 0.6, "raster_cmap": ("inferno", 1.0),
              "div": ("#257de0", "#efefef", "#ec4647"), "frame": ("wash", 0.45),
              "path_alpha": 0.7},
}
TYPE_MARKERS = {"EC": "o", "F": "*", "PS": "s", "C": "^", "SN": "D"}
OTHER_MARKER = "X"
TYPE_NAMES = {"EC": "encounter", "F": "fight", "PS": "push", "C": "chase", "SN": "sniff"}


# --------------------------------------------------------------------------
# pure helpers (tested in tests/test_export_arena_video.py)
# --------------------------------------------------------------------------
def opponent_of(initiator, victim, focal: str) -> Optional[str]:
    """The other animal in a dyadic event involving ``focal``, else None."""
    def ok(v):
        return isinstance(v, str) and v.strip() not in ("", "nan")
    ini = initiator.strip() if ok(initiator) else None
    vic = victim.strip() if ok(victim) else None
    if ini == focal and vic and vic != focal:
        return vic
    if vic == focal and ini and ini != focal:
        return ini
    return None


def opponent_palette(counts: Dict[str, int]) -> Dict[str, str]:
    """Fixed colour per partner: slots in order of (count desc, name); past 8 -> grey."""
    order = sorted(counts, key=lambda n: (-counts[n], n))
    return {n: (SLOTS[i] if i < len(SLOTS) else OTHER_COLOR) for i, n in enumerate(order)}


def nearest_index(t: np.ndarray, query: np.ndarray, max_dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Index of the nearest ``t`` to each query (``t`` sorted), and whether it is within max_dt."""
    query = np.atleast_1d(np.asarray(query, float))
    t = np.asarray(t)
    if len(t) == 0:
        return np.zeros(query.size, int), np.zeros(query.size, bool)
    j = np.searchsorted(t, query)
    lo = np.clip(j - 1, 0, len(t) - 1)
    hi = np.clip(j, 0, len(t) - 1)
    j = np.where(np.abs(t[lo] - query) <= np.abs(t[hi] - query), lo, hi)
    return j, np.abs(t[j] - query) <= max_dt


def map_times_to_frames(unix_s: np.ndarray, chunk_ts: Sequence[np.ndarray],
                        max_dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """``(chunk index, frame)`` of the nearest video frame to each time (s), over all chunks.

    -1 where no frame of any chunk lies within ``max_dt``.
    """
    unix_s = np.atleast_1d(np.asarray(unix_s, float))
    ci = np.full(unix_s.size, -1, int)
    fr = np.full(unix_s.size, -1, int)
    best = np.full(unix_s.size, np.inf)
    for k, ts in enumerate(chunk_ts):
        ts = np.asarray(ts, float)
        j, _ = nearest_index(ts, unix_s, max_dt)
        dt = np.abs(ts[j] - unix_s)
        better = (dt <= max_dt) & (dt < best)
        ci[better], fr[better], best[better] = k, j[better], dt[better]
    return ci, fr


def peri_event_rates(spike_times: Sequence[np.ndarray], onsets: np.ndarray,
                     pre: float = FP_PRE, post: float = FP_POST,
                     bin_s: float = FP_BIN) -> Tuple[np.ndarray, np.ndarray]:
    """``(n_events, n_cells, n_bins)`` rates (Hz) around each onset, and the bin edges (s)."""
    edges = np.arange(-pre, post + bin_s / 2, bin_s)
    onsets = np.asarray(onsets, float)
    out = np.zeros((onsets.size, len(spike_times), edges.size - 1), np.float32)
    grid = onsets[:, None] + edges[None, :]
    for c, st in enumerate(spike_times):
        cnt = np.searchsorted(np.asarray(st), grid.ravel()).reshape(grid.shape)
        out[:, c, :] = np.diff(cnt, axis=1) / bin_s
    return out, edges


def baseline_subtract(resp: np.ndarray, edges: np.ndarray,
                      window: Tuple[float, float] = FP_BASELINE) -> np.ndarray:
    """Subtract each event's and cell's mean over the bins lying inside ``window``."""
    tol = 1e-9
    m = (edges[:-1] >= window[0] - tol) & (edges[1:] <= window[1] + tol)
    if not m.any():
        raise ValueError(f"no bins inside baseline window {window}")
    return resp - resp[..., m].mean(axis=-1, keepdims=True)


def running_means(resp: np.ndarray, onsets: np.ndarray, labels: np.ndarray,
                  label) -> Tuple[np.ndarray, np.ndarray]:
    """For one label: sorted onsets and the cumulative mean after each of them."""
    sel = np.flatnonzero(labels == label)
    sel = sel[np.argsort(onsets[sel], kind="stable")]
    if sel.size == 0:
        return np.array([]), np.zeros((0,) + resp.shape[1:], resp.dtype)
    cums = np.cumsum(resp[sel].astype(np.float64), axis=0)
    cums /= np.arange(1, sel.size + 1)[:, None, None]
    return onsets[sel], cums.astype(np.float32)


def block_mean(img: np.ndarray, max_cols: int) -> Tuple[np.ndarray, int]:
    """Average columns in blocks so the image has at most ``max_cols`` columns."""
    f = max(1, int(np.ceil(img.shape[1] / max_cols)))
    n = img.shape[1] // f * f
    return img[:, :n].reshape(img.shape[0], -1, f).mean(axis=2), f


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def _rat(animal: str) -> str:
    return animal if animal.startswith("rat") else f"rat{animal}"


def _window_tag(hours: float, wall: Optional[str]) -> str:
    return wall.replace(":", "") if wall else f"{hours:g}h"


def _cache_path(animal: str, session: str, hours: float, speed: float, fps: int,
                wall: Optional[str] = None) -> Path:
    tag = _window_tag(hours, wall)
    return CACHE / f"arena_{_rat(animal)}_{session}_{tag}_{speed:g}x_{fps}fps.pkl"


def _parse_wall(wall: str) -> Tuple[str, str]:
    """'09:55-10:50' -> ('09:55', '10:50')."""
    a, b = (x.strip() for x in wall.split("-"))
    return a, b


def _srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ m1.T) @ m2.T


def _oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    m2i = np.array([[1.0, 0.3963377774, 0.2158037573],
                    [1.0, -0.1055613458, -0.0638541728],
                    [1.0, -0.0894841775, -1.2914855480]])
    m1i = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                    [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]])
    lin = np.clip(((lab @ m2i.T) ** 3) @ m1i.T, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def time_cmap(theme: str = "dark"):
    """Viridis from TIME_CMAP_START: blue -> teal -> green -> yellow.

    On the light theme the same hues are re-stepped to OKLab lightness 0.48 -> 0.72, so the
    late (yellow) end reads as gold on white instead of vanishing; hue order is unchanged.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rgb = plt.get_cmap("viridis")(np.linspace(TIME_CMAP_START, 1.0, 256))[:, :3]
    if theme == "light":
        lab = _srgb_to_oklab(rgb)
        lab[:, 0] = np.linspace(0.48, 0.72, len(lab))
        rgb = _oklab_to_srgb(lab)
    return ListedColormap(rgb, name=f"viridis_from_blue_{theme}")


def _stat(p) -> List:
    p = Path(p)
    try:
        s = p.stat()
        return [str(p), s.st_size, int(s.st_mtime)]
    except OSError:
        return [str(p), None, None]


def _fit_rastermap(fr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Same parameters as ``gui.explore_cache.fit_rastermap``, but also returns the sort."""
    from rastermap import Rastermap
    from scipy.stats import zscore
    n = fr.shape[0]
    model = Rastermap(n_PCs=min(200, n - 1), n_clusters=min(100, max(4, n // 4)),
                      normalize=True, mean_time=True, verbose=False, verbose_sorting=False)
    model.fit(fr)
    isort = np.asarray(model.isort)
    img = np.asarray(model.X_embedding, float)
    if img.shape[0] != n:                 # neuron-binned embedding: show the sorted rates instead
        img = np.nan_to_num(zscore(fr[isort], axis=1))
    return np.nan_to_num(img), isort


def _extract_frames(jobs: List[Tuple[Path, int, Path]]) -> int:
    """Read each (avi, frame) once, downscale to FRAME_W, write a JPEG. One thread per movie."""
    import cv2
    todo: Dict[Path, List[Tuple[int, Path]]] = {}
    for avi, frame, out in jobs:
        if not out.exists():
            todo.setdefault(avi, []).append((frame, out))
    if not todo:
        return 0

    def one_movie(avi: Path, items: List[Tuple[int, Path]]) -> int:
        cap = cv2.VideoCapture(str(avi))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {avi}")
        n = 0
        try:
            for frame, out in sorted(items):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, im = cap.read()
                if not ok:
                    print(f"  could not read {avi.name} frame {frame}", flush=True)
                    continue
                h = int(round(im.shape[0] * FRAME_W / im.shape[1]))
                im = cv2.resize(im, (FRAME_W, h), interpolation=cv2.INTER_AREA)
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                n += 1
        finally:
            cap.release()
        print(f"  {avi.name}: {n} frames", flush=True)
        return n

    print(f"reading {sum(map(len, todo.values()))} video frames from {len(todo)} movies", flush=True)
    with ThreadPoolExecutor(max_workers=len(todo)) as pool:
        return sum(pool.map(lambda kv: one_movie(*kv), todo.items()))


def prepare(animal: str, session: str, hours: float, speed: float, fps: int,
            config_path: Optional[str] = None, t_start: Optional[float] = None,
            wall: Optional[str] = None) -> Path:
    from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS
    from gui import explore_cache as xc
    from ingestion.data_paths import DataStorageManager, get_tracking_files_by_date
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.kilosort_data_import import load_kilosort_data
    from scipy.ndimage import gaussian_filter1d
    from scipy.stats import zscore
    from sklearn.decomposition import PCA
    from video.behavioral_events import load_behavioral_events
    from video.tracking_import import (detect_tracking_format, is_apt_format,
                                       load_apt_frame_timestamps, load_tracking_data,
                                       read_tracking_header, resolve_tracking_on_ephys_clock)

    focal = _rat(animal)
    date = session[:8]
    dsm = DataStorageManager(animal.replace("rat", ""), session, config_path=config_path)
    cfg = dsm._config
    sync = DataSyncManager(dsm, dio_channel=1)

    # ---- neural: quality units, window = first quality spike + hours -------------------
    ks = load_kilosort_data(dsm.get_kilosort_path())
    idx = xc.quality_indices(ks)
    spikes = [np.sort(np.asarray(ks.spike_times_by_cell[i], float)) for i in idx]
    first = min(s[0] for s in spikes if s.size)
    if wall:                                  # local wall-clock window on the ephys clock
        day = pd.Timestamp(date).strftime("%Y-%m-%d")
        ends = [pd.Timestamp(f"{day} {hm}", tz=TZ).timestamp() for hm in _parse_wall(wall)]
        t0, t1 = (float(v) for v in sync.convert_behavior_to_ephys(np.array(ends, float)))
        hours = (t1 - t0) / 3600.0
        if t0 < first:
            print(f"  note: window starts {first - t0:.1f} s before the first quality spike",
                  flush=True)
    else:
        t0 = float(first if t_start is None else t_start)
        t1 = t0 + hours * 3600.0
    print(f"{focal} {session}: {len(idx)} quality units, window [{t0:.1f}, {t1:.1f}] s", flush=True)

    fr = xc.compute_spike_matrix(ks, idx, t0, t1, RASTER_BIN)
    raster, isort = _fit_rastermap(fr)
    spikes = [spikes[i] for i in isort]          # every later per-unit array is in raster order
    disp, f = block_mean(raster, RASTER_MAX_COLS)
    vmin, vmax = np.percentile(raster, [2, 98])

    pr = xc.compute_spike_matrix(ks, [idx[i] for i in isort], t0, t1, PCA_BIN)
    pr = gaussian_filter1d(pr, PCA_SMOOTH_S / PCA_BIN, axis=1)
    X = np.nan_to_num(zscore(pr, axis=1))
    pca = PCA(n_components=3)
    scores = pca.fit_transform(X.T).astype(np.float32)
    pca_t = t0 + PCA_BIN * (np.arange(scores.shape[0]) + 0.5)

    sd = xc.compute_spike_matrix(ks, [idx[i] for i in isort], t0, t1, FP_BIN).std(axis=1)
    sd = np.maximum(sd, 1e-3).astype(np.float32)

    # ---- events ------------------------------------------------------------------------
    files = dsm.get_behavioral_event_files()
    if len(files) != 1:
        raise SystemExit(f"expected one event file for {date}, got {files}")
    ev = load_behavioral_events(files, session_id=dsm.session_id)
    n_rows = len(ev.events_data)
    ev.synchronize_with_ephys(sync, create_new_columns=True)
    df = ev.events_data
    opp = [opponent_of(i, v, focal) for i, v in zip(df["initiator"], df["victim"])]
    df = df.assign(opponent=opp)
    involved = df[(df["initiator"] == focal) | (df["victim"] == focal)]
    n_no_partner = int(involved["opponent"].isna().sum())
    df = df[df["opponent"].notna() & (df["ts_start_ephys"] >= t0) & (df["ts_start_ephys"] <= t1)]
    df = df.sort_values("ts_start_ephys").reset_index(drop=True)
    print(f"events: {Path(files[0]).name} ({n_rows} rows); {len(df)} {focal} encounters in window "
          f"({n_no_partner} of its events in the file have no partner)", flush=True)
    print("  by type:", df["type"].value_counts().to_dict(), flush=True)
    print("  by partner:", df["opponent"].value_counts().to_dict(), flush=True)

    # ---- tracking, every rat, APT chunks overlapping the window -------------------------
    tracks: Dict[str, List[pd.DataFrame]] = {}
    nose_parts: List[pd.DataFrame] = []
    chunks = []                                  # (movie, avi, ts_s)
    track_files = []
    for p in get_tracking_files_by_date(date, config_path=config_path):
        p = Path(p)
        if p.suffix.lower() != ".csv" or not is_apt_format(detect_tracking_format(read_tracking_header(p))):
            continue
        span = xc._apt_chunk_epoch_span(p)
        if span is not None:
            a, b = sync.convert_behavior_to_ephys(np.array(span, float))
            if b < t0 - 60 or a > t1 + 60:
                continue
        td = load_tracking_data(p)
        if td.timestamp_source != "apt_ts_npy":
            raise SystemExit(f"{p}: frame clock is {td.timestamp_source!r}, not the video's own "
                             "_ts.npy; video frames could not be matched exactly")
        names = sorted(td.get_object_names())
        res = resolve_tracking_on_ephys_clock(td, sync, names, pixels_per_cm=None,
                                              t_start_ephys=t0 - TAIL_S, t_end_ephys=t1)
        for n, d in res.items():
            if len(d):
                tracks.setdefault(n, []).append(d.iloc[::TRACK_STRIDE][["t", "x", "y"]])
        d = td.get_object_data(focal)            # ephys_timestamps set by the resolve above
        if d is not None and len(d):
            nd = pd.DataFrame({"t": d["ephys_timestamps"].to_numpy(float),
                               "nx": d["kp0_x"].to_numpy(float), "ny": d["kp0_y"].to_numpy(float)})
            nose_parts.append(nd[(nd.t >= t0 - TAIL_S) & (nd.t <= t1)].iloc[::TRACK_STRIDE])
        movie = p.parent.name
        ts, src = load_apt_frame_timestamps(p)
        avi = Path(cfg["video"]) / "social_videos4APT" / f"{movie}.avi"
        if not avi.exists():
            raise SystemExit(f"no video for {movie}: {avi}")
        chunks.append((movie, avi, np.asarray(ts, float) / 1e9))
        track_files.append(p)
        print(f"  tracking {movie}: {len(names)} rats", flush=True)
    if not chunks:
        raise SystemExit("no APT tracking overlaps the window")
    chunks.sort(key=lambda c: c[2][0])

    def cat(parts):
        d = pd.concat(parts, ignore_index=True).sort_values("t").drop_duplicates("t")
        return {k: d[k].to_numpy(np.float64 if k == "t" else np.float32) for k in d.columns}

    tracks = {n: cat(v) for n, v in tracks.items()}
    if focal not in tracks:
        raise SystemExit(f"{focal} is not in the APT tracking")
    nose = cat(nose_parts)
    ft = tracks[focal]["t"]
    covered = np.mean(nearest_index(ft, np.arange(t0, t1, 1.0), MAX_GAP_S)[1])
    print(f"  {focal} tracked in {covered:.1%} of the window", flush=True)

    # ---- encounter placement ---------------------------------------------------------
    on = df["ts_start_ephys"].to_numpy(float)
    j, ok = nearest_index(ft, on, EVENT_SNAP_S)
    fx = np.where(ok, tracks[focal]["x"][j], np.nan)
    fy = np.where(ok, tracks[focal]["y"][j], np.nan)
    ox = np.full(on.size, np.nan)
    oy = np.full(on.size, np.nan)
    for k, o in enumerate(df["opponent"]):
        if o in tracks:
            jo, oko = nearest_index(tracks[o]["t"], on[k:k + 1], EVENT_SNAP_S)
            if oko[0]:
                ox[k], oy[k] = tracks[o]["x"][jo[0]], tracks[o]["y"][jo[0]]
    pj, _ = nearest_index(pca_t, on, PCA_BIN)
    events = pd.DataFrame({"t": on, "opponent": df["opponent"].to_numpy(),
                           "type": df["type"].astype(str).to_numpy(),
                           "winner": df["winner"].astype(str).to_numpy(),
                           "loser": df["loser"].astype(str).to_numpy(),
                           "fx": fx, "fy": fy, "ox": ox, "oy": oy, "pca_i": pj})
    print(f"  {int(ok.sum())} of {on.size} encounters placed on the track "
          f"({int((~ok).sum())} without a tracked frame within {EVENT_SNAP_S:g} s)", flush=True)

    resp, edges = peri_event_rates(spikes, on)
    resp = (baseline_subtract(resp, edges) / sd[None, :, None]).astype(np.float32)

    # ---- output frame schedule and video frames ------------------------------------------
    n_frames = int(round((t1 - t0) / speed * fps))
    T = t0 + (t1 - t0) * np.arange(n_frames) / (n_frames - 1)
    unix = np.asarray(sync.convert_ephys_to_behavior(T), float)
    ci, fi = map_times_to_frames(unix, [c[2] for c in chunks])
    jpgs: List[Optional[str]] = []
    jobs = []
    for c, f_ in zip(ci, fi):
        if c < 0:
            jpgs.append(None)
            continue
        movie, avi, _ = chunks[c]
        out = FRAME_CACHE / movie / f"{f_:06d}.jpg"
        jpgs.append(str(out))
        jobs.append((avi, int(f_), out))
    print(f"{n_frames} output frames, {(t1 - t0) / n_frames:.2f} recording s each; "
          f"{int((ci < 0).sum())} without video", flush=True)
    _extract_frames(jobs)

    # ---- clock ticks every 15 min of local time ----------------------------------------
    lt0 = pd.Timestamp(unix[0], unit="s", tz="UTC").tz_convert(TZ)
    lt1 = pd.Timestamp(unix[-1], unit="s", tz="UTC").tz_convert(TZ)
    step = "10min" if (t1 - t0) <= 5400 else "15min"
    marks = pd.date_range(lt0.ceil(step), lt1, freq=step)
    tick_t = np.asarray(sync.convert_behavior_to_ephys(
        np.array([m.timestamp() for m in marks], float)), float)
    tick_lab = [m.strftime("%H:%M") for m in marks]

    # ---- wall (from the proximity-network stage, if it has run) ---------------------------
    x_wall = None
    wall_pkl = results_dir("proximity_network") / "cache" / "wall.pkl"
    if wall_pkl.exists():
        with open(wall_pkl, "rb") as fh:
            wl = pickle.load(fh)["wall"]
        x_wall = float(-(wl["b"] + wl["w"][1] * ARENA_H / 2) / wl["w"][0])

    counts = events["opponent"].value_counts().to_dict()
    groups = GROUPS.get("cohort7" if date.startswith("2025") else "cohort9", {})
    prep = {
        "meta": {"focal": focal, "session": session, "date": date, "t0": t0, "t1": t1,
                 "hours": hours, "wall": wall, "speed": speed, "fps": fps, "n_frames": n_frames,
                 "event_file": str(files[0]), "n_event_rows": n_rows,
                 "n_encounters": int(len(events)), "n_placed": int(ok.sum()),
                 "n_units": len(idx), "tracked_fraction": float(covered),
                 "movies": [c[0] for c in chunks], "x_wall": x_wall,
                 "pca_var": pca.explained_variance_ratio_.tolist(),
                 "groups": groups, "palette": opponent_palette(counts)},
        "frames": {"T": T, "unix": unix, "jpg": jpgs},
        "ticks": {"t": tick_t, "label": tick_lab},
        "tracks": tracks, "nose": nose, "events": events,
        "raster": {"img": disp.astype(np.float32), "block": f, "vmin": float(vmin),
                   "vmax": float(vmax)},
        "pca": {"scores": scores, "t": pca_t},
        "fp": {"resp": resp, "edges": edges},
        "signature": [_stat(files[0])] + [_stat(p) for p in track_files]
                     + [str(dsm.get_kilosort_path())],
    }
    path = _cache_path(animal, session, hours, speed, fps, wall)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(prep, fh)
    tmp.replace(path)
    print(f"wrote {path}", flush=True)
    return path


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
def _open_writer(out: Path, fps: int, codecs=("mp4v", "avc1")):
    """As analysis.proximity_network.proximity_network_video._open_writer."""
    import cv2
    for code in codecs:
        w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*code), fps, (W_PX, H_PX))
        if w.isOpened():
            return w, code
        w.release()
    raise SystemExit(f"could not open {out} for writing")


def _segments(t, x, y, max_gap):
    """Consecutive-point segments, dropping those across a gap; with their mid-times."""
    keep = np.diff(t) <= max_gap
    seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)[keep]
    return seg, ((t[:-1] + t[1:]) / 2)[keep]


def render(prep_path: Path, out: Path, preview: Optional[List[int]] = None,
           max_frames: Optional[int] = None, codec: str = "mp4v", trail_s: float = TRAIL_S,
           theme: str = "dark") -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgba
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    with open(prep_path, "rb") as fh:
        P = pickle.load(fh)
    M, FR, TR, EV = P["meta"], P["frames"], P["tracks"], P["events"]
    focal, t0, t1 = M["focal"], M["t0"], M["t1"]
    pal, groups = M["palette"], M["groups"]
    T_all, n_frames = FR["T"], M["n_frames"]
    dT = (t1 - t0) / (n_frames - 1)
    own = groups.get(focal)
    c = THEMES[theme]
    if theme != "dark":                  # the cache holds dark slots; same slot, other step
        pal = {n: (c["slots"][SLOTS.index(h)] if h in SLOTS else c["other"])
               for n, h in pal.items()}
    halo = ([patheffects.withStroke(linewidth=3, foreground=c["halo"])] if c["halo"] else None)
    norm = Normalize(t0, t1)
    vir = time_cmap(theme)
    span = "window" if M.get("wall") else "recording"

    def col(name):
        return pal.get(name, c["other"])

    plt.rcParams.update({"font.size": 10, "text.color": c["ink"], "axes.labelcolor": c["ink"],
                         "xtick.color": c["ink2"], "ytick.color": c["ink2"],
                         "axes.edgecolor": c["grid"], "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor=c["bg"])
    date = M["date"]
    day = pd.Timestamp(date).strftime("%-d %b %Y") if sys.platform != "win32" \
        else pd.Timestamp(date).strftime("%#d %b %Y")
    fig.text(0.012, 0.962, f"{focal}  ·  {day}, the day the two groups merged  ·  "
             + (f"{M['wall'].replace('-', '–')} at {M['speed']:g}×" if M.get("wall") else
                f"first {M['hours']:g} h of the morning recording at {M['speed']:g}×"),
             fontsize=19, fontweight="bold", va="center")
    fig.text(0.012, 0.93, f"Arena camera with APT tracking.  {focal}'s path is coloured by time; "
             f"each dot is one of its encounters, at the place it happened, coloured by partner.",
             fontsize=11.5, color=c["ink2"], va="center")
    clock = fig.text(0.988, 0.962, "", fontsize=26, fontweight="bold", ha="right", va="center",
                     family="DejaVu Sans Mono")
    elapsed = fig.text(0.988, 0.93, "", fontsize=11.5, color=c["ink2"], ha="right", va="center")

    # ---- arena ---------------------------------------------------------------------------
    aw = 0.60
    ah = aw * W_PX / H_PX * ARENA_H / ARENA_W
    ax = fig.add_axes([0.012, 0.905 - ah, aw, ah])
    ax.set_facecolor(c["arena_bg"])
    blank = np.zeros((int(FRAME_W * ARENA_H / ARENA_W), FRAME_W, 3), np.uint8)
    im = ax.imshow(blank, extent=[0, ARENA_W, ARENA_H, 0], interpolation="bilinear", zorder=0)
    no_video = ax.text(ARENA_W / 2, ARENA_H / 2, "", ha="center", va="center", color=c["ink2"])
    ax.set_xlim(0, ARENA_W)
    ax.set_ylim(ARENA_H, 0)
    ax.axis("off")
    if M["x_wall"] is not None:
        ax.plot([M["x_wall"]] * 2, [0, ARENA_H], color=c["arena_ink"], lw=1.2, ls=(0, (5, 5)),
                alpha=0.45, zorder=1)
        ax.text(M["x_wall"] + 25, 40, "wall (door open)", color=c["arena_ink"], fontsize=8.5,
                va="top", zorder=1, alpha=0.75, path_effects=halo)

    F = TR[focal]
    seg_all, seg_t = _segments(F["t"], F["x"], F["y"], MAX_GAP_S)
    seg_all, seg_t = seg_all[seg_t >= t0], seg_t[seg_t >= t0]   # tracks start TAIL_S early
    seg_c = vir(norm(seg_t))
    path_lc = LineCollection([], linewidths=1.0, alpha=c["path_alpha"], zorder=2,
                             capstyle="round")
    trail_lc = LineCollection([], linewidths=3.2, zorder=6, capstyle="round")
    ax.add_collection(path_lc)
    ax.add_collection(trail_lc)

    others = sorted(n for n in TR if n != focal)
    tails_lc = LineCollection([], linewidths=1.6, alpha=0.75, zorder=3, capstyle="round")
    ax.add_collection(tails_lc)
    rats_sc = ax.scatter([], [], s=110, edgecolors=c["mark_edge"], linewidths=1.2, zorder=7)
    labels = {n: ax.text(0, 0, n.replace("rat", ""), fontsize=9, color=c["arena_ink"], zorder=8,
                         fontweight="bold", visible=False, path_effects=halo) for n in others}

    flash_lc = LineCollection([], zorder=4, capstyle="round")
    ax.add_collection(flash_lc)
    type_sc = {}
    for ty in list(TYPE_MARKERS) + ["other"]:
        mk = TYPE_MARKERS.get(ty, OTHER_MARKER)
        type_sc[ty] = ax.scatter([], [], marker=mk, edgecolors=c["mark_edge"],
                                 linewidths=c["mark_lw"], zorder=5)
    ev_type = np.array([t if t in TYPE_MARKERS else "other" for t in EV["type"]])
    ev_t = EV["t"].to_numpy(float)
    ev_rgba = np.array([to_rgba(col(o)) for o in EV["opponent"]])
    placed = np.isfinite(EV["fx"].to_numpy(float))

    focal_ring = ax.scatter([], [], s=330, facecolors="none", edgecolors=c["accent"],
                            linewidths=2.4, zorder=9)
    (heading,) = ax.plot([], [], color=c["accent"], lw=2.0, zorder=9, solid_capstyle="round")
    focal_lab = ax.text(0, 0, focal.replace("rat", ""), fontsize=11, fontweight="bold",
                        color=c["accent"], zorder=10, visible=False, path_effects=halo)
    if halo:                             # white outline so the dark ring reads on the rat
        focal_ring.set_path_effects([patheffects.withStroke(linewidth=4.5,
                                                            foreground=c["halo"])])
        heading.set_path_effects([patheffects.withStroke(linewidth=4, foreground=c["halo"])])

    # marker legend under the arena
    axl = fig.add_axes([0.012, 0.905 - ah - 0.04, aw, 0.035])
    axl.axis("off")
    handles = [Line2D([], [], ls="", marker=TYPE_MARKERS[k], color=c["ink2"], markersize=8,
                      label=f"{k} {TYPE_NAMES[k]}") for k in TYPE_MARKERS]
    handles.append(Line2D([], [], ls="", marker=OTHER_MARKER, color=c["ink2"], markersize=8,
                          label="other"))
    handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="none",
                          markeredgecolor=c["accent"], markersize=11, label=f"{focal} now"))
    axl.legend(handles=handles, loc="center left", ncol=7, frameon=False, fontsize=10,
               labelcolor=c["ink"], handletextpad=0.3, columnspacing=1.4,
               title="Encounter type:", title_fontsize=10)
    leg = axl.get_legend()
    leg._legend_box.align = "left"
    leg.get_title().set_color(c["ink2"])

    # ---- rastermap ---------------------------------------------------------------------
    R = P["raster"]
    n_units = R["img"].shape[0]
    rx0, rw = 0.045, 0.567
    ax_ev = fig.add_axes([rx0, 0.345, rw, 0.035], facecolor=c["bg"])
    ax_r = fig.add_axes([rx0, 0.105, rw, 0.235], facecolor=c["bg"])
    ax_tb = fig.add_axes([rx0, 0.078, rw, 0.018], facecolor=c["bg"])
    rname, rtop = c["raster_cmap"]                 # (name, top of the range used)
    rcmap = ListedColormap(plt.get_cmap(rname)(np.linspace(0, rtop, 256)))
    ax_r.imshow(R["img"], aspect="auto", cmap=rcmap, vmin=R["vmin"], vmax=R["vmax"],
                extent=[t0, t0 + R["img"].shape[1] * R["block"] * RASTER_BIN, n_units, 0],
                interpolation="nearest")
    ax_r.set_xlim(t0, t1)
    ax_r.set_xticks([])
    ax_r.set_yticks([0, n_units])
    ax_r.set_ylabel(f"{focal} units\n(rastermap order)", fontsize=10)
    ax_ev.vlines(ev_t, 0, 1, colors=ev_rgba, lw=1.0)
    ax_ev.set_xlim(t0, t1)
    ax_ev.set_ylim(0, 1)
    ax_ev.set_xticks([])
    ax_ev.set_yticks([])
    ax_ev.set_ylabel("encounters", fontsize=9, rotation=0, ha="right", va="center")
    for s in ax_ev.spines.values():
        s.set_visible(False)
    grad = np.linspace(0, 1, 512)[None, :]
    ax_tb.imshow(grad, aspect="auto", cmap=vir, extent=[t0, t1, 0, 1])
    ax_tb.set_yticks([])
    ax_tb.set_xticks(P["ticks"]["t"])
    ax_tb.set_xticklabels(P["ticks"]["label"], fontsize=9)
    ax_tb.set_xlim(t0, t1)
    ax_tb.set_ylabel("time", fontsize=9, rotation=0, ha="right", va="center")
    fig.text(rx0 + rw, 0.045, "the time bar is the colour of the path in the arena",
             fontsize=9, color=c["ink2"], ha="right")
    dims = []
    curs = []
    for a_ in (ax_ev, ax_r, ax_tb):
        y0, y1 = a_.get_ylim()
        r = Rectangle((t0, min(y0, y1)), t1 - t0, abs(y1 - y0), facecolor=c["bg"], alpha=0.65,
                      lw=0, zorder=5)
        a_.add_patch(r)
        dims.append(r)
        curs.append(a_.axvline(t0, color=c["accent"], lw=1.4, zorder=6))

    # ---- PCA 3D ------------------------------------------------------------------------
    S, pt = P["pca"]["scores"], P["pca"]["t"]
    ax3 = fig.add_axes([0.64, 0.585, 0.35, 0.335], projection="3d", facecolor=c["bg"])
    lo, hi = np.percentile(S, 0.5, axis=0), np.percentile(S, 99.5, axis=0)
    ax3.set_xlim(lo[0], hi[0])
    ax3.set_ylim(lo[1], hi[1])
    ax3.set_zlim(lo[2], hi[2])
    for a3 in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a3.set_pane_color((0, 0, 0, 0))
        a3._axinfo["grid"]["color"] = c["grid"]
        a3.set_ticklabels([])
    var = M["pca_var"]
    ax3.set_xlabel(f"PC1 {var[0]:.0%}", fontsize=9, labelpad=-10)
    ax3.set_ylabel(f"PC2 {var[1]:.0%}", fontsize=9, labelpad=-10)
    ax3.set_zlabel(f"PC3 {var[2]:.0%}", fontsize=9, labelpad=-10)
    fig.text(0.64, 0.905, f"Population state: PCA of {n_units} units (2-s smoothed)",
             fontsize=12, fontweight="bold", va="center")
    ax3.plot(S[:, 0], S[:, 1], S[:, 2], color=c["ink2"], lw=0.35, alpha=0.18)
    p3 = np.stack([S[:-1], S[1:]], axis=1)
    p3_t = (pt[:-1] + pt[1:]) / 2
    p3_c = vir(norm(p3_t))
    pca_lc = Line3DCollection([], linewidths=0.9, alpha=0.8)
    ax3.add_collection3d(pca_lc, autolim=False)
    pi = EV["pca_i"].to_numpy(int)
    ev_sc3 = ax3.scatter(S[pi, 0], S[pi, 1], S[pi, 2], s=26, depthshade=False,
                         edgecolors=c["bg"], linewidths=0.5)
    pcur = ax3.scatter([S[0, 0]], [S[0, 1]], [S[0, 2]], s=90, facecolors="none",
                       edgecolors=c["accent"], linewidths=2, depthshade=False)

    # ---- fingerprints and tallies -------------------------------------------------------
    opps = sorted(pal, key=lambda n: (groups.get(n) != own, -int((EV["opponent"] == n).sum()), n))
    resp, edges = P["fp"]["resp"], P["fp"]["edges"]
    run = {o: running_means(resp, ev_t, EV["opponent"].to_numpy(), o) for o in opps}
    finals = [m[-1] for o, (_, m) in run.items() if len(m) >= FP_MIN_N]
    vlim = float(np.percentile(np.abs(np.concatenate([f.ravel() for f in finals])), 98)) \
        if finals else 1.0
    vlim = max(vlim, 0.3)
    div = LinearSegmentedColormap.from_list("div", list(c["div"]))
    fig.text(0.64, 0.585, "Mean response around encounter onset, by partner (so far)",
             fontsize=12, fontweight="bold", va="center")
    fig.text(0.64, 0.56, f"units × time (−{FP_PRE:g} to +{FP_POST:g} s), change from the "
             f"[−2, −1] s baseline in SD units; blue lower, red higher",
             fontsize=9, color=c["ink2"], va="center")
    fp_axes = {}
    gx0, gw, gh = 0.655, 0.073, 0.105
    for k, o in enumerate(opps[:8]):
        r_, q = divmod(k, 4)
        a_ = fig.add_axes([gx0 + q * (gw + 0.012), 0.39 - r_ * (gh + 0.045), gw, gh],
                          facecolor=c["bg"])
        img = a_.imshow(np.zeros(resp.shape[1:]), aspect="auto", cmap=div, vmin=-vlim, vmax=vlim,
                        extent=[edges[0], edges[-1], resp.shape[1], 0], interpolation="nearest")
        a_.axvline(0, color=c["accent"], lw=0.8, ls=(0, (3, 2)))
        a_.set_yticks([])
        a_.set_xticks([0, 2, 4] if r_ == 1 else [])
        a_.tick_params(labelsize=8)
        if r_ == 1 and q == 0:
            a_.set_xlabel("s from onset", fontsize=8.5, labelpad=1)
        for s in a_.spines.values():
            s.set_edgecolor(col(o))
            s.set_linewidth(2.0)
        tag = "own" if groups.get(o) == own else "other"
        ttl = a_.set_title(f"{o.replace('rat', '')} ({tag})", fontsize=9.5, pad=3)
        nt = a_.text(0.97, 0.05, "", transform=a_.transAxes, ha="right", va="bottom",
                     fontsize=8, color=c["accent"])
        fp_axes[o] = (a_, img, ttl, nt)
    fig.text(0.64, 0.537, "Descriptive only: partners are met at different times of day, "
             "so a partner's pattern is confounded with time.",
             fontsize=9, color=c["ink2"], va="center")

    ax_t = fig.add_axes([0.675, 0.035, 0.30, 0.135], facecolor=c["bg"])
    yy = np.arange(len(opps))[::-1].astype(float)
    n_own = sum(groups.get(o) == own for o in opps)
    yy[n_own:] -= 0.6                                    # gap between own and other group
    bars = ax_t.barh(yy, np.zeros(len(opps)), color=[col(o) for o in opps], height=0.78)
    ax_t.set_yticks(yy)
    ax_t.set_yticklabels([o.replace("rat", "") for o in opps], fontsize=8.5)
    ax_t.tick_params(colors=c["ink"], length=0)
    nmax = max(int((EV["opponent"] == o).sum()) for o in opps) if opps else 1
    ax_t.set_xlim(0, nmax * 1.35)
    ax_t.set_xticks([])
    for s in ax_t.spines.values():
        s.set_visible(False)
    ax_t.set_title("encounters so far", fontsize=9.5, loc="left", pad=3)
    if 0 < n_own < len(opps):
        ax_t.text(nmax * 1.35, yy[0] + 0.4, "own group", fontsize=8, color=c["ink2"],
                  ha="right", va="bottom")
        ax_t.text(nmax * 1.35, yy[n_own] + 0.4, "other group", fontsize=8, color=c["ink2"],
                  ha="right", va="bottom")
    bar_txt = [ax_t.text(0, y, "", fontsize=8, va="center", color=c["ink"]) for y in yy]

    fig.text(0.012, 0.012,
             f"Events: {Path(M['event_file']).name} ({M['n_event_rows']} rows); "
             f"{M['n_encounters']} {focal} encounters in the window, {M['n_placed']} placed on the "
             f"track.  Tracking: APT keypoints, positions in pixels.  Video: {len(M['movies'])} "
             f"30-min chunks, one frame every {dT:.2f} s.  Units: Kilosort 4, quality filtered.",
             fontsize=8.5, color=c["ink2"])

    # ---- frames -------------------------------------------------------------------------
    sched = list(range(n_frames))
    if max_frames:
        sched = sched[:max_frames]
    if preview:
        sched = [k for k in preview if 0 <= k < n_frames]
    writer = None
    if not preview:
        out.parent.mkdir(parents=True, exist_ok=True)
        writer, code = _open_writer(out, M["fps"], (codec,) + tuple(x for x in ("mp4v", "avc1")
                                                                     if x != codec))
        print(f"{len(sched)} frames, {len(sched) / M['fps']:.1f} s, codec {code}", flush=True)
    last_jpg = None
    try:
        for fi in sched:
            T = float(T_all[fi])
            jpg = FR["jpg"][fi]
            if jpg != last_jpg:
                frame = cv2.imread(jpg) if jpg else None
                if frame is None:
                    im.set_data(blank)
                    no_video.set_text("no video at this time")
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
                    mode, k_ = c["frame"]
                    rgb = rgb * k_ if mode == "scale" else rgb * (1 - k_) + 255.0 * k_
                    im.set_data(rgb.astype(np.uint8))
                    no_video.set_text("")
                last_jpg = jpg

            # focal path + trail + ring + heading
            k = int(np.searchsorted(seg_t, T, side="right"))
            path_lc.set_segments(seg_all[:k])
            path_lc.set_color(seg_c[:k])
            k0 = int(np.searchsorted(seg_t, T - trail_s, side="left"))
            trail_lc.set_segments(seg_all[k0:k])
            trail_lc.set_color(seg_c[k0:k])
            j, ok = nearest_index(F["t"], [T], MAX_GAP_S)
            if ok[0]:
                xy = (float(F["x"][j[0]]), float(F["y"][j[0]]))
                focal_ring.set_offsets([xy])
                focal_lab.set_position((xy[0] + 70, xy[1] - 70))
                focal_lab.set_visible(True)
                jn, okn = nearest_index(P["nose"]["t"], [T], 0.2)
                nx = float(P["nose"]["nx"][jn[0]]) if okn[0] else np.nan
                ny = float(P["nose"]["ny"][jn[0]]) if okn[0] else np.nan
                if okn[0] and np.isfinite(nx) and nx >= 0:
                    d = np.array([nx - xy[0], ny - xy[1]])
                    nd = np.linalg.norm(d)
                    if nd > 1:
                        e = np.array(xy) + d / nd * max(nd * 1.6, 120)
                        heading.set_data([xy[0], e[0]], [xy[1], e[1]])
                    else:
                        heading.set_data([], [])
                else:
                    heading.set_data([], [])
            else:
                focal_ring.set_offsets(np.empty((0, 2)))
                focal_lab.set_visible(False)
                heading.set_data([], [])

            # other rats
            pos, cols, tails, tcols = [], [], [], []
            for n in others:
                tr = TR[n]
                j, ok = nearest_index(tr["t"], [T], MAX_GAP_S)
                if not ok[0]:
                    labels[n].set_visible(False)
                    continue
                xy = (float(tr["x"][j[0]]), float(tr["y"][j[0]]))
                pos.append(xy)
                cols.append(col(n))
                labels[n].set_position((xy[0] + 55, xy[1] - 55))
                labels[n].set_visible(True)
                a0 = int(np.searchsorted(tr["t"], T - TAIL_S))
                a1 = int(np.searchsorted(tr["t"], T, side="right"))
                if a1 - a0 > 1:
                    s_, _ = _segments(tr["t"][a0:a1], tr["x"][a0:a1], tr["y"][a0:a1], MAX_GAP_S)
                    tails.extend(s_)
                    tcols.extend([col(n)] * len(s_))
            rats_sc.set_offsets(np.array(pos) if pos else np.empty((0, 2)))
            rats_sc.set_facecolors(cols if cols else "none")
            tails_lc.set_segments(tails)
            tails_lc.set_color(tcols if tcols else "none")

            # encounters: pop-in and flash
            past = ev_t <= T
            age = (T - ev_t) / dT                        # in output frames
            pop = np.where(past, np.exp(-np.clip(age, 0, None) / 4.0), 0.0)
            for ty, sc in type_sc.items():
                m = past & placed & (ev_type == ty)
                base = 34.0 if ty == "EC" else 80.0
                if m.any():
                    sc.set_offsets(np.c_[EV["fx"].to_numpy()[m], EV["fy"].to_numpy()[m]])
                    sc.set_sizes(base * (1 + 3.5 * pop[m]))
                    rgba = ev_rgba[m].copy()
                    rgba[:, 3] = 0.85
                    sc.set_facecolors(rgba)
                else:
                    sc.set_offsets(np.empty((0, 2)))
            fl = past & placed & (age < POP_FRAMES) & np.isfinite(EV["ox"].to_numpy(float))
            if fl.any():
                segs = np.stack([np.c_[EV["fx"].to_numpy()[fl], EV["fy"].to_numpy()[fl]],
                                 np.c_[EV["ox"].to_numpy()[fl], EV["oy"].to_numpy()[fl]]], axis=1)
                rgba = ev_rgba[fl].copy()
                rgba[:, 3] = np.clip(1 - age[fl] / POP_FRAMES, 0, 1)
                flash_lc.set_segments(segs)
                flash_lc.set_color(rgba)
                flash_lc.set_linewidths(3.0)
            else:
                flash_lc.set_segments([])

            # raster cursor
            for r, cu in zip(dims, curs):
                r.set_x(T)
                r.set_width(max(t1 - T, 0))
                cu.set_xdata([T, T])

            # PCA
            kp = int(np.searchsorted(p3_t, T, side="right"))
            pca_lc.set_segments(p3[:kp])
            pca_lc.set_color(p3_c[:kp])
            jc = min(max(kp, 0), len(S) - 1)
            pcur._offsets3d = ([S[jc, 0]], [S[jc, 1]], [S[jc, 2]])
            rgba = ev_rgba.copy()
            rgba[:, 3] = np.where(past, 0.95, 0.0)
            ev_sc3.set_facecolors(rgba)
            ev_sc3.set_edgecolors(np.where(past[:, None], to_rgba(c["bg"]), (0, 0, 0, 0)))
            ev_sc3.set_sizes(26 * (1 + 3 * pop))
            ax3.view_init(elev=22, azim=-60 + 360.0 * fi / n_frames)

            # fingerprints and tallies
            for i, o in enumerate(opps):
                on, means = run[o]
                n = int(np.searchsorted(on, T, side="right"))
                bars[i].set_width(n)
                bar_txt[i].set_position((n + nmax * 0.04, yy[i]))
                bar_txt[i].set_text(str(n) if n else "")
                if o in fp_axes:
                    a_, img, ttl, nt = fp_axes[o]
                    img.set_data(means[n - 1] if n else np.zeros(resp.shape[1:]))
                    alpha = 1.0 if n >= FP_MIN_N else 0.35
                    img.set_alpha(alpha)
                    ttl.set_alpha(alpha)
                    nt.set_text(f"n={n}")

            lt = pd.Timestamp(FR["unix"][fi], unit="s", tz="UTC").tz_convert(TZ)
            clock.set_text(lt.strftime("%H:%M:%S"))
            el = T - t0
            elapsed.set_text(f"{int(el // 3600)}:{int(el % 3600 // 60):02d} into the {span}  ·  "
                             f"{int(past.sum())} encounters so far")

            fig.canvas.draw()
            rgba_img = np.asarray(fig.canvas.buffer_rgba())
            bgr = cv2.cvtColor(rgba_img, cv2.COLOR_RGBA2BGR)
            if writer is None:
                still = out.with_name(f"{out.stem}_frame{fi:04d}.png")
                still.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(still), bgr)
                print(f"  wrote {still}", flush=True)
                continue
            writer.write(bgr)
            if fi % 100 == 0:
                print(f"  frame {fi}/{len(sched)}", flush=True)
    finally:
        if writer is not None:
            writer.release()
        plt.close(fig)
    if not preview:
        print(f"wrote {out}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--animal", default="631")
    p.add_argument("--session", default="20251216_094334")
    p.add_argument("--config_path", default=None)
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--speed", type=float, default=200.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--wall", default=None, metavar="HH:MM-HH:MM",
                   help="local wall-clock window, e.g. 09:55-10:50 (overrides --hours/--t-start)")
    p.add_argument("--t-start", type=float, default=None,
                   help="ephys s; default: the first spike of the quality units")
    p.add_argument("--stage", choices=["prepare", "render", "all"], default="all")
    p.add_argument("--refresh", action="store_true", help="re-run prepare even if cached")
    p.add_argument("--preview", default=None, metavar="I,J,...",
                   help="write PNG stills of these output frames and stop")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--codec", choices=["mp4v", "avc1"], default="mp4v")
    p.add_argument("--trail-s", type=float, default=TRAIL_S)
    p.add_argument("--theme", choices=sorted(THEMES), default="dark")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    prep = _cache_path(a.animal, a.session, a.hours, a.speed, a.fps, a.wall)
    if a.stage in ("prepare", "all") and (a.refresh or not prep.exists() or a.stage == "prepare"):
        prepare(a.animal, a.session, a.hours, a.speed, a.fps, a.config_path, a.t_start, a.wall)
    if a.stage in ("render", "all"):
        if not prep.exists():
            raise SystemExit(f"no prepared cache at {prep}; run --stage prepare first")
        tag = f"_{a.wall.replace(':', '')}" if a.wall else ""
        tag += "" if a.theme == "dark" else f"_{a.theme}"
        out = a.out or OUT / f"{_rat(a.animal)}_{a.session}_arena{tag}_{a.speed:g}x.mp4"
        preview = [int(x) for x in a.preview.split(",")] if a.preview else None
        render(prep, out, preview, a.max_frames, a.codec, a.trail_s, a.theme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
