"""Disk cache of what the explore view draws, so a revisited session opens fast.

The explore view (``gui/interactive_app.py``) needs, per ``(session, animal)``:

- the rastermap image and its ``[t0, t1]`` span,
- the PCA trajectory (scores, bin centres, explained variance) — the fit
  depends only on the spikes and the bin size, never on the behaviour type,
- the behavioural events, already synchronised to the ephys clock.

Producing those takes the full pipeline (path resolution, Kilosort load, DIO
sync, quality filter, rastermap fit, PCA). This module computes them in one
place and pickles them to ``.gui_cache/explore/``, **only at the default bin
sizes** (one entry per session/animal, bounded disk use). The app shows a cache
hit immediately and then loads the full data in the background; the background
load compares :func:`source_signature` against the cached one and recomputes
when the Kilosort output or the event files changed.

Nothing here imports Panel.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import zscore
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

# v2: the default quality filter tightened to max_cv_isi=5 (B4), changing the cells shown.
EXPLORE_CACHE_VERSION = 2
CACHE_DIR = Path(__file__).resolve().parent.parent / ".gui_cache" / "explore"

#: Bump when the cached trajectory's shape changes (2: every tracking format kept;
#: 3: APT re-exported as solution_keypoints.csv for all 322 chunks, so a v2
#: trajectory may lack APT chunks that are now found).
TRAJECTORY_VERSION = 3

#: The bin sizes the explore sliders start at; only these are cached.
DEFAULT_RASTER_BIN = 1.0
DEFAULT_PCA_BIN = 0.5
#: Gaussian sigma (s) applied to the binned rates before the PCA; 0 = off.
#: Views cached before smoothing existed hold an unsmoothed PCA. They still load
#: (the rastermap in them is the slow part), and the app refits the PCA once the
#: spikes are in and writes it back with :func:`update_cached_pca`.
DEFAULT_PCA_SMOOTH = 1.0

#: Kilosort outputs whose change invalidates a cached view. ``kilosort_*.pkl``
#: is itself a cache of these, so it is deliberately not part of the signature.
_KILOSORT_SOURCES = ("spike_times.npy", "spike_clusters.npy", "cluster_info.tsv",
                     "cluster_group.tsv", "cluster_KSLabel.tsv")


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def quality_indices(ks_data) -> list:
    """Indices into ``spike_times_by_cell`` of cells passing the default quality filter."""
    passed = set(ks_data.filter_cells_by_firing_patterns()["passed_clusters"])
    return [i for i, cid in enumerate(ks_data.ks_ids) if cid in passed]


def compute_spike_matrix(ks_data, indices, t0, t1, bin_size_s):
    """``(len(indices), n_bins)`` firing-rate matrix for the given cells."""
    edges = np.arange(t0, t1 + bin_size_s, bin_size_s)
    mat = np.zeros((len(indices), len(edges) - 1), dtype=np.float64)
    for row, ci in enumerate(indices):
        counts, _ = np.histogram(ks_data.spike_times_by_cell[ci], bins=edges)
        mat[row] = counts / bin_size_s
    return mat


def fit_rastermap(fr_matrix):
    """Rastermap display image (float64, C-order — what Bokeh's image glyph needs)."""
    from rastermap import Rastermap
    n_cells = fr_matrix.shape[0]
    model = Rastermap(
        n_PCs=min(200, n_cells - 1),
        n_clusters=min(100, max(4, n_cells // 4)),
        normalize=True,
        mean_time=True,
        verbose=False,
        verbose_sorting=False,
    )
    model.fit(fr_matrix)
    # [::-1] gives negative strides — Bokeh image glyph requires C-contiguous float64
    return np.ascontiguousarray(
        np.nan_to_num(model.X_embedding[::-1, :], nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float64,
    )


def fit_pca_trajectory(ks_data, pca_bin, t0, t1,
                       smooth_s: float = DEFAULT_PCA_SMOOTH) -> Optional[Dict[str, np.ndarray]]:
    """3-component PCA of z-scored quality-cell rates over the whole recording.

    ``smooth_s`` > 0 Gaussian-smooths each cell's binned rate along time (sigma
    in seconds, ``smooth_s / pca_bin`` bins, reflect at the edges) *before* the
    z-score and the fit, as ``MultiAnimalSession.get_common_binned_rates`` does.
    So the PC axes are fitted to the smoothed activity, not merely a blurred
    plot of the unsmoothed trajectory.

    Behaviour-independent, so it is computed once per (session, animal, bin,
    smoothing) and the event markers are laid on top later. ``None`` for < 3 cells.
    """
    spks, bin_centers = ks_data.bin_spike_times(
        bin_size_sec=pca_bin, t_start=t0, t_end=t1, filtered_only=True,
    )
    if spks.shape[0] < 3:
        return None
    rates = np.asarray(spks, dtype=np.float64)
    if smooth_s > 0:
        rates = gaussian_filter1d(rates, sigma=smooth_s / pca_bin, axis=1, mode="reflect")
    X = np.nan_to_num(zscore(rates, axis=1), nan=0.0)
    pca = PCA(n_components=3)
    return {
        "scores": pca.fit_transform(X.T),          # (n_bins, 3)
        "bin_centers": bin_centers,
        "var_explained": pca.explained_variance_ratio_,
        "pca_bin": float(pca_bin),
        "smooth_s": float(smooth_s),
    }


def pca_smoothing(pca: Optional[Dict[str, Any]]) -> float:
    """The smoothing a fitted trajectory used; cached views from before it existed had none."""
    return float(pca.get("smooth_s", 0.0)) if pca else DEFAULT_PCA_SMOOTH


def is_default_pca(pca: Optional[Dict[str, Any]]) -> bool:
    """Whether a fitted trajectory was made at the default PCA bin and smoothing."""
    return (pca is not None
            and abs(pca["pca_bin"] - DEFAULT_PCA_BIN) < 1e-9
            and abs(pca_smoothing(pca) - DEFAULT_PCA_SMOOTH) < 1e-9)


#: CEBRA fit defaults. Only these are cached (one entry per session/animal).
DEFAULT_CEBRA_BIN = 0.5
DEFAULT_CEBRA_ITERATIONS = 2000
DEFAULT_CEBRA_SEED = 0
CEBRA_INSTALL_HINT = "CEBRA is not installed. Install it with: pip install cebra"


def cebra_available() -> bool:
    """True if ``cebra`` is importable. Uses ``find_spec`` so torch is not imported."""
    import importlib.util
    return importlib.util.find_spec("cebra") is not None


def cebra_params(bin_size: float, max_iterations: int, seed: int,
                 mode: str = "time", tracking: Optional[str] = None) -> Dict[str, Any]:
    """The parameters that define a CEBRA fit; a cached fit is reused only if these match.

    Time fits carry exactly the three base keys (so fits cached before the
    position variant existed still match); position fits add ``mode`` and the
    tracking format whose (x, y) supervised them.
    """
    params = {"bin": float(bin_size), "max_iterations": int(max_iterations), "seed": int(seed)}
    if mode != "time":
        params.update(mode=mode, tracking=tracking)
    return params


def _zscored_binned_rates(ks_data, bin_size, t0, t1):
    """z-scored ``(n_bins, n_cells)`` rates and bin centres, or ``(None, None)`` for < 3 cells."""
    spks, bin_centers = ks_data.bin_spike_times(
        bin_size_sec=bin_size, t_start=t0, t_end=t1, filtered_only=True,
    )
    if spks.shape[0] < 3:
        return None, None
    return np.nan_to_num(zscore(spks, axis=1), nan=0.0).T, bin_centers


def _run_cebra(X, bin_centers, params, *, labels=None, fit_mask=None,
               output_dim=3, architecture="offset10-model") -> Dict[str, Any]:
    """Fit CEBRA and embed every bin.

    ``labels is None`` -> CEBRA-Time. Otherwise CEBRA-Behavior on the
    ``fit_mask`` bins, whose rows of ``labels`` are the supervision; the model
    then embeds *all* bins from neural activity alone. Float labels are
    continuous (``time_delta``); integer labels are discrete classes, for which
    CEBRA picks its discrete sampler (no ``conditional``). A ``(continuous,
    discrete)`` tuple trains on both at once (``time_delta``).
    """
    import cebra
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(params["seed"])     # CEBRA.__init__ takes no seed argument
    except ImportError:
        device = "cpu"
    np.random.seed(params["seed"])
    label_args = () if labels is None else (labels if isinstance(labels, tuple) else (labels,))
    discrete = len(label_args) == 1 and np.issubdtype(np.asarray(label_args[0]).dtype, np.integer)
    n_fit = len(X) if fit_mask is None else int(np.sum(fit_mask))
    model = cebra.CEBRA(
        model_architecture=architecture,
        output_dimension=output_dim,
        conditional=None if discrete else ("time" if labels is None else "time_delta"),
        temperature_mode="auto",
        max_iterations=params["max_iterations"],
        batch_size=min(512, max(32, n_fit)),
        learning_rate=3e-4,
        device=device,
        verbose=False,
    )
    if labels is None:
        model.fit(X)
    else:
        model.fit(X[fit_mask], *label_args)
    try:                                   # loss history is informational only
        loss = model.state_dict_["loss"]
    except Exception:
        loss = None
    return {
        "scores": np.asarray(model.transform(X), dtype=np.float64),   # (n_bins, output_dim)
        "bin_centers": bin_centers,
        "params": params,
        "device": device,
        "loss_final": float(loss[-1]) if loss is not None and len(loss) else None,
        "cebra_version": getattr(cebra, "__version__", None),
    }


def fit_cebra_embedding(ks_data, bin_size: float, t0: float, t1: float, *,
                        max_iterations: int = DEFAULT_CEBRA_ITERATIONS,
                        output_dim: int = 3,
                        seed: int = DEFAULT_CEBRA_SEED) -> Optional[Dict[str, Any]]:
    """CEBRA-Time embedding of z-scored quality-cell rates (unsupervised).

    Same input as :func:`fit_pca_trajectory`. CEBRA has no explained-variance
    notion, and the embedding's axes and orientation depend on the seed and
    iteration count, so those are returned for display. ``None`` for < 3 cells.
    """
    if not cebra_available():
        raise ImportError(CEBRA_INSTALL_HINT)
    X, bin_centers = _zscored_binned_rates(ks_data, bin_size, t0, t1)
    if X is None:
        return None
    return _run_cebra(X, bin_centers, cebra_params(bin_size, max_iterations, seed),
                      output_dim=output_dim)


#: Fewest tracked bins a position-supervised fit is allowed to run on.
MIN_POSITION_BINS = 200


def _tracked_xy(traj, bin_centers, max_gap: float):
    """``(tracked, xy)``: which bins have a tracked frame within ``max_gap`` seconds, and
    the linearly interpolated (x, y) (pixels) at those bins. ``(None, None)`` if ``traj``
    has fewer than 2 frames."""
    if traj is None:
        return None, None
    t = np.asarray(traj["t"], dtype=float)
    if len(t) < 2:
        return None, None
    nearest = np.clip(np.searchsorted(t, bin_centers), 1, len(t) - 1)
    gap = np.minimum(np.abs(t[nearest] - bin_centers), np.abs(t[nearest - 1] - bin_centers))
    tracked = gap <= max_gap
    xy = np.column_stack([np.interp(bin_centers[tracked], t, np.asarray(traj[k], dtype=float))
                          for k in ("x", "y")])
    return tracked, xy


def _zscore_xy(xy):
    """Per-axis z-score (a constant axis becomes 0), so the pixel scale does not matter."""
    sd = xy.std(axis=0)
    return np.nan_to_num((xy - xy.mean(axis=0)) / np.where(sd > 0, sd, 1.0))


def fit_cebra_position_embedding(ks_data, traj, bin_size: float, t0: float, t1: float, *,
                                 max_iterations: int = DEFAULT_CEBRA_ITERATIONS,
                                 output_dim: int = 3, seed: int = DEFAULT_CEBRA_SEED,
                                 max_gap: float = 1.0) -> Optional[Dict[str, Any]]:
    """CEBRA-Behavior supervised by the focal animal's (x, y) position.

    ``traj`` is one tracking format's ``{t, x, y, format}`` on the ephys clock
    (pixels). Position is linearly interpolated to the bin centres, and only
    bins with a tracked frame within ``max_gap`` seconds supervise the fit; the
    labels are z-scored per axis so the pixel scale (which differs between the
    APT and manual formats) does not matter. Every bin is then embedded from
    its neural activity alone, tracked or not. Dropping untracked bins makes the
    training samples non-contiguous at gaps, so windows spanning a gap are
    slightly contaminated. ``None`` for < 3 cells or < ``MIN_POSITION_BINS``
    tracked bins.
    """
    if not cebra_available():
        raise ImportError(CEBRA_INSTALL_HINT)
    X, bin_centers = _zscored_binned_rates(ks_data, bin_size, t0, t1)
    if X is None:
        return None
    tracked, xy = _tracked_xy(traj, bin_centers, max_gap)
    if tracked is None or int(tracked.sum()) < MIN_POSITION_BINS:
        return None
    xy = _zscore_xy(xy)
    fit = _run_cebra(X, bin_centers,
                     cebra_params(bin_size, max_iterations, seed, "position",
                                  traj.get("format")),
                     labels=xy.astype(np.float32), fit_mask=tracked, output_dim=output_dim)
    fit["n_tracked_bins"] = int(tracked.sum())
    return fit


#: CEBRA-events: bins from ``onset + w0`` to ``onset + w1`` carry the event's opponent.
DEFAULT_EVENTS_BEHAVIOR = "EC"
DEFAULT_EVENTS_MIN = 10          # the dashboard's "Min events / opponent" default
EVENTS_WINDOW = (0.0, 2.0)
#: Fewest labelled bins (and classes) an events fit is allowed to run on.
MIN_EVENT_BINS = 40


def cebra_events_params(bin_size: float, max_iterations: int, seed: int, behavior: str,
                        min_events: int, window=EVENTS_WINDOW) -> Dict[str, Any]:
    """Parameters of a CEBRA fit supervised by opponent labels around event onsets."""
    params = cebra_params(bin_size, max_iterations, seed)
    params.update(mode="events", behavior=str(behavior), min_events=int(min_events),
                  window=(float(window[0]), float(window[1])))
    return params


def event_bin_labels(bin_centers, onsets, classes, window=EVENTS_WINDOW) -> np.ndarray:
    """Per-bin class for event windows: ``classes[i] + 1`` for bins whose centre lies
    in ``[onsets[i] + window[0], onsets[i] + window[1]]``, 0 elsewhere. Where windows
    overlap the later onset wins."""
    bin_centers = np.asarray(bin_centers, dtype=float)
    labels = np.zeros(len(bin_centers), dtype=np.int64)
    for i in np.argsort(onsets, kind="stable"):
        a = np.searchsorted(bin_centers, onsets[i] + window[0], side="left")
        b = np.searchsorted(bin_centers, onsets[i] + window[1], side="right")
        labels[a:b] = int(classes[i]) + 1
    return labels


def _event_window_labels(events, animal_id, behavior_type, min_events, bin_centers, window):
    """``(labels, opponent_names, onsets)`` for the focal animal's events, or ``None`` if
    there are none (or ``extract_opponent_labels`` finds nothing). ``labels`` is
    :func:`event_bin_labels` over ``bin_centers``; class ``c`` is ``names[c - 1]``."""
    if events is None:
        return None
    try:
        starts, _, opponents = events.extract_opponent_labels(
            animal_of_interest=animal_id, behavior_type=behavior_type,
            min_events_per_class=int(min_events))
    except Exception:
        return None
    starts = np.asarray(starts, dtype=float)
    opponents = np.asarray(opponents)
    ok = np.isfinite(starts)
    starts, opponents = starts[ok], opponents[ok]
    if len(starts) == 0:
        return None
    names, classes = np.unique(opponents, return_inverse=True)
    return event_bin_labels(bin_centers, starts, classes, window), names, starts


def fit_cebra_events_embedding(ks_data, events, animal_id: str, behavior_type: str,
                               bin_size: float, t0: float, t1: float, *,
                               min_events: int = DEFAULT_EVENTS_MIN,
                               window=EVENTS_WINDOW,
                               max_iterations: int = DEFAULT_CEBRA_ITERATIONS,
                               output_dim: int = 3,
                               seed: int = DEFAULT_CEBRA_SEED) -> Optional[Dict[str, Any]]:
    """CEBRA-Behavior with the opponent as a discrete label around each event onset.

    Events are the focal animal's ``behavior_type`` events with at least
    ``min_events`` per opponent (``extract_opponent_labels``). Bins within
    ``window`` seconds of an onset take that event's opponent as their class; only
    those bins supervise the fit, and every bin is then embedded from its neural
    activity alone. The one-timestep network (``offset1-model``) is used because
    the labelled bins are a few per event, so a 10-step window over them would
    span unrelated events. ``None`` for < 3 cells, < 2 opponents or fewer than
    ``MIN_EVENT_BINS`` labelled bins.
    """
    if not cebra_available():
        raise ImportError(CEBRA_INSTALL_HINT)
    X, bin_centers = _zscored_binned_rates(ks_data, bin_size, t0, t1)
    if X is None:
        return None
    lab = _event_window_labels(events, animal_id, behavior_type, min_events, bin_centers, window)
    if lab is None:
        return None
    labels, names, starts = lab
    fit_mask = labels > 0
    if int(fit_mask.sum()) < MIN_EVENT_BINS:
        return None
    present, y = np.unique(labels[fit_mask], return_inverse=True)   # contiguous 0..k-1
    if len(present) < 2:
        return None
    fit = _run_cebra(
        X, bin_centers,
        cebra_events_params(bin_size, max_iterations, seed, behavior_type, min_events, window),
        labels=y.astype(np.int64), fit_mask=fit_mask, output_dim=output_dim,
        architecture="offset1-model")
    fit["n_events"] = int(len(starts))
    fit["n_labeled_bins"] = int(fit_mask.sum())
    fit["opponents"] = [str(names[c - 1]) for c in present]
    return fit


def cebra_events_position_params(bin_size: float, max_iterations: int, seed: int,
                                 behavior: str, min_events: int, tracking: Optional[str],
                                 window=EVENTS_WINDOW) -> Dict[str, Any]:
    """Parameters of a CEBRA fit on opponent labels *and* (x, y) around event onsets."""
    params = cebra_events_params(bin_size, max_iterations, seed, behavior, min_events, window)
    params.update(mode="events_position", tracking=tracking)
    return params


def fit_cebra_events_position_embedding(ks_data, events, traj, animal_id: str,
                                        behavior_type: str, bin_size: float, t0: float,
                                        t1: float, *, min_events: int = DEFAULT_EVENTS_MIN,
                                        window=EVENTS_WINDOW,
                                        max_iterations: int = DEFAULT_CEBRA_ITERATIONS,
                                        output_dim: int = 3, seed: int = DEFAULT_CEBRA_SEED,
                                        max_gap: float = 1.0) -> Optional[Dict[str, Any]]:
    """CEBRA-Behavior on the opponent (discrete) *and* the focal animal's (x, y) (continuous).

    As :func:`fit_cebra_events_embedding`, but a bin must also have a tracked frame within
    ``max_gap`` seconds to supervise the fit, and it carries its z-scored (x, y) next to
    the opponent. CEBRA then pulls together bins of the same opponent that are also close
    in space. Only events inside the tracked stretch contribute. Every bin is embedded
    from its neural activity alone. ``None`` for < 3 cells, no tracking, < 2 opponents or
    fewer than ``MIN_EVENT_BINS`` labelled, tracked bins.
    """
    if not cebra_available():
        raise ImportError(CEBRA_INSTALL_HINT)
    X, bin_centers = _zscored_binned_rates(ks_data, bin_size, t0, t1)
    if X is None:
        return None
    tracked, xy = _tracked_xy(traj, bin_centers, max_gap)
    lab = _event_window_labels(events, animal_id, behavior_type, min_events, bin_centers, window)
    if tracked is None or lab is None:
        return None
    labels, names, starts = lab
    fit_mask = (labels > 0) & tracked
    if int(fit_mask.sum()) < MIN_EVENT_BINS:
        return None
    present, y = np.unique(labels[fit_mask], return_inverse=True)
    if len(present) < 2:
        return None
    xy_fit = _zscore_xy(xy[fit_mask[tracked]]).astype(np.float32)   # xy is on tracked bins only
    fit = _run_cebra(
        X, bin_centers,
        cebra_events_position_params(bin_size, max_iterations, seed, behavior_type, min_events,
                                     traj.get("format"), window),
        labels=(xy_fit, y.astype(np.int64)), fit_mask=fit_mask, output_dim=output_dim,
        architecture="offset1-model")
    # Events that actually contributed: at least one tracked, labelled bin in their window.
    csum = np.r_[0, np.cumsum(fit_mask)]
    lo = np.searchsorted(bin_centers, starts + window[0], side="left")
    hi = np.searchsorted(bin_centers, starts + window[1], side="right")
    fit["n_events"] = int(np.sum(csum[hi] - csum[lo] > 0))
    fit["n_labeled_bins"] = int(fit_mask.sum())
    fit["opponents"] = [str(names[c - 1]) for c in present]
    return fit


#: UMAP fit defaults. Only these are cached (one entry per session/animal).
DEFAULT_UMAP_BIN = 0.5
DEFAULT_UMAP_NEIGHBORS = 30
DEFAULT_UMAP_MIN_DIST = 0.1
DEFAULT_UMAP_SEED = 0
UMAP_INSTALL_HINT = "UMAP is not installed. Install it with: pip install umap-learn"


def umap_available() -> bool:
    """True if ``umap`` is importable. Uses ``find_spec`` so numba is not imported."""
    import importlib.util
    return importlib.util.find_spec("umap") is not None


def umap_params(bin_size: float, n_neighbors: int, min_dist: float, seed: int) -> Dict[str, Any]:
    """The parameters that define a UMAP fit; a cached fit is reused only if these match."""
    return {"mode": "umap", "bin": float(bin_size), "n_neighbors": int(n_neighbors),
            "min_dist": float(min_dist), "seed": int(seed)}


def fit_umap_embedding(ks_data, bin_size: float, t0: float, t1: float, *,
                       n_neighbors: int = DEFAULT_UMAP_NEIGHBORS,
                       min_dist: float = DEFAULT_UMAP_MIN_DIST,
                       output_dim: int = 3,
                       seed: int = DEFAULT_UMAP_SEED) -> Optional[Dict[str, Any]]:
    """UMAP embedding of the same z-scored binned rates PCA and CEBRA use.

    Unsupervised and time-blind (neighbours are found in rate space, not along
    time). Setting ``random_state`` makes the layout reproducible but runs UMAP
    single-threaded, which is slower. Like CEBRA, the axes and the global
    arrangement of clusters mean little; the neighbourhood structure is what to read.
    ``None`` for < 3 cells or too few bins for ``n_neighbors``.
    """
    if not umap_available():
        raise ImportError(UMAP_INSTALL_HINT)
    X, bin_centers = _zscored_binned_rates(ks_data, bin_size, t0, t1)
    if X is None or len(X) <= max(int(n_neighbors), output_dim + 1):
        return None
    import umap
    reducer = umap.UMAP(n_components=output_dim, n_neighbors=int(n_neighbors),
                        min_dist=float(min_dist), metric="euclidean",
                        random_state=int(seed))
    return {
        "scores": np.asarray(reducer.fit_transform(X), dtype=np.float64),   # (n_bins, output_dim)
        "bin_centers": bin_centers,
        "params": umap_params(bin_size, n_neighbors, min_dist, seed),
        "umap_version": getattr(umap, "__version__", None),
    }


def compute_view_products(ks_data, raster_bin: float, pca_bin: float,
                          pca_smooth: float = DEFAULT_PCA_SMOOTH) -> Dict[str, Any]:
    """Rastermap image, its span and the PCA trajectory for one loaded session."""
    indices = quality_indices(ks_data)
    if not indices:
        raise ValueError("no cells pass the quality filter")
    spikes = np.concatenate([ks_data.spike_times_by_cell[i] for i in indices])
    t0, t1 = float(spikes.min()), float(spikes.max())
    raster = fit_rastermap(compute_spike_matrix(ks_data, indices, t0, t1, raster_bin))
    return {
        "raster_img": raster,
        "raster_bin": float(raster_bin),
        "t0": t0,
        "t1": t1,
        "pca": fit_pca_trajectory(ks_data, pca_bin, t0, t1, pca_smooth),
    }


# ---------------------------------------------------------------------------
# Focal animal's trajectory
# ---------------------------------------------------------------------------

#: An APT chunk directory is ``<cohort>_<YYYYMMDD>_<HHMM>``, 30 min long.
_APT_CHUNK_RE = re.compile(r"(20\d{6})_(\d{4})(?!\d)")
_APT_CHUNK_SECONDS = 30 * 60


def _apt_chunk_epoch_span(path: Path):
    """Wall-clock span of an APT export (either generation) from its directory name, or None."""
    for part in (path.parent.name, path.parent.parent.name):
        m = _APT_CHUNK_RE.search(part)
        if m:
            t0 = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M").timestamp()
            return t0, t0 + _APT_CHUNK_SECONDS
    return None


def load_focal_trajectory(tracking_files: Sequence[Path], sync, animal_id: str,
                          t0: float, t1: float) -> Optional[Dict[str, Any]]:
    """The focal animal's ``(t, x, y)`` within ``[t0, t1]`` (ephys s), in pixels.

    Goes through :func:`video.tracking_import.resolve_tracking_on_ephys_clock`,
    the one place tracking↔ephys conversion lives. Two tracking formats exist
    and their pixel spaces differ (the manual export's source video is
    2148×1064, APT's is 4500×2050 and differently cropped), so they are never
    mixed: each format is returned separately, and ``default`` names the one
    with the most in-window frames for this animal. Positions stay in
    pixels — ``pixels_per_cm`` is calibrated for one format only (CLAUDE.md).

    APT chunks whose directory time cannot overlap the window are skipped
    before loading (each is a ~100 MB CSV on the share).
    """
    from ingestion.data_paths import is_apt_tracking_file
    from video.tracking_import import (TRACKING_FORMAT_APT_TQT, is_apt_format,
                                       load_tracking_data, resolve_tracking_on_ephys_clock)

    bare = animal_id[3:] if animal_id.startswith("rat") else animal_id
    by_format: Dict[str, list] = {}
    for path in map(Path, tracking_files):
        if is_apt_tracking_file(path):
            span = _apt_chunk_epoch_span(path)
            if span is not None:
                a, b = sync.convert_behavior_to_ephys(np.array(span))
                if b < t0 or a > t1:
                    continue
        elif path.suffix.lower() not in (".csv", ".tsv"):
            continue
        try:
            tracking = load_tracking_data(path)
            resolved = resolve_tracking_on_ephys_clock(
                tracking, sync, [animal_id, bare], t_start_ephys=t0, t_end_ephys=t1)
        except Exception as exc:
            logger.warning("skipping tracking file %s: %s", path, exc)
            continue
        df = resolved.get(animal_id)
        if df is None or df.empty:
            df = resolved.get(bare)
        if df is None or df.empty:
            continue
        # Both APT generations share one pixel space, so they group under one
        # key; it stays "apt_tqt" because that string is part of cached CEBRA
        # fit keys, which a rename would orphan.
        key = TRACKING_FORMAT_APT_TQT if is_apt_format(tracking.tracking_format)             else tracking.tracking_format
        by_format.setdefault(key, []).append(df[["t", "x", "y"]])

    if not by_format:
        return None
    formats = {}
    for fmt, frames in by_format.items():
        df = (pd.concat(frames, ignore_index=True)
              .sort_values("t").drop_duplicates("t").reset_index(drop=True))
        formats[fmt] = {"t": df["t"].to_numpy(), "x": df["x"].to_numpy(),
                        "y": df["y"].to_numpy(), "n_files": len(frames)}
    return {
        "formats": formats,
        # Default: the source with the most in-window frames for this animal.
        "default": max(formats, key=lambda k: len(formats[k]["t"])),
    }


def trajectory_formats(trajectory: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """``{format: {t, x, y}}`` for any cached trajectory, including the
    single-format shape written before sources became selectable."""
    if not trajectory:
        return {}
    if "formats" in trajectory:
        return trajectory["formats"]
    return {trajectory["format"]: trajectory}


# ---------------------------------------------------------------------------
# Signature + disk cache
# ---------------------------------------------------------------------------

def _stat(path: Path):
    try:
        st = path.stat()
        return [path.name, int(st.st_size), float(st.st_mtime)]
    except OSError:
        return [path.name, None, None]


def source_signature(kilosort_path: Optional[Path], event_files: Sequence[Path]) -> str:
    """Hash of the inputs a cached view was computed from (stats only, no reads)."""
    ks = Path(kilosort_path) if kilosort_path else None
    payload = {
        "v": EXPLORE_CACHE_VERSION,
        "kilosort": [_stat(ks / name) for name in _KILOSORT_SOURCES] if ks else None,
        "events": sorted(_stat(Path(f)) for f in event_files),
    }
    return hashlib.sha256(json.dumps(payload, default=str).encode()).hexdigest()[:16]


def tracking_signature(tracking_files: Sequence[Path]) -> str:
    """Hash of the tracking files a cached trajectory came from (stats only)."""
    payload = {"v": EXPLORE_CACHE_VERSION, "trajectory_v": TRAJECTORY_VERSION,
               "files": sorted(str(Path(f)) + repr(_stat(Path(f))[1:]) for f in tracking_files)}
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


def update_cached_trajectory(cohort: str, session_id: str, animal_id: str,
                             trajectory: Optional[Dict[str, Any]], signature: str) -> bool:
    """Add/replace the trajectory in an existing cache entry (no-op if none)."""
    path = cache_path(cohort, session_id, animal_id)
    if not path.exists():
        return False
    try:
        with open(path, "rb") as fh:
            entry = pickle.load(fh)
    except Exception:
        return False
    entry["trajectory"] = trajectory
    entry["tracking_signature"] = signature
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return True


def update_cached_pca(cohort: str, session_id: str, animal_id: str,
                      pca: Optional[Dict[str, Any]], signature: str) -> bool:
    """Replace the PCA trajectory in an existing cache entry.

    For entries written before the default smoothing changed: the app refits
    once the spikes are loaded and stores the result here, so the next visit
    draws the right trajectory at once. No-op unless ``pca`` is at the default
    bin and smoothing, and the entry was computed from the same sources
    (``signature``), so a newer entry is never overwritten with an older fit.
    """
    if not is_default_pca(pca):
        return False
    path = cache_path(cohort, session_id, animal_id)
    if not path.exists():
        return False
    try:
        with open(path, "rb") as fh:
            entry = pickle.load(fh)
    except Exception:
        return False
    if entry.get("signature") != signature:
        return False
    entry["pca"] = pca
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return True


#: Cache-entry keys: the time fit keeps its original key, so older entries still load.
CEBRA_KEYS = {"time": "cebra", "position": "cebra_position", "events": "cebra_events",
              "events_position": "cebra_events_position"}


def _update_entry(cohort: str, session_id: str, animal_id: str, key: str,
                  fit: Dict[str, Any], signature: str) -> bool:
    """Store ``fit`` (and the signature it came from) under ``key`` in an existing
    cache entry. No-op if there is no entry."""
    path = cache_path(cohort, session_id, animal_id)
    if not path.exists():
        return False
    try:
        with open(path, "rb") as fh:
            entry = pickle.load(fh)
    except Exception:
        return False
    entry[key] = fit
    entry[key + "_signature"] = signature
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return True


def update_cached_cebra(cohort: str, session_id: str, animal_id: str,
                        cebra_fit: Dict[str, Any], signature: str) -> bool:
    """Add/replace a CEBRA fit in an existing cache entry (no-op if none, or if the
    fit was not made with the default bin / iterations / seed). The fit's own
    ``params['mode']`` picks the slot; ``signature`` is what it was computed from
    (for a position fit, the source and tracking signatures together)."""
    if cebra_fit is None:
        return False
    p = cebra_fit["params"]
    if (p["bin"], p["max_iterations"], p["seed"]) != (
            DEFAULT_CEBRA_BIN, DEFAULT_CEBRA_ITERATIONS, DEFAULT_CEBRA_SEED):
        return False
    if p.get("mode") in ("events", "events_position") and (
            p["behavior"], p["min_events"], tuple(p["window"])) != (
            DEFAULT_EVENTS_BEHAVIOR, DEFAULT_EVENTS_MIN, EVENTS_WINDOW):
        return False
    return _update_entry(cohort, session_id, animal_id,
                         CEBRA_KEYS[p.get("mode", "time")], cebra_fit, signature)


def cached_cebra(entry: Optional[Dict[str, Any]], signature: str,
                 params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The entry's CEBRA fit for ``params`` (whose ``mode`` picks the slot) if it
    came from these sources and parameters."""
    if not entry:
        return None
    key = CEBRA_KEYS[params.get("mode", "time")]
    fit = entry.get(key)
    if fit is None or entry.get(key + "_signature") != signature or fit.get("params") != params:
        return None
    return fit


def update_cached_umap(cohort: str, session_id: str, animal_id: str,
                       umap_fit: Dict[str, Any], signature: str) -> bool:
    """Add/replace the UMAP fit in an existing cache entry (no-op if none, or if the
    fit was not made with the default bin / neighbours / min_dist / seed)."""
    if umap_fit is None or umap_fit["params"] != umap_params(
            DEFAULT_UMAP_BIN, DEFAULT_UMAP_NEIGHBORS, DEFAULT_UMAP_MIN_DIST,
            DEFAULT_UMAP_SEED):
        return False
    return _update_entry(cohort, session_id, animal_id, "umap", umap_fit, signature)


def cached_umap(entry: Optional[Dict[str, Any]], signature: str,
                params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The entry's UMAP fit if it came from these sources and parameters."""
    if not entry:
        return None
    fit = entry.get("umap")
    if fit is None or entry.get("umap_signature") != signature or fit.get("params") != params:
        return None
    return fit


def _safe(part: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(part))


def cache_path(cohort: str, session_id: str, animal_id: str) -> Path:
    return CACHE_DIR / f"{_safe(cohort)}__{_safe(session_id)}__{_safe(animal_id)}.pkl"


def is_default_bins(raster_bin: float, pca_bin: float,
                    pca_smooth: float = DEFAULT_PCA_SMOOTH) -> bool:
    """Whether these view settings are the cached ones (bins and PCA smoothing)."""
    return (abs(raster_bin - DEFAULT_RASTER_BIN) < 1e-9
            and abs(pca_bin - DEFAULT_PCA_BIN) < 1e-9
            and abs(pca_smooth - DEFAULT_PCA_SMOOTH) < 1e-9)


def save_view_cache(cohort: str, session_id: str, animal_id: str,
                    products: Dict[str, Any], events, signature: str) -> Optional[Path]:
    """Persist a computed view. Silently skips non-default bin sizes."""
    pca = products.get("pca")
    if not is_default_bins(products["raster_bin"], pca["pca_bin"] if pca else DEFAULT_PCA_BIN,
                           pca_smoothing(pca)):
        return None
    entry = {
        "version": EXPLORE_CACHE_VERSION,
        "signature": signature,
        "saved_at": time.time(),
        # float32 halves the file; the app converts back to float64 for Bokeh.
        "raster_img": products["raster_img"].astype(np.float32),
        "raster_bin": products["raster_bin"],
        "t0": products["t0"],
        "t1": products["t1"],
        "pca": pca,
        "events": events,
    }
    path = cache_path(cohort, session_id, animal_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(entry, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def load_view_cache(cohort: str, session_id: str, animal_id: str) -> Optional[Dict[str, Any]]:
    """The cached view, or ``None`` if absent, unreadable or from another version."""
    path = cache_path(cohort, session_id, animal_id)
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            entry = pickle.load(fh)
    except Exception as exc:
        logger.warning("ignoring unreadable explore cache %s: %s", path, exc)
        return None
    if entry.get("version") != EXPLORE_CACHE_VERSION:
        return None
    entry["raster_img"] = np.ascontiguousarray(entry["raster_img"], dtype=np.float64)
    return entry
