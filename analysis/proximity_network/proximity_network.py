"""Pure functions behind ``run_proximity_network.py``: the rats' proximity network over days.

The network has one node per rat and one weighted edge per pair. The edge weight is the
pair's fraction of jointly tracked time spent *together*. Two rats are together when their
centres are within 1.5 body lengths, the Fig 1g definition shared with
``analysis.group_mixing_days``. Each measure below is a single number per window:

* ``group_modularity``: Newman's weighted modularity of the housing-group partition,
  with an exact null over every relabelling that keeps the group sizes
  (``modularity_null``).
* ``cross_group_share``: the share of total edge weight on between-group pairs, and
  what random mixing would give with the rats present.
* ``louvain_ari``: whether an unsupervised community split recovers the housing
  groups (adjusted Rand index).
* ``per_rat_cross_share``: each rat's share of its own edge weight that goes to the
  other group.
* ``fit_wall`` / ``side_of_wall``: the pre-merge wall, fitted as a linear separator
  between the two groups' positions.

Assumptions:
- Edge weights are fractions, not seconds, so a poorly tracked pair is not penalised.
  A pair with less than ``min_valid`` of joint tracking has *no* edge (NaN), not a zero
  edge, and is left out of every measure.
- Rats with no valid edge in a window are not nodes of that window's graph, and the
  null and the random-mixing expectation use only the rats present.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Pair = Tuple[str, str]


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------

def edge_weights(together: Mapping[Pair, float], valid: Mapping[Pair, float],
                 min_valid: float) -> Dict[Pair, float]:
    """``together / valid`` per pair, keeping only pairs with ``valid >= min_valid``."""
    out = {}
    for pair, v in valid.items():
        if v >= min_valid and v > 0:
            out[tuple(sorted(pair))] = float(together.get(pair, 0.0)) / float(v)
    return out


def weight_matrix(weights: Mapping[Pair, float], names: Optional[Sequence[str]] = None
                  ) -> Tuple[np.ndarray, List[str]]:
    """Symmetric weight matrix over ``names`` (default: every rat with an edge), NaN = no edge."""
    if names is None:
        names = sorted({r for pair in weights for r in pair})
    names = list(names)
    idx = {n: i for i, n in enumerate(names)}
    W = np.full((len(names), len(names)), np.nan)
    np.fill_diagonal(W, 0.0)
    for (a, b), w in weights.items():
        if a in idx and b in idx:
            W[idx[a], idx[b]] = W[idx[b], idx[a]] = w
    return W, names


def _present(weights: Mapping[Pair, float], groups: Mapping[str, str]) -> List[str]:
    return sorted({r for pair in weights for r in pair if r in groups})


# ---------------------------------------------------------------------------
# Modularity
# ---------------------------------------------------------------------------

def _modularity(W: np.ndarray, labels: np.ndarray) -> float:
    """Weighted modularity of the partition ``labels`` (NaN edges count as 0)."""
    A = np.nan_to_num(W, nan=0.0)
    two_m = A.sum()
    if two_m <= 0:
        return float("nan")
    k = A.sum(1)
    same = labels[:, None] == labels[None, :]
    return float(np.sum((A - np.outer(k, k) / two_m) * same) / two_m)


def group_modularity(weights: Mapping[Pair, float], groups: Mapping[str, str]) -> float:
    """Modularity of the housing-group partition over the rats present."""
    names = _present(weights, groups)
    W, names = weight_matrix(weights, names)
    return _modularity(W, np.array([groups[n] for n in names]))


def modularity_null(weights: Mapping[Pair, float], groups: Mapping[str, str]) -> Dict:
    """Exact null: modularity under every split of the present rats with the same group sizes.

    Returns ``observed``, the ``null`` array (one entry per subset, so each two-way split
    appears once per side when the groups are equal in size, which leaves every
    quantile unchanged), its 2.5/97.5 percentiles and ``p`` = fraction of the null
    ``>= observed``. The observed split is one of the enumerated ones, so ``p`` is exact
    and never 0.
    """
    names = _present(weights, groups)
    W, names = weight_matrix(weights, names)
    labels = np.array([groups[n] for n in names])
    observed = _modularity(W, labels)
    g0 = sorted(set(labels))[0]
    n0 = int(np.sum(labels == g0))
    null = []
    for subset in itertools.combinations(range(len(names)), n0):
        lab = np.ones(len(names), dtype=int)
        lab[list(subset)] = 0
        null.append(_modularity(W, lab))
    null = np.asarray(null)
    ok = np.isfinite(null)
    p = float(np.mean(null[ok] >= observed - 1e-12)) if ok.any() and np.isfinite(observed) \
        else float("nan")
    lo, hi = (np.percentile(null[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
    return {"observed": observed, "null": null, "null_lo": float(lo), "null_hi": float(hi),
            "null_mean": float(np.mean(null[ok])) if ok.any() else float("nan"),
            "p": p, "n_null": int(null.size), "n_rats": len(names)}


# ---------------------------------------------------------------------------
# Mixing
# ---------------------------------------------------------------------------

def cross_group_share(weights: Mapping[Pair, float], groups: Mapping[str, str]) -> Dict:
    """Share of total edge weight on between-group pairs, and the random-mixing value.

    ``expected`` is the share of between-group pairs among the pairs that have an edge,
    which is what the share would be if every pair spent the same fraction together.
    """
    tot = cross = 0.0
    n_pairs = n_cross = 0
    for (a, b), w in weights.items():
        if a not in groups or b not in groups or not np.isfinite(w):
            continue
        n_pairs += 1
        tot += w
        if groups[a] != groups[b]:
            cross += w
            n_cross += 1
    return {"share": cross / tot if tot > 0 else float("nan"),
            "expected": n_cross / n_pairs if n_pairs else float("nan"),
            "n_pairs": n_pairs, "n_cross_pairs": n_cross}


def per_rat_cross_share(weights: Mapping[Pair, float], groups: Mapping[str, str]
                        ) -> Dict[str, Dict[str, float]]:
    """Per rat: share of its edge weight to the other group, and the random-mixing value."""
    out = {}
    for r in _present(weights, groups):
        tot = cross = 0.0
        n = n_cross = 0
        for (a, b), w in weights.items():
            if r not in (a, b) or not np.isfinite(w):
                continue
            o = b if a == r else a
            if o not in groups:
                continue
            n += 1
            tot += w
            if groups[o] != groups[r]:
                cross += w
                n_cross += 1
        out[r] = {"share": cross / tot if tot > 0 else float("nan"),
                  "expected": n_cross / n if n else float("nan")}
    return out


def louvain_ari(weights: Mapping[Pair, float], groups: Mapping[str, str],
                n_seeds: int = 100) -> Dict:
    """Modal Louvain partition over ``n_seeds`` seeds, scored against the housing groups.

    Returns ``ari`` (adjusted Rand index; 1 = the groups recovered exactly, ~0 = unrelated),
    ``n_communities``, the ``partition`` (list of sorted name lists) and ``modal_frac``
    (fraction of seeds that gave the modal partition).
    """
    import networkx as nx
    from sklearn.metrics import adjusted_rand_score

    names = _present(weights, groups)
    G = nx.Graph()
    G.add_nodes_from(names)
    for (a, b), w in weights.items():
        if a in groups and b in groups and np.isfinite(w) and w > 0:
            G.add_edge(a, b, weight=float(w))
    if G.number_of_edges() == 0:
        return {"ari": float("nan"), "n_communities": 0, "partition": [], "modal_frac": 0.0}
    seen = Counter()
    for s in range(n_seeds):
        parts = nx.community.louvain_communities(G, weight="weight", seed=s)
        seen[frozenset(frozenset(c) for c in parts)] += 1
    modal, count = seen.most_common(1)[0]
    comm = {n: i for i, c in enumerate(sorted(modal, key=lambda c: sorted(c))) for n in c}
    ari = adjusted_rand_score([groups[n] for n in names], [comm[n] for n in names])
    return {"ari": float(ari), "n_communities": len(modal),
            "partition": sorted(sorted(c) for c in modal), "modal_frac": count / n_seeds}


def edge_correlation(a: Mapping[Pair, float], b: Mapping[Pair, float]) -> float:
    """Spearman correlation of the edge weights two windows share."""
    from scipy.stats import spearmanr
    common = sorted(set(a) & set(b))
    if len(common) < 4:
        return float("nan")
    x = np.array([a[p] for p in common])
    y = np.array([b[p] for p in common])
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


# ---------------------------------------------------------------------------
# Wall
# ---------------------------------------------------------------------------

def fit_wall(xy_a: np.ndarray, xy_b: np.ndarray) -> Dict:
    """Linear separator between two clouds of positions.

    Returns ``w`` (2,) and ``b`` with ``side = sign(xy @ w + b)`` positive for group A, plus
    the training ``accuracy`` and the per-group accuracies. Positions are standardised for
    the fit and the line is mapped back to pixels.
    """
    from sklearn.linear_model import LogisticRegression

    xy_a = np.asarray(xy_a, float)
    xy_b = np.asarray(xy_b, float)
    X = np.vstack([xy_a, xy_b])
    y = np.r_[np.ones(len(xy_a)), np.zeros(len(xy_b))]
    mu, sd = X.mean(0), X.std(0)
    clf = LogisticRegression(C=1e4, max_iter=2000).fit((X - mu) / sd, y)
    w = clf.coef_[0] / sd
    b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * mu / sd))
    side_a = (xy_a @ w + b) > 0
    side_b = (xy_b @ w + b) > 0
    return {"w": w, "b": b,
            "accuracy": float((side_a.sum() + (~side_b).sum()) / len(X)),
            "accuracy_a": float(side_a.mean()), "accuracy_b": float((~side_b).mean())}


def side_of_wall(xy: np.ndarray, wall: Mapping) -> np.ndarray:
    """+1 on group A's side, -1 on B's, NaN where ``xy`` is NaN."""
    xy = np.asarray(xy, float)
    s = np.sign(xy @ np.asarray(wall["w"], float) + float(wall["b"]))
    s[~np.all(np.isfinite(xy), axis=-1)] = np.nan
    return s


def wall_segment(wall: Mapping, xlim: Tuple[float, float], ylim: Tuple[float, float]
                 ) -> np.ndarray:
    """The wall line clipped to the box ``xlim`` x ``ylim``: a ``(2, 2)`` array of end points."""
    w, b = np.asarray(wall["w"], float), float(wall["b"])
    pts = []
    for x in xlim:
        if abs(w[1]) > 1e-12:
            y = -(w[0] * x + b) / w[1]
            if ylim[0] - 1e-6 <= y <= ylim[1] + 1e-6:
                pts.append((x, y))
    for y in ylim:
        if abs(w[0]) > 1e-12:
            x = -(w[1] * y + b) / w[0]
            if xlim[0] - 1e-6 <= x <= xlim[1] + 1e-6:
                pts.append((x, y))
    pts = sorted(set((round(px, 6), round(py, 6)) for px, py in pts))
    if len(pts) < 2:
        raise ValueError("wall does not cross the box")
    return np.array([pts[0], pts[-1]])


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def speed_on_grid(xy: np.ndarray, t: np.ndarray, smooth_s: float = 2.0) -> np.ndarray:
    """Speed (px/s) on a regular grid with gaps: rolling median over ``smooth_s``, then the gradient.

    NaN where the rat is undetected. As ``video.territory_behavior.speed_px_s``, but on
    the shared grid, so gaps stay gaps instead of being bridged.
    """
    import pandas as pd

    xy = np.asarray(xy, float)
    t = np.asarray(t, float)
    if t.size < 3:
        return np.full(t.size, np.nan)
    dt = float(np.median(np.diff(t)))
    k = max(int(round(smooth_s / dt)), 1)
    xs = pd.Series(xy[:, 0]).rolling(k, center=True, min_periods=max(1, k // 2)).median()
    ys = pd.Series(xy[:, 1]).rolling(k, center=True, min_periods=max(1, k // 2)).median()
    xs, ys = xs.to_numpy(), ys.to_numpy()
    xs[~np.isfinite(xy[:, 0])] = np.nan
    ys[~np.isfinite(xy[:, 1])] = np.nan
    gx, gy = np.gradient(xs, t), np.gradient(ys, t)
    return np.hypot(gx, gy)


def sliding_windows(chunk_mid_s: Sequence[float], chunk_day: Sequence[str],
                    n_chunks: int = 5) -> List[np.ndarray]:
    """For each chunk, the indices of the ``n_chunks`` centred on it, within its own day.

    Chunks are assumed sorted by time. Windows never cross a day boundary, so they are
    shorter at the start and end of a day (``len`` < ``n_chunks``).
    """
    chunk_mid_s = np.asarray(chunk_mid_s, float)
    chunk_day = np.asarray(chunk_day)
    if np.any(np.diff(chunk_mid_s) < 0):
        raise ValueError("chunks must be sorted by time")
    half = n_chunks // 2
    out = []
    for i in range(chunk_mid_s.size):
        lo, hi = max(0, i - half), min(chunk_mid_s.size, i + half + 1)
        idx = np.arange(lo, hi)
        out.append(idx[chunk_day[idx] == chunk_day[i]])
    return out


def door_opening(t: np.ndarray, wrong_side: np.ndarray, min_run: int) -> float:
    """First time a rat stays on the other group's side for ``min_run`` consecutive samples.

    ``wrong_side`` is a boolean array on the sorted time grid ``t``. Returns NaN if no run
    is long enough.
    """
    t = np.asarray(t, float)
    w = np.asarray(wrong_side, bool)
    run = 0
    for i, v in enumerate(w):
        run = run + 1 if v else 0
        if run >= min_run:
            return float(t[i - min_run + 1])
    return float("nan")


def circle_layout(names: Sequence[str], groups: Mapping[str, str],
                  left_group: str = "A") -> Dict[str, Tuple[float, float]]:
    """Fixed layout: ``left_group`` on the left half of a unit circle, the other on the right."""
    left = sorted(n for n in names if groups.get(n) == left_group)
    right = sorted(n for n in names if groups.get(n) != left_group)
    pos = {}
    for side, members, a0, a1 in ((-1, left, 100.0, 260.0), (1, right, 80.0, -80.0)):
        for i, n in enumerate(members):
            frac = (i + 0.5) / max(len(members), 1)
            ang = math.radians(a0 + (a1 - a0) * frac)
            pos[n] = (math.cos(ang), math.sin(ang))
    return pos


def occupancy_hist(xy: np.ndarray, bin_px: float, width: float, height: float) -> np.ndarray:
    """Counts of the finite (x, y) rows of ``xy`` on a ``bin_px`` grid over [0, width) x
    [0, height); shape (n_y, n_x)."""
    nx, ny = int(math.ceil(width / bin_px)), int(math.ceil(height / bin_px))
    ok = np.all(np.isfinite(xy), axis=1)
    h, _, _ = np.histogram2d(xy[ok, 1], xy[ok, 0], bins=(ny, nx),
                             range=((0, ny * bin_px), (0, nx * bin_px)))
    return h


def occupancy_peak(counts: np.ndarray, bin_px: float, sigma_bins: float) -> Optional[np.ndarray]:
    """(x, y) centre of the most-visited bin after Gaussian smoothing; None if empty.

    Unlike a per-coordinate median, the peak is a place the animal actually spent time: an
    animal that splits its time between two nests is put in the one it used more, not
    between them.
    """
    if counts.sum() <= 0:
        return None
    from scipy.ndimage import gaussian_filter
    sm = gaussian_filter(counts.astype(float), sigma_bins, mode="constant")
    iy, ix = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return np.array([(ix + 0.5) * bin_px, (iy + 0.5) * bin_px])
