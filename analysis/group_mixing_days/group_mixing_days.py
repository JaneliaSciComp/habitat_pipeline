"""Does own-v-other housing-group decoding fade on the days the groups mix?

Pure functions behind ``run_group_mixing_days.py``. Two quantities are put side by
side per recording block of cohort 7 after the merge (Dec 16):

* **behaviour** — the Fig 1g group-preference index from APT tracking. Two rats are
  *together* when their centres are within ``1.5`` body lengths (body length = median
  nose-to-tail-base keypoint distance, measured from the data, because ``pixels_per_cm``
  is not calibrated for the APT frame). A pair's preference is its fraction of time
  together divided by the geometric mean of each rat's mean fraction with its partners,
  so 1 is no preference; own-group and other-group pairs are averaged separately.
* **neural** — own-v-other group decoding of FERAL reciprocal-EC encounters, at a
  matched number of encounters per class, with time-contiguous folds and a 15-min
  block label shuffle (``analysis.identity_controls``).

Assumptions (also in the runner's report):
- Every APT frame of a chunk is one sample of equal duration; frames where either
  rat of a pair is undetected count for neither ``together`` nor ``valid``.
- A pair's fraction is ``together / valid`` over the window, so poorly tracked pairs
  are not penalised, but a pair with no valid frames has no fraction and is left out.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from analysis._common._stats_utils import empirical_p_value

OWN, OTHER = "own group", "other group"
NOSE_KP, TAIL_KP = 0, 3            # APT keypoints: 0 nose, 1/2 ears, 3 tail base
TOGETHER_BODY_LENGTHS = 1.5        # Fig 1g definition


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def own_other_labels(partners: Sequence[str], animal: str,
                     groups: Mapping[str, str]) -> Tuple[np.ndarray, np.ndarray]:
    """``(labels, known)``: own/other group per partner, and which partners have a group.

    ``labels`` covers only the ``known`` partners (same order). Raises if the focal
    animal itself has no group.
    """
    if animal not in groups:
        raise KeyError(f"{animal} has no housing group")
    partners = np.asarray(partners).astype(str)
    known = np.array([p in groups for p in partners], dtype=bool)
    own = np.array([groups[p] == groups[animal] for p in partners[known]], dtype=bool)
    return np.where(own, OWN, OTHER), known


# ---------------------------------------------------------------------------
# Behaviour: proximity and the preference index
# ---------------------------------------------------------------------------

def body_length_px(nose_xy: np.ndarray, tail_xy: np.ndarray) -> float:
    """Median nose-to-tail-base distance over frames where both are finite."""
    d = np.linalg.norm(np.asarray(nose_xy, float) - np.asarray(tail_xy, float), axis=1)
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("no frame with both keypoints")
    return float(np.median(d))


def pair_proximity(positions: Mapping[str, np.ndarray], threshold: float
                   ) -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]:
    """Per unordered pair ``(a, b)`` (sorted names): ``(together, valid)`` boolean arrays.

    ``positions[name]`` is ``(n_t, 2)`` on a grid shared by every animal, NaN where the
    animal is undetected. ``valid`` = both detected; ``together`` = valid and centre
    distance < ``threshold``.
    """
    names = sorted(positions)
    n_t = {np.asarray(positions[n]).shape[0] for n in names}
    if len(n_t) > 1:
        raise ValueError("positions must share one time grid")
    out = {}
    for a, b in itertools.combinations(names, 2):
        pa, pb = np.asarray(positions[a], float), np.asarray(positions[b], float)
        d = np.linalg.norm(pa - pb, axis=1)
        valid = np.isfinite(d)
        out[(a, b)] = (valid & (d < threshold), valid)
    return out


def preference_index(together: Mapping[Tuple[str, str], float],
                     valid: Mapping[Tuple[str, str], float],
                     groups: Mapping[str, str],
                     focal: Optional[str] = None,
                     min_valid: float = 1.0) -> Dict:
    """The Fig 1g group-preference index over one window.

    ``together[pair]`` and ``valid[pair]`` are sample counts (or durations) summed
    over the window. Pairs with ``valid < min_valid`` or an animal outside ``groups``
    are dropped.

    Returns ``fraction`` and ``index`` per pair, ``own``/``other`` (mean index over
    own-group and other-group pairs), ``own_minus_other``, and the raw
    ``own_fraction``/``other_fraction`` (mean pair fraction). With ``focal``, only pairs
    containing ``focal`` enter the own/other means (the per-rat preference); the
    per-rat normalisers still come from every pair.
    """
    frac = {}
    for pair, v in valid.items():
        a, b = pair
        if v >= min_valid and a in groups and b in groups:
            frac[pair] = float(together.get(pair, 0.0)) / float(v)
    rats = sorted({r for pair in frac for r in pair})
    mean_with_partners = {}
    for r in rats:
        vals = [f for pair, f in frac.items() if r in pair]
        mean_with_partners[r] = float(np.mean(vals)) if vals else float("nan")
    index = {}
    for (a, b), f in frac.items():
        norm = math.sqrt(mean_with_partners[a] * mean_with_partners[b])
        index[(a, b)] = f / norm if norm > 0 else float("nan")

    def _mean(d, same):
        vals = [v for (a, b), v in d.items()
                if (groups[a] == groups[b]) == same and (focal is None or focal in (a, b))
                and np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan"), len(vals)

    own, n_own = _mean(index, True)
    other, n_other = _mean(index, False)
    own_f, _ = _mean(frac, True)
    other_f, _ = _mean(frac, False)
    return {"fraction": frac, "index": index, "own": own, "other": other,
            "own_minus_other": own - other, "own_fraction": own_f,
            "other_fraction": other_f, "n_own_pairs": n_own, "n_other_pairs": n_other,
            "rats": rats}


# ---------------------------------------------------------------------------
# Neural: matched subsampling and descriptive helpers
# ---------------------------------------------------------------------------

def matched_draws(labels: Sequence, n_per_class: int, n_draws: int,
                  seed: int = 0) -> List[np.ndarray]:
    """``n_draws`` sorted index arrays, each ``n_per_class`` events of every class.

    Raises if a class has fewer than ``n_per_class`` events.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    pools = [np.flatnonzero(labels == c) for c in classes]
    short = {str(c): p.size for c, p in zip(classes, pools) if p.size < n_per_class}
    if short:
        raise ValueError(f"classes below {n_per_class} events: {short}")
    return [np.sort(np.concatenate([rng.choice(p, n_per_class, replace=False)
                                    for p in pools])) for _ in range(int(n_draws))]


def label_time_clustering(labels: Sequence, event_times: Sequence[float],
                          block_s: float = 900.0) -> float:
    """Cramér's V between class and ``block_s`` time block (0 = classes evenly mixed in time)."""
    labels = np.asarray(labels)
    t = np.asarray(event_times, float)
    block = np.floor((t - t.min()) / block_s).astype(int)
    classes, y = np.unique(labels, return_inverse=True)
    blocks, b = np.unique(block, return_inverse=True)
    if classes.size < 2 or blocks.size < 2:
        return 0.0
    table = np.zeros((classes.size, blocks.size))
    np.add.at(table, (y, b), 1)
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    chi2 = float(np.sum((table - expected) ** 2 / expected))
    k = min(classes.size, blocks.size) - 1
    return math.sqrt(chi2 / (table.sum() * k))


def spearman_permutation(x: Sequence[float], y: Sequence[float], *,
                         alternative: str = "greater", n_perm: int = 100_000,
                         seed: int = 0) -> Dict:
    """Spearman rho of ``x`` and ``y`` with a permutation p (add-one form).

    Exact over all ``n!`` pairings when ``n <= 8``, otherwise ``n_perm`` random
    pairings. ``alternative`` is ``'greater'`` (rho > 0), ``'less'`` or
    ``'two-sided'``.
    """
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": int(n), "exact": False}
    rx, ry = rankdata(x), rankdata(y)

    def rho(a, b):
        a = a - a.mean()
        b = b - b.mean()
        den = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        return float(np.sum(a * b) / den) if den > 0 else 0.0

    observed = rho(rx, ry)
    exact = n <= 8
    if exact:
        null = np.array([rho(rx, ry[list(p)]) for p in itertools.permutations(range(n))])
    else:
        rng = np.random.default_rng(seed)
        null = np.array([rho(rx, ry[rng.permutation(n)]) for _ in range(int(n_perm))])
    if alternative == "greater":
        stat, nul = observed, null
    elif alternative == "less":
        stat, nul = -observed, -null
    elif alternative == "two-sided":
        stat, nul = abs(observed), np.abs(null)
    else:
        raise ValueError(f"alternative {alternative!r}")
    if exact:
        # the identity pairing is one of the n! rows, so this is the exact p
        p = float(np.mean(nul >= stat - 1e-12))
    else:
        p = empirical_p_value(stat - 1e-12, nul)
    return {"rho": observed, "p": p, "n": int(n), "exact": exact,
            "alternative": alternative}


def clip_spikes(spike_times_list: Iterable[np.ndarray], event_times: np.ndarray,
                lo: float, hi: float) -> List[np.ndarray]:
    """Each cell's spikes inside the union of ``[t + lo, t + hi)`` over events.

    Enough to recompute any window inside ``[lo, hi)`` for any subset of the events,
    at a fraction of the size of the full spike trains.
    """
    t = np.sort(np.asarray(event_times, float))
    starts, ends = t + lo, t + hi
    # merge overlapping intervals
    m_s, m_e = [starts[0]], [ends[0]]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= m_e[-1]:
            m_e[-1] = max(m_e[-1], e)
        else:
            m_s.append(s)
            m_e.append(e)
    m_s, m_e = np.asarray(m_s), np.asarray(m_e)
    out = []
    for st in spike_times_list:
        st = np.sort(np.asarray(st, float))
        i = np.searchsorted(m_s, st, side="right") - 1
        keep = (i >= 0) & (st < m_e[np.clip(i, 0, None)])
        out.append(st[keep])
    return out
