"""The FS/RS connectivity network of one recording: sign checks, a constrained
rewiring null, and the motif / distance statistics compared against it.

``edge_table``          significant ordered pairs from ``ccg_core.connectivity_tests``
                        as ``pre, post, sign ('exc'/'inh'), dist_um, lag_ms``.
``sign_consistency``    per presynaptic unit: outgoing E and I edges and whether
                        they match its waveform class (FS -> inhibitory, RS ->
                        excitatory). A unit is ``confirmed`` with ``>= min_edges``
                        outgoing edges of which ``>= min_frac`` have the expected
                        sign, ``violating`` if ``>= min_frac`` have the other sign,
                        ``mixed`` otherwise and ``too_few`` below ``min_edges``.
``tier_types``          node labels for the two tiers: ``waveform`` (FS/RS from the
                        waveform) and ``confirmed`` (only confirmed units keep a
                        label; every other unit is dropped from motif counts).
``rewire``              directed, signed Maslov-Sneppen edge swaps
                        ``(a->b, c->d) -> (a->d, c->b)``. Each edge keeps its
                        presynaptic unit and its sign, so every unit's out-degree
                        is preserved separately for E and I edges, and every unit's
                        total in-degree is preserved. A swap is accepted only if
                        both new pairs are eligible (tested at all: far enough
                        apart, enough spikes), neither is already an edge, there is
                        no self-loop, and each sign's distance-bin multiset is
                        unchanged (same-sign swaps: the two new bins equal the two
                        old ones as a multiset; cross-sign swaps: each edge keeps
                        its own bin). Swaps across signs are allowed on purpose:
                        nearly all I edges leave FS units, so fixing each unit's
                        *I in-degree* would fix FS->FS vs FS->RS exactly and leave
                        nothing to test. With ``rate_bin`` given, a cross-sign swap
                        also needs the two targets in the same firing-rate bin
                        (inhibition is only detectable onto high-rate targets), the
                        rate-matched sensitivity null.
                        Because E-out and I-out degrees are preserved, every unit's
                        ``sign_consistency`` status is the same in every null graph:
                        the confirmed tier is conditioned on exactly, not biased.
``motif_stats``         counts of FS->FS, FS->RS, RS->FS, RS->RS (any sign, and per
                        sign), of reciprocally connected pairs FS<->FS, RS<->RS,
                        FS<->RS (necessarily one E and one I edge: the mirror rule
                        forbids same-sign reciprocity), and of each motif's edges per distance bin.
``null_stats``          ``motif_stats`` over ``n_null`` thinned samples of one
                        rewiring Markov chain (after a burn-in).

Assumptions: one recording, units indexed 0..n-1 as in the CCG table; the null
holds node attributes (type, rate, depth) fixed and only moves edges.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:                       # pragma: no cover
    _HAVE_NUMBA = False

DIST_BINS_UM = np.array([50, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 4000.0])
TYPES = ("FS", "RS")
DIRECTED = ("FS->FS", "FS->RS", "RS->FS", "RS->RS")
RECIPROCAL = ("FS<->FS", "RS<->RS", "FS<->RS")
MOTIFS = DIRECTED + RECIPROCAL
EXPECTED_SIGN = {"FS": "inh", "RS": "exc"}


# ---------------------------------------------------------------------------
# Edges and sign consistency
# ---------------------------------------------------------------------------

def edge_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Significant ordered pairs (``conn != 'none'``) with sign, distance and lag."""
    from scipy.stats import binom
    e = pairs[pairs.conn != "none"]
    lag = np.where(e.conn == "exc", e.lag_peak_ms, e.lag_trough_ms)
    obs, mir = e.obs.to_numpy(float), e.mirror.to_numpy(float)
    tot = obs + mir
    # one-sided binomial: is the causal window larger (E) / smaller (I) than its mirror?
    p_asym = np.where(e.conn == "exc", binom.sf(obs - 1, tot, 0.5), binom.cdf(obs, tot, 0.5))
    with np.errstate(divide="ignore", invalid="ignore"):
        mirror_share = (mir - e.pred.to_numpy(float)) / (obs - e.pred.to_numpy(float))
    return pd.DataFrame({"pre": e.pre.to_numpy(np.int64), "post": e.post.to_numpy(np.int64),
                         "sign": e.conn.to_numpy(), "dist_um": e.dist_um.to_numpy(float),
                         "lag_ms": lag, "z": e.z.to_numpy(float), "p_asym": p_asym,
                         "mirror_share": mirror_share}).reset_index(drop=True)


def sign_consistency(edges: pd.DataFrame, types: Sequence[str], min_edges: int = 3,
                     min_frac: float = 2 / 3) -> pd.DataFrame:
    types = np.asarray(types, dtype=object)
    n = types.size
    n_exc = np.bincount(edges.pre[edges.sign == "exc"], minlength=n)
    n_inh = np.bincount(edges.pre[edges.sign == "inh"], minlength=n)
    n_out = n_exc + n_inh
    exp = np.array([EXPECTED_SIGN.get(t) for t in types], dtype=object)
    n_expected = np.where(exp == "exc", n_exc, np.where(exp == "inh", n_inh, 0))
    n_other = np.where(exp == "exc", n_inh, np.where(exp == "inh", n_exc, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(n_out > 0, n_expected / n_out, np.nan)
        frac_other = np.where(n_out > 0, n_other / n_out, np.nan)
    status = np.full(n, "too_few", dtype=object)
    enough = n_out >= min_edges
    status[enough] = "mixed"
    status[enough & (frac >= min_frac - 1e-12)] = "confirmed"
    status[enough & (frac_other >= min_frac - 1e-12)] = "violating"
    status[exp == None] = "unclassified"                       # noqa: E711 - object array
    return pd.DataFrame({"unit": np.arange(n), "type": types, "n_out_exc": n_exc,
                         "n_out_inh": n_inh, "n_out": n_out, "frac_expected": frac,
                         "status": status})


def tier_types(types: Sequence[str], consistency: pd.DataFrame) -> Dict[str, np.ndarray]:
    types = np.asarray(types, dtype=object)
    conf = np.where(consistency.status.to_numpy() == "confirmed", types, "none").astype(object)
    wf = np.where(np.isin(types, TYPES), types, "none").astype(object)
    return {"waveform": wf, "confirmed": conf}


# ---------------------------------------------------------------------------
# Constrained rewiring
# ---------------------------------------------------------------------------

def distance_bins(dist_um: np.ndarray, bins: np.ndarray = DIST_BINS_UM) -> np.ndarray:
    return np.clip(np.digitize(dist_um, bins) - 1, 0, len(bins) - 2).astype(np.int8)


def _swap_ok(a, b, c, d, s1, s2, adj, elig, dbin, rate_bin, rate_match):
    """``adj`` holds 0 (no edge), 1 (E) or 2 (I) per ordered pair; s1/s2 the edges' codes."""
    if a == c or b == d or a == d or c == b:
        return False
    if adj[a, d] != 0 or adj[c, b] != 0 or not elig[a, d] or not elig[c, b]:
        return False
    # The window test's mirror rule makes a same-sign reciprocal pair undetectable
    # (A->B passing as E forces B->A to fail as E), so the null must not create one.
    if adj[d, a] == s1 or adj[b, c] == s2:
        return False
    same_sign = s1 == s2
    o1, o2, n1, n2 = dbin[a, b], dbin[c, d], dbin[a, d], dbin[c, b]
    if same_sign:
        return (o1 == n1 and o2 == n2) or (o1 == n2 and o2 == n1)
    if not (o1 == n1 and o2 == n2):
        return False
    return (not rate_match) or rate_bin[b] == rate_bin[d]


def _swap_loop_py(pre, post, sign, adj, elig, dbin, rate_bin, rate_match, n_swaps,
                  seed):  # pragma: no cover
    rng = np.random.default_rng(seed)
    m = pre.size
    acc = 0
    for _ in range(n_swaps):
        e1, e2 = rng.integers(m), rng.integers(m)
        if e1 == e2:
            continue
        a, b, c, d = pre[e1], post[e1], pre[e2], post[e2]
        s1, s2 = sign[e1] + 1, sign[e2] + 1
        if not _swap_ok(a, b, c, d, s1, s2, adj, elig, dbin, rate_bin, rate_match):
            continue
        adj[a, b] = 0; adj[c, d] = 0; adj[a, d] = s1; adj[c, b] = s2
        post[e1], post[e2] = d, b
        acc += 1
    return acc


if _HAVE_NUMBA:
    _swap_ok_nb = njit(cache=True)(_swap_ok)

    @njit(cache=True)
    def _swap_loop(pre, post, sign, adj, elig, dbin, rate_bin, rate_match, n_swaps, seed):
        np.random.seed(seed)
        m = pre.size
        acc = 0
        for _ in range(n_swaps):
            e1 = np.random.randint(m)
            e2 = np.random.randint(m)
            if e1 == e2:
                continue
            a, b, c, d = pre[e1], post[e1], pre[e2], post[e2]
            s1 = sign[e1] + 1
            s2 = sign[e2] + 1
            if not _swap_ok_nb(a, b, c, d, s1, s2, adj, elig, dbin, rate_bin, rate_match):
                continue
            adj[a, b] = 0
            adj[c, d] = 0
            adj[a, d] = s1
            adj[c, b] = s2
            post[e1] = d
            post[e2] = b
            acc += 1
        return acc
else:                                     # pragma: no cover
    _swap_loop = _swap_loop_py


def rewire(pre: np.ndarray, post: np.ndarray, sign_code: np.ndarray, elig: np.ndarray,
           dbin: np.ndarray, n_swaps: int, seed: int,
           rate_bin: Optional[np.ndarray] = None) -> tuple:
    """One rewired copy of the edge list: ``(new_post, n_accepted)``.

    ``pre`` and the sign of every edge never move; only targets are exchanged.
    """
    n = elig.shape[0]
    adj = np.zeros((n, n), dtype=np.int8)
    adj[pre, post] = sign_code.astype(np.int8) + 1
    new_post = post.astype(np.int64).copy()
    rate_match = rate_bin is not None
    rb = (np.asarray(rate_bin, np.int8) if rate_match else np.zeros(n, np.int8))
    acc = _swap_loop(pre.astype(np.int64), new_post, sign_code.astype(np.int8), adj,
                     elig.astype(np.bool_), dbin.astype(np.int8), rb, rate_match,
                     int(n_swaps), int(seed))
    return new_post, int(acc)


def rate_bins(rates: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Within-recording firing-rate quantile bins (0 .. n_bins-1)."""
    r = np.asarray(rates, float)
    edges = np.quantile(r, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(r, edges).astype(np.int8)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _type_code(types: np.ndarray) -> np.ndarray:
    """FS=0, RS=1, anything else=-1."""
    t = np.asarray(types, dtype=object)
    return np.where(t == "FS", 0, np.where(t == "RS", 1, -1)).astype(np.int8)


def motif_stats(pre: np.ndarray, post: np.ndarray, sign_code: np.ndarray,
                tcode: np.ndarray, dbin_edges: np.ndarray, n_dbins: int) -> np.ndarray:
    """Flat vector of motif counts; layout given by ``stat_names(n_dbins)``.

    ``sign_code``: 0 = excitatory, 1 = inhibitory. ``dbin_edges``: each edge's
    distance bin (fixed by the null for its sign, but not per motif).
    """
    tp, tq = tcode[pre], tcode[post]
    ok = (tp >= 0) & (tq >= 0)
    k = np.where(ok, 2 * tp + tq, -1)                        # 0 FS->FS 1 FS->RS 2 RS->FS 3 RS->RS
    out = []
    out.append(np.bincount(k[ok], minlength=4))                                 # any sign
    for s in (0, 1):
        m = ok & (sign_code == s)
        out.append(np.bincount(k[m], minlength=4))
    # reciprocal: unordered pairs with edges both ways (any sign)
    n = tcode.size
    key = pre.astype(np.int64) * n + post
    rkey = post.astype(np.int64) * n + pre
    recip = np.isin(key, rkey) & (pre < post) & ok
    a, b = tcode[pre[recip]], tcode[post[recip]]
    rk = np.where(a == b, a, 2)                              # 0 FS<->FS, 1 RS<->RS, 2 FS<->RS
    out.append(np.bincount(rk, minlength=3))
    # directed motifs by distance bin (any sign)
    dk = np.bincount(k[ok] * n_dbins + dbin_edges[ok], minlength=4 * n_dbins)
    out.append(dk)
    return np.concatenate(out).astype(np.int32)


def recip_dist_stats(pre: np.ndarray, post: np.ndarray, tcode: np.ndarray,
                     dbin_edges: np.ndarray, n_dbins: int) -> np.ndarray:
    """Reciprocally connected unordered pairs per reciprocal motif per distance bin,
    flat ``(3 * n_dbins,)`` in ``RECIPROCAL`` order (names: ``recip_dist_names``).

    A pair's distance is symmetric, so its bin is that of either of its edges. The
    totals over bins equal the reciprocal counts of ``motif_stats``.
    """
    n = tcode.size
    tp, tq = tcode[pre], tcode[post]
    ok = (tp >= 0) & (tq >= 0)
    key = pre.astype(np.int64) * n + post
    rkey = post.astype(np.int64) * n + pre
    recip = np.isin(key, rkey) & (pre < post) & ok
    a, b = tcode[pre[recip]], tcode[post[recip]]
    rk = np.where(a == b, a, 2)
    return np.bincount(rk * n_dbins + dbin_edges[recip], minlength=3 * n_dbins).astype(np.int32)


def recip_dist_names(n_dbins: int) -> list:
    return [f"{m}|d{b}" for m in RECIPROCAL for b in range(n_dbins)]


def stat_names(n_dbins: int) -> list:
    names = list(DIRECTED)
    names += [f"{m}|exc" for m in DIRECTED] + [f"{m}|inh" for m in DIRECTED]
    names += list(RECIPROCAL)
    names += [f"{m}|d{b}" for m in DIRECTED for b in range(n_dbins)]
    return names


def null_stats(edges: pd.DataFrame, n_units: int, elig: np.ndarray, dist_um_matrix: np.ndarray,
               tiers: Dict[str, np.ndarray], n_null: int = 2000, thin_per_edge: int = 50,
               burn_in_per_edge: int = 2000, seed: int = 0, bins: np.ndarray = DIST_BINS_UM,
               rate_bin: Optional[np.ndarray] = None, extra_fn=None) -> dict:
    """Observed and null motif statistics for every tier of one recording.

    The null graphs are samples of one Markov chain of accepted-or-rejected swaps:
    ``burn_in_per_edge * n_edges`` attempted swaps from the observed graph, then
    ``thin_per_edge * n_edges`` between consecutive samples. (Independent restarts
    at 100 attempts per edge had not converged: on rat630 20251218 the FS<->RS null
    mean moved from 47.5 to 45.7 between 100 and 1600 attempts per edge.)
    ``rate_bin`` switches on the rate-matched null (cross-sign swaps need targets
    in the same rate bin). Also returns the lag-1 autocorrelation of each
    statistic along the chain, a check that the thinning is adequate.
    ``extra_fn(pre, post, tcode, dbin_edges, n_dbins)`` adds further statistics on the
    same chain (``extra_observed`` / ``extra_null``); it reads the graphs and does not
    change them, so the chain and every other output are unchanged.
    """
    pre = edges.pre.to_numpy(np.int64)
    post = edges.post.to_numpy(np.int64)
    sc = (edges.sign.to_numpy() == "inh").astype(np.int8)
    dbin = distance_bins(dist_um_matrix, bins)
    nd = len(bins) - 1
    tcodes = {t: _type_code(v) for t, v in tiers.items()}
    names = stat_names(nd)
    obs = {t: motif_stats(pre, post, sc, c, dbin[pre, post], nd) for t, c in tcodes.items()}
    null = {t: np.zeros((n_null, len(names)), np.int32) for t in tiers}
    accepted = np.zeros(n_null, np.int64)
    extra_obs, extra_null = {}, {}
    if extra_fn is not None:
        extra_obs = {t: extra_fn(pre, post, c, dbin[pre, post], nd) for t, c in tcodes.items()}
        extra_null = {t: np.zeros((n_null, extra_obs[t].size), np.int32) for t in tiers}
    m = max(len(pre), 1)
    cur = post.copy()
    burn_acc = 0
    if len(pre) >= 2:
        cur, burn_acc = rewire(pre, cur, sc, elig, dbin, burn_in_per_edge * m, seed, rate_bin)
    for k in range(n_null):
        if len(pre) >= 2:
            cur, acc = rewire(pre, cur, sc, elig, dbin, thin_per_edge * m, seed + 1 + k, rate_bin)
        else:
            acc = 0
        accepted[k] = acc
        for t, c in tcodes.items():
            null[t][k] = motif_stats(pre, cur, sc, c, dbin[pre, cur], nd)
            if extra_fn is not None:
                extra_null[t][k] = extra_fn(pre, cur, c, dbin[pre, cur], nd)
    ac1 = {}
    for t in tiers:
        X = null[t].astype(float)
        Xc = X - X.mean(0)
        den = (Xc ** 2).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ac1[t] = np.where(den > 0, (Xc[1:] * Xc[:-1]).sum(0) / den, np.nan)
    return {"names": names, "observed": obs, "null": null, "accepted_swaps": accepted,
            "burn_in_accepted": int(burn_acc), "n_swaps_attempted": int(thin_per_edge * m),
            "n_edges": int(len(pre)), "dist_bins_um": bins, "autocorr_lag1": ac1,
            "extra_observed": extra_obs, "extra_null": extra_null}


def eligible_pairs(n_spikes: np.ndarray, dist_um_matrix: np.ndarray,
                   min_spikes: int, min_dist_um: float) -> np.ndarray:
    ok = np.asarray(n_spikes) >= min_spikes
    e = (dist_um_matrix >= min_dist_um) & ok[:, None] & ok[None, :]
    np.fill_diagonal(e, False)
    return e


def eligible_counts(elig: np.ndarray, tcode: np.ndarray, dbin: np.ndarray, n_dbins: int) -> dict:
    """Testable ordered pairs per directed motif (and per distance bin): the
    denominators of connection probability."""
    I, J = np.nonzero(elig)
    tp, tq = tcode[I], tcode[J]
    ok = (tp >= 0) & (tq >= 0)
    k = 2 * tp[ok] + tq[ok]
    by = np.bincount(k, minlength=4)
    byd = np.bincount(k * n_dbins + dbin[I[ok], J[ok]], minlength=4 * n_dbins).reshape(4, n_dbins)
    # unordered testable pairs per reciprocal motif
    u = ok & (I < J)
    a, b = tcode[I[u]], tcode[J[u]]
    rk = np.where(a == b, a, 2)
    rbd = np.bincount(rk * n_dbins + dbin[I[u], J[u]], minlength=3 * n_dbins).reshape(3, n_dbins)
    return {"directed": by, "directed_by_dist": byd, "reciprocal": np.bincount(rk, minlength=3),
            "reciprocal_by_dist": rbd}


def enrichment(obs: np.ndarray, null: np.ndarray) -> pd.DataFrame:
    """Per statistic: obs, null mean/sd, ratio, z, two-sided add-one p, log2 ratio and
    its null sd (for inverse-variance pooling across recordings)."""
    obs = np.asarray(obs, float)
    null = np.asarray(null, float)
    mu = null.mean(0)
    sd = null.std(0, ddof=1) if null.shape[0] > 1 else np.zeros_like(mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (obs - mu) / sd, np.nan)
    dev = np.abs(null - mu)
    p = (1 + (dev >= np.abs(obs - mu) - 1e-12).sum(0)) / (1 + null.shape[0])
    p_hi = (1 + (null >= obs - 1e-12).sum(0)) / (1 + null.shape[0])
    p_lo = (1 + (null <= obs + 1e-12).sum(0)) / (1 + null.shape[0])
    lr = np.log2((obs + 0.5) / (mu + 0.5))
    lr_null = np.log2((null + 0.5) / (mu + 0.5))
    return pd.DataFrame({"obs": obs, "null_mean": mu, "null_sd": sd,
                         "ratio": np.where(mu > 0, obs / np.where(mu > 0, mu, 1), np.nan),
                         "z": z, "p_two_sided": p, "p_greater": p_hi, "p_less": p_lo,
                         "log2_ratio": lr, "log2_ratio_null_sd": lr_null.std(0, ddof=1)
                         if null.shape[0] > 1 else np.nan})


def cochran_q(y: np.ndarray, se: np.ndarray) -> dict:
    """Heterogeneity of log-ratios across recordings (or rats), with null-derived SEs."""
    from scipy.stats import chi2
    y, se = np.asarray(y, float), np.asarray(se, float)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[ok], se[ok]
    if y.size < 2:
        return {"k": int(y.size), "Q": np.nan, "df": np.nan, "p": np.nan, "pooled": np.nan,
                "I2": np.nan}
    w = 1 / se ** 2
    mu = float((w * y).sum() / w.sum())
    Q = float((w * (y - mu) ** 2).sum())
    df = y.size - 1
    return {"k": int(y.size), "Q": Q, "df": df, "p": float(chi2.sf(Q, df)), "pooled": mu,
            "I2": float(max(0.0, (Q - df) / Q)) if Q > 0 else 0.0}
