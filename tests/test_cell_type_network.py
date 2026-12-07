"""Mock-data tests for analysis/cell_type_network (waveforms, CCG test, rewiring null)."""

import numpy as np
import pandas as pd
import pytest

from analysis.cell_type_network import ccg_core as cc
from analysis.cell_type_network import network as nw
from analysis.cell_type_network import waveform_features as wf

WINDOW = (100.0, 100.0 + 3600.0)          # a recording does not start at zero


def poisson(rate, window, rng):
    n = rng.poisson(rate * (window[1] - window[0]))
    return np.sort(rng.uniform(window[0], window[1], n))


def synthetic_spike(t2p_ms, n=61, trough=20, fs=30000.0):
    """Negative trough at sample ``trough`` and a positive peak ``t2p_ms`` later."""
    t = np.arange(n)
    peak = trough + t2p_ms * 1e-3 * fs
    w = -np.exp(-0.5 * ((t - trough) / 2.0) ** 2) + 0.4 * np.exp(-0.5 * ((t - peak) / 3.0) ** 2)
    return w


# ---------------------------------------------------------------------------
# 1. Waveform features
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("t2p", [0.25, 0.4, 0.7])
def test_trough_to_peak_recovers_known_width(t2p):
    # the summed Gaussians shift the peak a little; within one sample is the target
    assert wf.trough_to_peak_ms(synthetic_spike(t2p)) == pytest.approx(t2p, abs=1 / 30)


def test_positive_going_template_is_flipped_and_width_kept():
    n_ch = 8
    tmpl = np.zeros((61, n_ch))
    tmpl[:, 3] = -synthetic_spike(0.5) * 5          # positive-going, largest on channel 3
    tmpl[:, 4] = -synthetic_spike(0.5) * 2
    u = wf.unit_waveform(tmpl, winv=np.eye(n_ch))
    assert u["positive"] and u["peak_channel"] == 3 and u["unwhitened"]
    assert u["waveform"].min() < 0
    assert wf.trough_to_peak_ms(u["waveform"]) == pytest.approx(0.5, abs=1 / 30)


def test_modal_template_handles_a_merged_cluster():
    # cluster 7 is a merge of templates 2 (70 %) and 5 (30 %); cluster 3 is pure
    st = np.array([2] * 70 + [5] * 30 + [3] * 10)
    sc = np.array([7] * 100 + [3] * 10)
    rng = np.random.default_rng(0)
    perm = rng.permutation(st.size)
    mt = wf.modal_templates(st[perm], sc[perm], [7, 3, 99])
    assert mt[7] == (2, pytest.approx(0.7))
    assert mt[3] == (3, 1.0)
    assert mt[99][0] == -1


def test_half_width_orders_narrow_below_broad():
    assert wf.half_width_ms(synthetic_spike(0.25)) == pytest.approx(
        wf.half_width_ms(synthetic_spike(0.7)), abs=0.05)   # trough width is the same Gaussian
    narrow = -np.exp(-0.5 * ((np.arange(61) - 20) / 1.0) ** 2)
    broad = -np.exp(-0.5 * ((np.arange(61) - 20) / 3.0) ** 2)
    assert wf.half_width_ms(narrow) < wf.half_width_ms(broad)


# ---------------------------------------------------------------------------
# 7. FS / RS split
# ---------------------------------------------------------------------------

def test_fit_fs_rs_recovers_planted_mixture_and_guards_overlap():
    rng = np.random.default_rng(1)
    fs = rng.normal(0.25, 0.03, 150)
    rs = rng.normal(0.60, 0.07, 850)
    x = np.concatenate([fs, rs])
    fit = wf.fit_fs_rs(x)
    assert fit["bimodal_bic"]
    assert 0.3 < fit["cut"] < 0.45
    assert fit["fs_max"] <= fit["cut"] <= fit["rs_min"]
    lab = wf.apply_fs_rs(x, fit)
    assert np.mean(lab[:150] == "FS") > 0.9 and np.mean(lab[150:] == "RS") > 0.9
    assert np.mean(lab[150:] == "FS") < 0.01
    # a unit at the cut is not forced into a class
    assert wf.apply_fs_rs(np.array([fit["cut"]]), fit)[0] in ("unclassified", "FS", "RS")
    if fit["rs_min"] - fit["fs_max"] > 0.002:
        mid = (fit["fs_max"] + fit["rs_min"]) / 2
        assert wf.apply_fs_rs(np.array([mid]), fit)[0] == "unclassified"


def test_unimodal_widths_are_flagged_by_bic():
    rng = np.random.default_rng(2)
    fit = wf.fit_fs_rs(rng.normal(0.5, 0.08, 1000))
    assert not fit["bimodal_bic"]


def test_reference_cut_matches_make_figure3_rule():
    lab = wf.apply_reference_cut(np.array([0.39, 0.4, 0.41, np.nan]))
    assert list(lab) == ["FS", "RS", "RS", "unclassified"]


# ---------------------------------------------------------------------------
# 2. Equivalence with barcode_connectivity at its constants
# ---------------------------------------------------------------------------

def test_ccg_core_matches_barcode_connectivity():
    bc = pytest.importorskip("analysis.opponent_barcode.barcode_connectivity")
    rng = np.random.default_rng(3)
    sp = [poisson(r, (100.0, 700.0), rng) for r in (3, 8, 15, 5, 20)]
    P0 = cc.CCGParams(bin_s=bc.BIN, half_s=bc.HALF, sigma_s=bc.SIGMA, hollow=bc.HOLLOW, win=bc.WIN)
    I, J, C = bc.all_ccgs(sp)
    assert np.array_equal(C, cc.pair_ccgs(sp, I, J, P0))
    assert np.array_equal(C[0], cc.ccg(sp[0], sp[1], P0))
    Pa, Pb = bc.predictor(C), cc.predictor(C, P0)
    assert np.allclose(Pa, Pb)
    a, b = bc.ordered_pairs(I, J, C, Pa), cc.ordered_pair_tests(I, J, C, Pb, P0)
    assert np.allclose(a.p_exc, b.p_exc) and np.allclose(a.p_inh, b.p_inh)
    # the +-50 ms default gives the same window statistics as +-100 ms
    C50 = cc.pair_ccgs(sp, I, J)
    r50 = cc.window_test(C50, cc.predictor(C50))
    r100 = cc.window_test(C, Pb, P0)
    assert np.array_equal(r50["obs"], r100["obs"])
    assert np.allclose(r50["pred"], r100["pred"])


# ---------------------------------------------------------------------------
# 3. Planted connections
# ---------------------------------------------------------------------------

def _planted(rng):
    """Unit 0 excites unit 1 (+2 ms); unit 2 inhibits unit 3 (1-4 ms deletion); 4, 5 free."""
    pre_e = poisson(10, WINDOW, rng)
    driven = pre_e[rng.random(pre_e.size) < 0.15]
    post_e = np.sort(np.concatenate([poisson(8, WINDOW, rng),
                                     driven + 0.002 + rng.normal(0, 3e-4, driven.size)]))
    pre_i = poisson(25, WINDOW, rng)
    post_i = poisson(20, WINDOW, rng)
    # delete post spikes 1-4 ms after any pre spike with prob 0.8
    k = np.searchsorted(pre_i, post_i) - 1
    dt = post_i - pre_i[np.clip(k, 0, None)]
    hit = (k >= 0) & (dt > 0.001) & (dt < 0.004) & (rng.random(post_i.size) < 0.8)
    post_i = post_i[~hit]
    free = [poisson(12, WINDOW, rng), poisson(6, WINDOW, rng)]
    return [pre_e, post_e, pre_i, post_i] + free


def test_planted_excitation_and_inhibition_are_detected():
    rng = np.random.default_rng(4)
    sp = _planted(rng)
    dv = np.array([0, 100, 200, 300, 400, 500.0])
    xx = np.zeros(6)
    r = cc.connectivity_tests(sp, dv, xx, min_dist_um=50, min_spikes=1000)
    op = r["pairs"].set_index(["pre", "post"])
    assert op.loc[(0, 1), "conn"] == "exc"
    assert op.loc[(2, 3), "conn"] == "inh"
    assert 1.0 < op.loc[(0, 1), "lag_peak_ms"] < 3.0
    # the reverse directions are not called
    assert op.loc[(1, 0), "conn"] == "none"
    assert op.loc[(3, 2), "conn"] != "inh" or op.loc[(3, 2), "q_inh"] > op.loc[(2, 3), "q_inh"]
    others = op.drop(index=[(0, 1), (2, 3), (1, 0), (3, 2)])
    assert (others.conn == "none").mean() > 0.9


def test_distance_and_spike_count_eligibility():
    rng = np.random.default_rng(5)
    sp = [poisson(5, WINDOW, rng) for _ in range(4)] + [poisson(0.1, WINDOW, rng)]
    dv = np.array([0, 20, 200, 400, 600.0])     # 0-1 are 20 um apart; unit 4 is sparse
    r = cc.connectivity_tests(sp, dv, np.zeros(5), min_dist_um=50, min_spikes=1000)
    pairs = set(zip(r["pair_i"], r["pair_j"]))
    assert (0, 1) not in pairs
    assert not any(4 in p for p in pairs)
    assert r["n_eligible_pairs"] == 5            # among units 0-3, minus (0, 1)


def test_independent_trains_have_nominal_false_positives():
    rng = np.random.default_rng(6)
    sp = [poisson(rng.uniform(3, 20), WINDOW, rng) for _ in range(25)]
    dv = np.arange(25) * 60.0
    r = cc.connectivity_tests(sp, dv, np.zeros(25), min_dist_um=50, min_spikes=1000)
    op = r["pairs"]
    assert (op.conn != "none").mean() < 0.01
    assert 0.02 < (op.p_exc < 0.05).mean() < 0.08


# ---------------------------------------------------------------------------
# 4-6. Network: rewiring, enrichment, sign consistency
# ---------------------------------------------------------------------------

def _random_graph(rng, n=120, m=400, frac_inh=0.25):
    dv = rng.choice(np.arange(0, 3840, 20), n).astype(float)
    xx = rng.choice([11, 27, 43, 59], n).astype(float)
    D = np.hypot(dv[:, None] - dv[None], xx[:, None] - xx[None])
    E = nw.eligible_pairs(np.full(n, 5000), D, 1000, 50)
    I, J = np.nonzero(E)
    sel = rng.choice(I.size, m, replace=False)
    sign = np.where(rng.random(m) < frac_inh, "inh", "exc")
    edges = pd.DataFrame({"pre": I[sel], "post": J[sel], "sign": sign,
                          "dist_um": D[I[sel], J[sel]], "lag_ms": 2.0, "z": 3.0})
    return edges, E, D


def test_rewiring_preserves_degrees_distance_bins_and_eligibility():
    rng = np.random.default_rng(7)
    edges, E, D = _random_graph(rng)
    pre, post = edges.pre.to_numpy(), edges.post.to_numpy()
    sc = (edges.sign == "inh").to_numpy().astype(np.int8)
    db = nw.distance_bins(D)
    p2, acc = nw.rewire(pre, post, sc, E, db, 100 * len(pre), seed=11)
    assert acc > len(pre)
    assert (p2 != post).mean() > 0.8
    n = E.shape[0]
    # every edge keeps its pre unit and sign: E-out and I-out degrees are fixed
    assert np.array_equal(np.bincount(post, minlength=n), np.bincount(p2, minlength=n))
    for s in (0, 1):
        m = sc == s
        assert np.array_equal(np.bincount(db[pre[m], post[m]], minlength=11),
                              np.bincount(db[pre[m], p2[m]], minlength=11))
    # cross-sign swaps happen, so a unit's E/I split of inputs can change
    m = sc == 1
    assert not np.array_equal(np.bincount(post[m], minlength=n), np.bincount(p2[m], minlength=n))
    assert E[pre, p2].all() and (pre != p2).all()
    assert len(set(zip(pre, p2))) == len(pre)


def test_rate_matched_null_preserves_inhibitory_input_per_rate_bin():
    rng = np.random.default_rng(12)
    edges, E, D = _random_graph(rng)
    pre, post = edges.pre.to_numpy(), edges.post.to_numpy()
    sc = (edges.sign == "inh").to_numpy().astype(np.int8)
    rb = nw.rate_bins(rng.lognormal(1.5, 1.0, E.shape[0]))
    p2, acc = nw.rewire(pre, post, sc, E, nw.distance_bins(D), 100 * len(pre), seed=5, rate_bin=rb)
    assert acc > 0
    m = sc == 1
    assert np.array_equal(np.bincount(rb[post[m]], minlength=5), np.bincount(rb[p2[m]], minlength=5))
    assert np.array_equal(np.bincount(post, minlength=E.shape[0]),
                          np.bincount(p2, minlength=E.shape[0]))


def test_enrichment_is_null_on_a_random_graph_and_positive_when_planted():
    rng = np.random.default_rng(8)
    edges, E, D = _random_graph(rng, n=150, m=500)
    n = E.shape[0]
    types = np.where(rng.random(n) < 0.2, "FS", "RS").astype(object)
    tiers = {"waveform": types}
    ns = nw.null_stats(edges, n, E, D, tiers, n_null=300, thin_per_edge=20, burn_in_per_edge=200, seed=1)
    en = nw.enrichment(ns["observed"]["waveform"], ns["null"]["waveform"]).assign(stat=ns["names"])
    r = en.set_index("stat").loc[list(nw.DIRECTED)]
    assert (r.p_two_sided > 0.01).all()
    # plant: FS units send their edges preferentially to RS units, in-degrees fixed
    fs = np.where(types == "FS")[0]
    rs = np.where(types == "RS")[0]
    rows = []
    for i in fs:
        tgt = [j for j in rs if E[i, j]]
        for j in rng.choice(tgt, 8, replace=False):
            rows.append((i, j, "inh"))
    for i in rs[:60]:
        tgt = [j for j in np.concatenate([fs, rs]) if E[i, j]]
        for j in rng.choice(tgt, 4, replace=False):
            rows.append((i, j, "exc"))
    planted = pd.DataFrame(rows, columns=["pre", "post", "sign"]).drop_duplicates(["pre", "post"])
    planted["dist_um"] = D[planted.pre, planted.post]
    ns = nw.null_stats(planted, n, E, D, tiers, n_null=300, thin_per_edge=20, burn_in_per_edge=200, seed=2)
    en = nw.enrichment(ns["observed"]["waveform"], ns["null"]["waveform"]).assign(stat=ns["names"])
    r = en.set_index("stat")
    assert r.loc["FS->RS", "z"] > 3 and r.loc["FS->FS", "z"] < -3


def test_null_stats_keeps_sign_consistency_fixed():
    rng = np.random.default_rng(9)
    edges, E, D = _random_graph(rng)
    types = np.where(rng.random(E.shape[0]) < 0.3, "FS", "RS").astype(object)
    c0 = nw.sign_consistency(edges, types)
    pre, post = edges.pre.to_numpy(), edges.post.to_numpy()
    sc = (edges.sign == "inh").to_numpy().astype(np.int8)
    p2, _ = nw.rewire(pre, post, sc, E, nw.distance_bins(D), 50 * len(pre), seed=3)
    c1 = nw.sign_consistency(edges.assign(post=p2), types)
    assert (c0.status == c1.status).all()


def test_two_thirds_rule_and_tiers():
    edges = pd.DataFrame({
        "pre":  [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 4, 4],
        "post": [5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 5, 6, 7],
        "sign": ["inh", "inh", "exc",           # FS 0: 2/3 inh -> confirmed
                 "exc", "exc", "exc",           # FS 1: all exc -> violating
                 "exc", "exc", "inh",           # RS 2: 2/3 exc -> confirmed
                 "exc",                         # RS 3: one edge -> too_few
                 "exc", "inh", "inh"]})         # unclassified 4
    types = np.array(["FS", "FS", "RS", "RS", "unclassified", "RS", "RS", "FS"], dtype=object)
    c = nw.sign_consistency(edges, types, min_edges=3, min_frac=2 / 3)
    assert list(c.status[:5]) == ["confirmed", "violating", "confirmed", "too_few", "unclassified"]
    t = nw.tier_types(types, c)
    assert list(t["confirmed"][:5]) == ["FS", "none", "RS", "none", "none"]
    assert list(t["waveform"][:5]) == ["FS", "FS", "RS", "RS", "none"]


def test_motif_stats_counts_reciprocal_pairs_once():
    tcode = np.array([0, 1, 1, 0], dtype=np.int8)        # FS RS RS FS
    pre = np.array([0, 1, 1, 2, 3])
    post = np.array([1, 0, 2, 1, 0])
    sc = np.zeros(5, np.int8)
    s = nw.motif_stats(pre, post, sc, tcode, np.zeros(5, np.int8), 1)
    names = nw.stat_names(1)
    d = dict(zip(names, s))
    assert d["FS->RS"] == 1 and d["RS->FS"] == 1 and d["RS->RS"] == 2 and d["FS->FS"] == 1
    assert d["FS<->RS"] == 1 and d["RS<->RS"] == 1 and d["FS<->FS"] == 0


def test_recip_dist_stats_bins_pairs_and_sums_to_reciprocal_counts():
    tcode = np.array([0, 1, 1, 0], dtype=np.int8)        # FS RS RS FS
    pre = np.array([0, 1, 1, 2, 3, 0])
    post = np.array([1, 0, 2, 1, 0, 3])
    db = np.array([2, 2, 0, 0, 1, 1], np.int8)          # per edge; symmetric per pair
    r = nw.recip_dist_stats(pre, post, tcode, db, 3).reshape(3, 3)
    assert r[nw.RECIPROCAL.index("FS<->RS"), 2] == 1     # 0<->1
    assert r[nw.RECIPROCAL.index("RS<->RS"), 0] == 1     # 1<->2
    assert r[nw.RECIPROCAL.index("FS<->FS"), 1] == 1     # 0<->3
    assert r.sum() == 3
    s = dict(zip(nw.stat_names(3), nw.motif_stats(pre, post, np.zeros(6, np.int8), tcode, db, 3)))
    assert [s[m] for m in nw.RECIPROCAL] == list(r.sum(1))


def test_extra_fn_does_not_change_the_null_chain():
    rng = np.random.default_rng(21)
    edges, E, D = _random_graph(rng, n=100, m=300)
    types = np.where(rng.random(100) < 0.25, "FS", "RS").astype(object)
    kw = dict(n_null=40, thin_per_edge=10, burn_in_per_edge=50, seed=3)
    a = nw.null_stats(edges, 100, E, D, {"waveform": types}, **kw)
    b = nw.null_stats(edges, 100, E, D, {"waveform": types}, extra_fn=nw.recip_dist_stats, **kw)
    assert np.array_equal(a["null"]["waveform"], b["null"]["waveform"])
    nd = len(nw.DIST_BINS_UM) - 1
    names = nw.stat_names(nd)
    tot = b["extra_null"]["waveform"].reshape(40, 3, nd).sum(2)
    assert np.array_equal(tot, b["null"]["waveform"][:, [names.index(m) for m in nw.RECIPROCAL]])
    den = nw.eligible_counts(E, nw._type_code(types), nw.distance_bins(D), nd)
    assert np.array_equal(den["reciprocal_by_dist"].sum(1), den["reciprocal"])


def test_cochran_q_detects_heterogeneity():
    homo = nw.cochran_q(np.array([0.5, 0.52, 0.48, 0.5]), np.full(4, 0.1))
    het = nw.cochran_q(np.array([1.0, -1.0, 1.0, -1.0]), np.full(4, 0.1))
    assert homo["p"] > 0.5 and het["p"] < 1e-6


def test_null_never_creates_same_sign_reciprocal_pairs():
    """The mirror rule makes A->B (E) and B->A (E) impossible to observe together."""
    rng = np.random.default_rng(13)
    n = 30
    D = np.full((n, n), 500.0)
    E = nw.eligible_pairs(np.full(n, 5000), D, 1000, 50)
    I, J = np.nonzero(E)
    sel = rng.choice(I.size, 300, replace=False)
    pre, post = I[sel], J[sel]
    keep = pre < post                              # no reciprocal pairs at all to start
    pre, post = pre[keep], post[keep]
    sc = (rng.random(pre.size) < 0.3).astype(np.int8)
    for seed in range(5):
        p2, acc = nw.rewire(pre, post, sc, E, nw.distance_bins(D), 200 * len(pre), seed=seed)
        assert acc > 0
        sign_of = {(a, b): s for a, b, s in zip(pre, p2, sc)}
        assert not any(sign_of.get((b, a)) == s for (a, b), s in sign_of.items())


def test_reverse_direction_of_a_detected_edge_cannot_pass_with_the_same_sign():
    rng = np.random.default_rng(4)
    sp = _planted(rng)
    r = cc.connectivity_tests(sp, np.arange(6) * 100.0, np.zeros(6), min_dist_um=50,
                              min_spikes=1000)
    op = r["pairs"]
    both = op.pivot_table(index="pair", columns="reversed", values="conn", aggfunc="first")
    assert not ((both[False] == both[True]) & (both[False] != "none")).any()


def test_fit_fs_rs_is_not_swallowed_by_a_right_skewed_rs_tail():
    """With K = 2 a long RS tail inflates the RS variance over the narrow mode."""
    rng = np.random.default_rng(14)
    fs = rng.normal(0.25, 0.03, 600)
    rs = np.concatenate([rng.normal(0.47, 0.04, 2800), 0.5 + rng.gamma(2.0, 0.08, 500)])
    fit = wf.fit_fs_rs(np.concatenate([fs, rs]))
    assert fit["k"] >= 3
    assert 0.29 < fit["cut"] < 0.38
    assert np.mean(wf.apply_fs_rs(fs, fit) == "FS") > 0.85


# ---------------------------------------------------------------------------
# Split-unit exclusion and Part 3 (manifolds)
# ---------------------------------------------------------------------------

class TestSplitUnitRule:
    def _ccg(self, peak_bins, peak_add, base=20.0, seed=0):
        from analysis.cell_type_network import ccg_core as cc
        rng = np.random.default_rng(seed)
        C = rng.poisson(base, (1, cc.DEFAULT.nb)).astype(float)
        lags = cc.DEFAULT.lags * 1e3
        for lag, add in zip(peak_bins, peak_add):
            C[0, np.argmin(np.abs(lags - lag))] += add
        P = cc.predictor(C)
        return C, P

    def test_single_bin_spike_is_flagged(self):
        from analysis.cell_type_network import ccg_core as cc
        C, P = self._ccg([1.25], [400])
        f = cc.split_unit_features(C, P, np.array([10000]), np.array([20000]))
        assert f.flag.iloc[0] and f.peak_lag_ms.iloc[0] == pytest.approx(1.25)

    def test_broad_synaptic_peak_is_kept(self):
        from analysis.cell_type_network import ccg_core as cc
        C, P = self._ccg([1.25, 1.75, 2.25, 2.75, 3.25], [60, 70, 70, 60, 50])
        f = cc.split_unit_features(C, P, np.array([10000]), np.array([20000]))
        assert not f.flag.iloc[0]

    def test_small_coincidence_is_kept(self):
        from analysis.cell_type_network import ccg_core as cc
        C, P = self._ccg([0.25], [100])                  # 3x+ baseline but 0.1% of the train
        f = cc.split_unit_features(C, P, np.array([100000]), np.array([200000]))
        assert not f.flag.iloc[0]

    def test_exclude_pairs_redoes_bh_and_drops_both_directions(self):
        from analysis.cell_type_network import ccg_core as cc
        pairs = pd.DataFrame({"pre": [0, 1, 0, 2], "post": [1, 0, 2, 0], "pair": [0, 0, 1, 1],
                              "p_exc": [1e-6, 1.0, 0.02, 1.0], "p_inh": [1.0, 1.0, 1.0, 1.0]})
        out = cc.exclude_pairs(pairs, np.array([0]), alpha=0.05)
        assert set(out.pair) == {1}
        assert out.q_exc.min() == pytest.approx(0.04)
        assert (out.conn == "exc").sum() == 1


class TestManifolds:
    def _signal(self, n_bins=40000, n_units=40, seed=0, effect=0.0):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(seed)
        Y = rng.poisson(5.0, (n_bins, n_units)).astype(float)
        onsets = np.sort(rng.uniform(100, n_bins * mf.DT - 100, 60))
        types = np.array(["RS"] * (n_units // 2) + ["FS"] * (n_units // 2), dtype=object)
        if effect:
            lo, hi = mf.window_index(onsets, 0.0, mf.DT, mf.RESP)
            for a, b in zip(lo, hi):
                Y[a:b, types == "RS"] += effect
                Y[a:b, types == "FS"] -= min(effect, 4.0)
        return Y, onsets, types

    def test_event_changes_recovers_a_step(self):
        from analysis.cell_type_network import manifolds as mf
        Y = np.zeros((1000, 1))
        Y[500:510] = 3.0                                  # [50.0, 51.0) s
        d = mf.event_changes(mf._cumsum0(Y), np.array([50.0]), 0.0, mf.DT)
        assert d[0, 0] == pytest.approx(3.0)

    def test_planted_rs_up_fs_down_is_detected(self):
        from analysis.cell_type_network import manifolds as mf
        Y, on, types = self._signal(effect=3.0)
        strata = np.arange(Y.shape[1]) % 2               # both types in every stratum
        r = mf.rs_fs_test(mf._cumsum0(Y), Y.std(0), on, 0.0, mf.DT, Y.shape[0], types, strata,
                          n_shift=300, seed=1)
        assert r["contrast"] > 0 and r["p_contrast"] < 0.01
        assert r["mean_RS"] > 0 > r["mean_FS"]

    def test_null_data_is_not_significant(self):
        from analysis.cell_type_network import manifolds as mf
        ps = []
        for seed in range(6):
            Y, on, types = self._signal(seed=seed)
            strata = np.arange(Y.shape[1]) % 2
            ps.append(mf.rs_fs_test(mf._cumsum0(Y), Y.std(0), on, 0.0, mf.DT, Y.shape[0], types,
                                    strata, n_shift=200, seed=seed)["p_contrast"])
        assert min(ps) > 0.005 and np.median(ps) > 0.1

    def test_lagged_shifts_rows(self):
        from analysis.cell_type_network import manifolds as mf
        M = np.arange(5.0)[:, None]
        X = mf.lagged(M, [-1, 0, 1])
        assert np.isnan(X[4, 0]) and X[0, 0] == 1 and X[2, 1] == 2 and X[1, 2] == 0
        assert np.isnan(X[0, 2])

    def test_ridge_residual_removes_movement_drive(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(3)
        speed = np.abs(np.cumsum(rng.standard_normal(20000))) % 10
        Y = np.column_stack([2 * speed + rng.standard_normal(20000), rng.standard_normal(20000)])
        X = mf.lagged(speed[:, None], [0])
        valid = np.isfinite(X).all(1)
        pred = mf.ridge_oof(X, Y, valid, n_folds=5, purge_bins=10)
        r2 = mf.cv_r2(Y, pred)
        assert r2[0] > 0.9 and r2[1] < 0.01

    def test_matched_connection_test(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(4)
        n = 2000
        strata = rng.integers(0, 4, n)
        conn = rng.random(n) < 0.1
        r = rng.normal(0.05 * strata, 0.1)
        null = mf.matched_connection_test(r, conn, strata, n_perm=500, seed=0)
        planted = mf.matched_connection_test(r - 0.08 * conn, conn, strata, n_perm=500, seed=0)
        assert null["p"] > 0.01
        assert planted["diff"] < -0.05 and planted["p"] < 0.01

    def test_decoder_recovers_an_encoded_variable(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(5)
        n = 6000
        y = np.convolve(rng.standard_normal(n), np.ones(30) / 30, "same")
        X = np.outer(y, rng.standard_normal(30)) + rng.standard_normal((n, 30))
        out = mf.decode_variable(X, y, np.ones(n, bool), n_shift=30, seed=0, purge_bins=10,
                                 alpha=1.0, min_shift_bins=200)
        assert out["cv_r2"] > 0.5 and out["p_shift"] < 0.05

    def test_principal_angles(self):
        from analysis.cell_type_network import manifolds as mf
        A = np.eye(5)[:, :2]
        assert mf.principal_angles_deg(A, A[:, :1])[0] == pytest.approx(0, abs=1e-6)
        assert mf.principal_angles_deg(A[:, :1], np.eye(5)[:, 3:4])[0] == pytest.approx(90)


class TestManifoldExtensions:
    def test_window_means_nan_aware(self):
        from analysis.cell_type_network import manifolds as mf
        V = np.arange(100, dtype=float)[:, None].repeat(2, 1)
        V[30, 1] = np.nan
        f = mf.window_means(V, np.array([5.0]), 0.0, 0.1, windows=((-2.0, -1.0), (0.0, 1.0)))
        # onset 5 s = bin 50: [-2,-1) -> bins 30..39, [0,1) -> bins 50..59
        assert f[0, 0] == pytest.approx(34.5) and f[0, 1] == pytest.approx(35.0)
        assert f[0, 2] == pytest.approx(54.5) and f[0, 3] == pytest.approx(54.5)

    def test_match_controls_nearest_unused_within_time(self):
        from analysis.cell_type_network import manifolds as mf
        f_c = np.array([[0.0], [1.0], [2.0], [10.0], [0.1]])
        t_c = np.array([0.0, 0.0, 0.0, 0.0, 5000.0])
        idx = mf.match_controls(np.array([[0.0], [0.05]]), np.array([0.0, 0.0]), f_c, t_c,
                                k=1, max_dt_s=100, seed=0)
        assert sorted(idx.ravel()) == [0, 1]            # 4 is too far in time; no reuse
        idx = mf.match_controls(np.array([[0.0]]), np.array([0.0]), f_c[:1], t_c[:1],
                                k=2, max_dt_s=100, seed=0)
        assert (idx == -1).all()

    def test_matched_set_test_calibrated_and_detects(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(3)
        n_ev, k, n_u = 40, 4, 60
        types = np.array(["RS"] * 40 + ["FS"] * 20, dtype=object)
        strata = np.zeros(n_u, int)
        ps = []
        for s in range(150):
            G = rng.standard_normal((n_ev, k + 1, n_u))
            ps.append(mf.matched_set_test(G, types, strata, n_perm=99, seed=s)["p_contrast"])
        ps = np.array(ps)
        assert np.mean(ps < 0.1) < 0.17 and 0.3 < np.mean(ps < 0.5) < 0.62   # valid, near nominal
        G = rng.standard_normal((n_ev, k + 1, n_u))
        G[:, 0, 40:] -= 0.5                                # FS down at the event only
        r = mf.matched_set_test(G, types, strata, n_perm=499, seed=1)
        assert r["contrast"] > 0.3 and r["p_contrast"] < 0.01 and r["mean_FS"] < -0.3

    def test_pooled_contrast_keeps_strata_within_recording(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(4)
        t = np.array(["RS", "RS", "FS", "FS"], dtype=object)
        a = {"m": np.array([1.0, 1.0, 0.0, 0.0]), "M": rng.standard_normal((50, 4)), "types": t,
             "strata": np.array([0, 0, 0, 0])}
        b = {"m": np.array([5.0, 5.0, 5.0, 5.0]), "M": rng.standard_normal((50, 4)), "types": t,
             "strata": np.array([0, 0, 0, 0])}
        r = mf.pooled_contrast([a, b])
        assert r["contrast"] == pytest.approx(0.5)       # recording offsets do not leak in
        assert r["null_contrast"].shape == (50,)

    def test_rs_fs_test_unchanged_by_refactor(self):
        from analysis.cell_type_network import manifolds as mf
        rng = np.random.default_rng(5)
        n_bins, n_u = 6000, 30
        Y = rng.poisson(2.0, (n_bins, n_u)).astype(float)
        cs = mf._cumsum0(Y)
        sd = Y.std(0)
        on = np.sort(rng.uniform(10, 590, 25))
        types = np.array(["RS"] * 20 + ["FS"] * 10, dtype=object)
        st = mf.rate_strata(Y.mean(0), 3)
        r = mf.rs_fs_test(cs, sd, on, 0.0, 0.1, n_bins, types, st, n_shift=50, seed=9)
        s = mf.shift_null_changes(cs, sd, on, 0.0, 0.1, n_bins, n_shift=50, seed=9)
        c, _, _ = mf._stratified_contrast_many(s["M"], types, st)
        assert np.array_equal(c, r["null_contrast"])
        assert np.allclose(s["m"], r["unit_change"])
        rc = mf.rs_fs_test(cs, sd, on, 0.0, 0.1, n_bins, types, st, n_shift=50, seed=9,
                           resp=(-0.5, 0.5))
        assert not np.allclose(rc["unit_change"], r["unit_change"])
