"""Mock-data tests for analysis/unit_stability/sorting_quality.py."""

import numpy as np
import pytest
from scipy import stats

from analysis.unit_stability import sorting_quality as sq


# ---------------------------------------------------------------------------
# Hill contamination
# ---------------------------------------------------------------------------

def test_hill_zero_violations_is_zero():
    out = sq.hill_contamination(0, 10000, 3600.0)
    assert out["fp"] == 0 and not out["undefined"]


def test_hill_closed_form_and_undefined():
    tau_r, tau_c, n, T = 0.002, 0.00025, 5000, 1000.0
    for fp in (0.01, 0.1, 0.3):
        r = 2 * (tau_r - tau_c) * n ** 2 * fp * (1 - fp) / T
        assert sq.hill_contamination(r, n, T, tau_r, tau_c)["fp"] == pytest.approx(fp)
    r_too_many = 0.3 * 2 * (tau_r - tau_c) * n ** 2 / T        # k = 0.3
    out = sq.hill_contamination(r_too_many, n, T, tau_r, tau_c)
    assert np.isnan(out["fp"]) and out["undefined"]


def test_hill_recovers_injected_contamination():
    rng = np.random.default_rng(0)
    T, rate, fp_true = 4000.0, 8.0, 0.15
    # a clean unit: Poisson with a 2.5-ms dead time
    isi = rng.exponential(1 / rate, int(rate * T * 1.2)) + 0.0025
    clean = np.cumsum(isi)
    clean = clean[clean < T]
    n_cont = int(len(clean) * fp_true / (1 - fp_true))
    cont = rng.uniform(0, T, n_cont)
    st = np.sort(np.concatenate([clean, cont]))
    st = st[np.concatenate([[True], np.diff(st) >= 0.00025])]  # Kilosort's duplicate removal
    r = sq.refractory_violations(st)
    fp = sq.hill_contamination(r, len(st), T)["fp"]
    assert fp == pytest.approx(fp_true, abs=0.03)


# ---------------------------------------------------------------------------
# L-ratio
# ---------------------------------------------------------------------------

def test_l_ratio_matches_brute_force():
    rng = np.random.default_rng(1)
    c = rng.normal(0, 1, (300, 4))
    o = rng.normal(2, 1, (900, 4))
    mean, cov = c.mean(0), np.cov(c, rowvar=False)
    inv = np.linalg.inv(cov)
    brute = sum(1 - stats.chi2.cdf((x - mean) @ inv @ (x - mean), 4) for x in o) / len(c)
    assert sq.l_ratio(c, o) == pytest.approx(brute, rel=1e-9)


def test_l_ratio_separation_ordering_and_thinning():
    rng = np.random.default_rng(2)
    c = rng.normal(0, 1, (2000, 6))
    far = rng.normal(15, 1, (6000, 6))
    near = rng.normal(1.0, 1, (6000, 6))
    assert sq.l_ratio(c, far) < 1e-6
    assert sq.l_ratio(c, near) > 0.5
    thin = [sq.l_ratio(c[rng.random(len(c)) < 0.1], near[rng.random(len(near)) < 0.1])
            for _ in range(30)]
    assert np.mean(thin) == pytest.approx(sq.l_ratio(c, near), rel=0.1)


def test_l_ratio_too_few_spikes_is_nan():
    assert np.isnan(sq.l_ratio(np.zeros((10, 3)), np.ones((100, 3))))


# ---------------------------------------------------------------------------
# PC neighbourhood gather
# ---------------------------------------------------------------------------

def test_neighbourhood_reads_matching_columns_in_any_order():
    pc_ind = np.array([[5, 6, 7, 8],          # template 0: the cluster's own channels
                       [8, 9, 5, 6],          # template 1: lacks channel 7 -> excluded
                       [7, 5, 8, 6]])         # template 2: same channels, other order
    n_pc = 3
    spike_templates = np.array([0, 1, 2, 2, 0])
    pc = np.zeros((5, n_pc, 4))
    for s, t in enumerate(spike_templates):
        for col, ch in enumerate(pc_ind[t]):
            pc[s, :, col] = ch * 10 + np.arange(n_pc) + 100 * s     # encodes (spike, channel, pc)
    keep, f = sq.pc_neighbourhood_features(pc, pc_ind, spike_templates, np.array([5, 6, 7]), n_pcs=2)
    assert keep.tolist() == [True, False, True, True, True]
    for row, s in enumerate(np.flatnonzero(keep)):
        expect = [100 * s + ch * 10 + p for ch in (5, 6, 7) for p in range(2)]
        assert f[row].tolist() == expect


# ---------------------------------------------------------------------------
# Amplitudes and helpers
# ---------------------------------------------------------------------------

def test_unwhitened_peak_ptp_and_uv():
    rng = np.random.default_rng(3)
    t = rng.normal(0, 1, (4, 20, 6)).astype(np.float32)
    winv = rng.normal(0, 1, (6, 6)).astype(np.float32)
    ptp = sq.unwhitened_peak_ptp(t, winv)
    for i in range(4):
        u = t[i] @ winv
        assert ptp[i] == pytest.approx(float(np.ptp(u, axis=0).max()), rel=1e-5)
    norm = sq.template_norms(t)
    assert norm[0] == pytest.approx(float(np.sqrt((t[0].astype(float) ** 2).sum())), rel=1e-5)
    # a spike whose feature norm equals its template's norm has the template's ptp
    uv = sq.spike_amplitudes_uv([norm[1], 0.5 * norm[3]], [1, 3], ptp, 0.5, norm)
    assert uv.tolist() == pytest.approx([ptp[1] * 0.5, 0.5 * ptp[3] * 0.5])


def test_trodes_uv_per_bit():
    txt = '<SpikeChannel spikeScalingToUv="0.018311105685598315" x="1"/>' * 3
    assert sq.trodes_uv_per_bit(txt) == pytest.approx(0.018311105685598315)
    with pytest.raises(ValueError):
        sq.trodes_uv_per_bit("<nothing/>")
    with pytest.raises(ValueError):
        sq.trodes_uv_per_bit('spikeScalingToUv="1" spikeScalingToUv="2"')


def test_chunk_rows():
    r = sq.chunk_rows(1000, 0.1, n_chunks=5)
    assert len(r) == 100 and r[0] == 0 and r[-1] == 999
    assert len(sq.chunk_rows(50, 1.0)) == 50
