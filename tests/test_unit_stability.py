"""Mock-data tests for analysis/unit_stability/unit_stability.py."""

import numpy as np
import pytest

from analysis.unit_stability import unit_stability as us

RNG = np.random.default_rng(0)
WINDOW = (100.0, 100.0 + 3 * 3600.0)          # a recording does not start at zero


def poisson_train(rate_fn, window, rng, dt=0.01):
    """Inhomogeneous Poisson spikes by thinning a fine grid."""
    t = np.arange(window[0], window[1], dt)
    p = np.clip(rate_fn(t) * dt, 0, 1)
    keep = rng.random(len(t)) < p
    return np.sort(t[keep] + rng.random(keep.sum()) * dt)


# ---------------------------------------------------------------------------
# Stationary versus drifting cells
# ---------------------------------------------------------------------------

def test_stationary_poisson_is_flat_and_has_no_slow_variance():
    st = poisson_train(lambda t: np.full_like(t, 5.0), WINDOW, RNG)
    curve = us.fano_curve(st, WINDOW)
    assert np.all(np.abs(curve[:6] - 1) < 0.15)          # 0.05 s .. 2 s
    dec = us.fano_decomposition(st, WINDOW)
    assert dec["slow_frac"] < 0.02
    d = us.rate_drift_stats(st, WINDOW)
    assert d["slow_cv"] < 0.05
    assert abs(d["log2_half"]) < 0.1
    assert d["first_frac"] < 0.01 and d["last_frac"] > 0.99


def test_dispersion_p_is_roughly_uniform_under_stationarity():
    rng = np.random.default_rng(1)
    ps = [us.rate_drift_stats(poisson_train(lambda t: np.full_like(t, 2.0), (0, 6000), rng, dt=0.02),
                              (0, 6000))["disp_p"] for _ in range(60)]
    assert 0.3 < np.mean(ps) < 0.7
    assert np.mean(np.array(ps) < 0.05) < 0.2


def test_linear_ramp_is_detected():
    lo, hi = WINDOW
    st = poisson_train(lambda t: 1.0 + 9.0 * (t - lo) / (hi - lo), WINDOW, RNG)
    # 0.5 s bins: var_between = (0.5 * 9)^2 / 12 = 1.69, var_within ~ mean = 2.75
    # -> slow_frac ~ 0.38 even for a tenfold ramp. A 0.5 s Fano barely sees drift.
    dec = us.fano_decomposition(st, WINDOW)
    assert dec["slow_frac"] == pytest.approx(0.38, abs=0.05)
    assert dec["fano_global"] > 1.4 * dec["fano_local"]
    assert us.fano_decomposition(st, WINDOW, bin_s=10.0)["slow_frac"] > 0.9
    d = us.rate_drift_stats(st, WINDOW)
    assert d["rho"] > 0.9
    assert d["log2_half"] > 1
    curve = us.fano_curve(st, WINDOW)
    assert curve[-1] > 10 * curve[0]                      # rises with bin size


def test_decomposition_is_exact():
    st = poisson_train(lambda t: 3 + 2 * np.sin(t / 500.0), WINDOW, RNG)
    dec = us.fano_decomposition(st, WINDOW, bin_s=0.5, win_s=300)
    n_win = dec["n_windows"]
    c = us.binned_counts(st, WINDOW[0], 0.5, n_win * 600).astype(float)
    assert np.isclose(dec["var_within"] + dec["var_between"], c.var())
    assert np.isclose(dec["fano_global"], c.var() / c.mean())


def test_bursting_cell_has_high_local_fano_but_low_slow_fraction():
    rng = np.random.default_rng(2)
    centres = np.sort(rng.uniform(*WINDOW, 4000))
    st = np.sort(np.concatenate([c + rng.uniform(0, 0.05, 8) for c in centres]))
    dec = us.fano_decomposition(st, WINDOW)
    assert dec["fano_local"] > 3
    assert dec["slow_frac"] < 0.05


def test_unit_dying_at_60_percent():
    lo, hi = WINDOW
    death = lo + 0.6 * (hi - lo)
    st = poisson_train(lambda t: np.where(t < death, 4.0, 0.0), WINDOW, RNG)
    d = us.rate_drift_stats(st, WINDOW)
    assert d["last_frac"] == pytest.approx(0.6, abs=0.01)
    assert d["max_gap_s"] == pytest.approx(0.4 * (hi - lo), rel=0.02)
    assert d["dropout_frac"] > 0.35


def test_late_unit_is_late_on_common_clock():
    lo, hi = WINDOW
    st = poisson_train(lambda t: np.where(t > lo + 0.5 * (hi - lo), 4.0, 0.0), WINDOW, RNG)
    assert us.rate_drift_stats(st, WINDOW)["first_frac"] == pytest.approx(0.5, abs=0.01)


def test_window_edges_drop_partial_window():
    e = us.window_edges((10.0, 1000.0), 300.0)
    assert np.allclose(e, [10, 310, 610, 910])
    assert np.allclose(us.window_edges((0.0, 100.0), 300.0), [0, 100])


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------

def test_population_separates_shared_from_private_drift():
    rng = np.random.default_rng(3)
    n_cells, n_win = 40, 36
    centers = np.arange(n_win) * 300.0
    state = np.sin(np.linspace(0, 3 * np.pi, n_win))          # shared, reversible
    rates = 5 + 2 * state[None, :] + rng.normal(0, 0.3, (n_cells, n_win))
    rates[0] += np.linspace(0, 6, n_win)                       # one cell drifts on its own
    rates = np.clip(rates, 0.01, None)
    pop = us.population_stability(rates, centers)
    assert pop["explained"][0] > 0.6
    assert abs(np.corrcoef(pop["pc1"], state)[0, 1]) > 0.95
    assert pop["resid_rho"][0] > 0.8
    assert np.nanmedian(np.abs(pop["resid_rho"][1:])) < 0.4
    assert np.nanmean(pop["loadings"]) > 0                     # sign convention


# ---------------------------------------------------------------------------
# Amplitude and position
# ---------------------------------------------------------------------------

def test_amplitude_cutoff_full_versus_truncated():
    rng = np.random.default_rng(4)
    a = rng.normal(100, 10, 5000)
    assert us.amplitude_cutoff(a) < 0.02
    assert us.amplitude_cutoff(a[a > 100]) > 0.3
    assert np.isnan(us.amplitude_cutoff(a[:50]))


def test_decaying_amplitude_is_detected():
    rng = np.random.default_rng(5)
    lo, hi = WINDOW
    t = np.sort(rng.uniform(lo, hi, 50000))
    true_amp = 100 * (1 - 0.5 * (t - lo) / (hi - lo))
    a = true_amp + rng.normal(0, 10, len(t))
    detected = a > 60                                          # detection threshold eats the low tail
    y = 1000 + 30 * (t - lo) / (hi - lo) + rng.normal(0, 5, len(t))
    out = us.amplitude_stability(t[detected], a[detected], y[detected], WINDOW)
    assert out["amp_log2_half"] < -0.3
    assert out["amp_rho"] < -0.9
    assert out["pos_change_um"] == pytest.approx(15, abs=3)
    finite = np.isfinite(out["cutoff"])
    assert out["cutoff"][finite][-3:].mean() > out["cutoff"][finite][:3].mean() + 0.1


def test_drift_summary():
    d = np.concatenate([np.zeros(100), np.full(100, 50.0)])[:, None]
    s = us.drift_summary(d)
    assert s["range_um"] == 50 and s["n_steps"] == 1 and s["path_um"] == 50


# ---------------------------------------------------------------------------
# Per-spike arrays line up with the loader
# ---------------------------------------------------------------------------

def _mock_ks_folder(tmp_path, n_spikes=3000, n_clusters=5):
    from ingestion._conventions import SPIKE_TEMPLATE_OFFSET
    rng = np.random.default_rng(6)
    ks = tmp_path / "rec.kilosort" / "kilosort4"
    ks.mkdir(parents=True)
    n_samples = 600_000
    st = np.sort(np.concatenate([[0, 5, SPIKE_TEMPLATE_OFFSET - 1, SPIKE_TEMPLATE_OFFSET, 40],
                                 rng.integers(50, n_samples, n_spikes)])).astype(np.uint64)
    clu = rng.integers(0, n_clusters, len(st)).astype(np.int32)
    np.save(ks / "spike_times.npy", st)
    np.save(ks / "spike_clusters.npy", clu)
    np.save(ks / "amplitudes.npy", st.astype(np.float32))          # amplitude = raw index: traceable
    np.save(ks / "spike_positions.npy", np.column_stack([np.zeros(len(st)), st.astype(np.float32) * 2]))
    counts = (np.arange(n_samples, dtype=np.uint32) + 123_456)     # a non-trivial absolute clock
    with open(tmp_path / "rec.kilosort" / "x.timestamps.dat", "wb") as f:
        for i in range(25):
            f.write(f"Header line {i}\n".encode())
        f.write(counts.tobytes())
    return ks, st, clu, counts


def test_per_spike_arrays_align_with_loader(tmp_path):
    from ingestion._conventions import SAMPLE_RATE, SPIKE_TEMPLATE_OFFSET
    from ingestion.kilosort_data_import import _group_spikes_by_cluster

    ks, st, clu, counts = _mock_ks_folder(tmp_path)
    valid = us.valid_spike_mask(st)
    assert (~valid).sum() == 3                                     # 0, 5, offset-1 dropped
    ids = [0, 1, 2, 3, 4]
    loader = _group_spikes_by_cluster(ks, st.astype(np.int64)[valid] - SPIKE_TEMPLATE_OFFSET,
                                      clu[valid], ids)
    per = us.load_per_spike(ks, ids)
    for i, cid in enumerate(ids):
        np.testing.assert_allclose(per[cid]["t"], loader[i])
        raw = per[cid]["amp"].astype(np.int64)                     # the raw index we stored
        np.testing.assert_allclose(per[cid]["t"],
                                   counts[raw - SPIKE_TEMPLATE_OFFSET] / SAMPLE_RATE)
        np.testing.assert_allclose(per[cid]["y"], 2 * per[cid]["amp"])


def test_batch_times_clip_last_partial_batch(tmp_path):
    ks, *_ , counts = _mock_ks_folder(tmp_path)
    ops = {"dshift": np.zeros((11, 1)), "batch_size": 60000}
    t = us.batch_times(ks, ops)
    assert len(t) == 11
    assert t[0] == pytest.approx((30000 + 123_456) / 30000.0)
    assert t[-1] == pytest.approx(counts[-1] / 30000.0)            # clipped to the last sample


def test_amplitude_drift_stationary_vs_fading():
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0, 3 * 3600, 60000))
    steady = rng.normal(150, 20, len(t))
    fading = 150 * (1 - 0.4 * t / t[-1]) + rng.normal(0, 20, len(t))
    s = us.amplitude_drift(t, steady)
    f = us.amplitude_drift(t, fading)
    assert s["range_pct"] < 10
    assert f["range_pct"] > 30
    assert f["log2_last_first"] < -0.5
    assert np.isnan(us.amplitude_drift(t[:150], steady[:150])["range_pct"])


# ---------------------------------------------------------------------------
# Raw versus drift-detrended Fano at 0.5 / 10 / 60 s
# ---------------------------------------------------------------------------

LONG = (100.0, 100.0 + 5 * 3600.0)           # 300 bins of 60 s, as in a real recording


def exact_poisson(rate_fn, rmax, window, rng):
    """Inhomogeneous Poisson by Lewis-Shedler thinning: exact, unlike the grid-based
    ``poisson_train``, whose Bernoulli bins give a Fano of 1 - rate * dt."""
    lo, hi = window
    t = np.sort(rng.uniform(lo, hi, rng.poisson(rmax * (hi - lo))))
    return t[rng.random(len(t)) < rate_fn(t) / rmax]


def test_detrended_fano_is_one_for_stationary_poisson_at_every_window():
    rng = np.random.default_rng(10)
    vals = {b: [] for b in us.FANO_WINDOWS}
    for _ in range(8):
        st = exact_poisson(lambda t: np.full_like(t, 4.0), 4.0, LONG, rng)
        for b in us.FANO_WINDOWS:
            r = us.detrended_fano(st, LONG, b)
            vals[b].append((r["fano_raw"], r["fano_detrended"]))
    for b, v in vals.items():
        raw, detr = np.mean(v, axis=0)
        tol = 0.1 if b >= 60 else 0.04               # 8 x 300 bins at 60 s: SE ~ 0.03
        assert raw == pytest.approx(1.0, abs=tol), b
        # Unbiased (2000 replicates: 0.999 +/- 0.002 at 60 s); without the
        # (1 + 1/M) correction it would sit at 1.10.
        assert detr == pytest.approx(1.0, abs=tol), b


def test_detrended_fano_removes_a_tenfold_ramp():
    lo, hi = LONG
    st = exact_poisson(lambda t: 1.0 + 9.0 * (t - lo) / (hi - lo), 10.0, LONG, RNG)
    row = us.fano_windows(st, LONG)
    assert row["ff_raw_60"] > 30                       # drift dominates the raw 60-s Fano
    assert row["ff_raw_10"] > 5
    for b in us.FANO_WINDOWS:
        assert row[f"ff_detr_{b:g}"] == pytest.approx(1.0, abs=0.25), b


def test_detrended_fano_keeps_fast_bursting():
    rng = np.random.default_rng(2)
    centres = np.sort(rng.uniform(*LONG, 6000))
    st = np.sort(np.concatenate([c + rng.uniform(0, 0.05, 8) for c in centres]))
    r = us.detrended_fano(st, LONG, 0.5)
    assert r["fano_detrended"] > 5                     # bursts of 8 spikes: Fano ~ 8
    assert r["fano_detrended"] == pytest.approx(r["fano_raw"], rel=0.1)


def test_detrended_fano_drops_edge_bins_and_handles_short_or_empty_trains():
    r = us.detrended_fano(np.array([]), LONG, 60.0)
    assert np.isnan(r["fano_raw"]) and np.isnan(r["fano_detrended"])
    assert r["n_bins"] == 300 and r["n_bins_detrended"] == 290 and r["neighbours"] == 10
    short = (0.0, 700.0)                               # 11 bins of 60 s, 1 interior bin
    st = exact_poisson(lambda t: np.full_like(t, 4.0), 4.0, short, RNG)
    r = us.detrended_fano(st, short, 60.0)
    assert np.isfinite(r["fano_raw"]) and np.isnan(r["fano_detrended"])
    with pytest.raises(ValueError):
        us.detrended_fano(st, short, 60.0, detrend_s=60.0)
