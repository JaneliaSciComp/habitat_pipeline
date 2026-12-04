"""Mock-data tests for ingestion.sync_results_pkl (no share needed)."""

import pickle

import numpy as np
import pytest

from ingestion.sync_results_pkl import SyncResultsPklSync, fit_sync_results

SR = 30000


def _pairs(seed=0, n=400, slope=1.000003, t0=1.79e9, n_bad=12):
    rng = np.random.default_rng(seed)
    e = np.sort(rng.uniform(80.0, 9800.0, n))
    samples = np.round(e * SR).astype(np.uint64)
    pulse = slope * samples / SR + t0 + rng.normal(0, 5e-5, n)
    bad = rng.choice(n, n_bad, replace=False)
    pulse[bad] += rng.choice([-1, 1], n_bad) * rng.uniform(100, 12000, n_bad)
    return samples, pulse, bad


class TestFit:
    def test_recovers_line_and_rejects_jumps(self):
        samples, pulse, bad = _pairs()
        fit = fit_sync_results(samples, pulse)
        assert fit["slope"] == pytest.approx(1.000003, abs=1e-8)
        assert fit["intercept"] == pytest.approx(1.79e9, abs=1e-3)
        assert fit["n_outliers"] == len(bad)
        assert not fit["inlier_mask"][bad].any()
        assert fit["residual_ms_max"] < 1.0

    def test_drift_does_not_reject_the_ends(self):
        # 20 ppm over 10^4 s = 0.2 s, far beyond the 50 ms first-pass tolerance
        samples, pulse, _ = _pairs(slope=1.00002, n_bad=0)
        fit = fit_sync_results(samples, pulse)
        assert fit["n_inliers"] == len(samples)

    def test_too_few_inliers_raises(self):
        samples, pulse, _ = _pairs(n=30, n_bad=0)
        pulse[::2] += 5000.0
        with pytest.raises(ValueError):
            fit_sync_results(samples, pulse, min_inliers=20)


class TestSyncObject:
    def _write(self, tmp_path, offset):
        samples, pulse, _ = _pairs()
        p = tmp_path / "sync_results.pkl"
        with open(p, "wb") as fh:
            pickle.dump({"matched_frame_ids": samples.astype(np.uint32),
                         "matched_timestamps": pulse, "pulse_clock_offset": offset,
                         "sample_rate": SR, "method_used": "interval"}, fh)
        return p

    def test_offset_sign(self, tmp_path):
        """pulse = video + offset, so a video time maps to (video + offset - c) / slope."""
        offset = -14359.84
        sync = SyncResultsPklSync(self._write(tmp_path, offset))
        ephys = np.array([100.0, 5000.0, 17000.0])
        pulse_true = sync.mapping["slope"] * ephys + sync.mapping["intercept_pulse_clock"]
        video = pulse_true - offset
        np.testing.assert_allclose(sync.convert_behavior_to_ephys(video), ephys, atol=1e-6)
        np.testing.assert_allclose(sync.convert_ephys_to_behavior(ephys), video, atol=1e-6)

    def test_mapping_fields(self, tmp_path):
        sync = SyncResultsPklSync(self._write(tmp_path, 0.0))
        for k in ("slope", "intercept", "n_matches", "n_inliers", "r_squared",
                  "residual_ms_max", "inlier_span_ephys_s", "source"):
            assert k in sync.mapping
        assert sync.mapping["source"] == "sync_results_pkl"
        assert "inlier_mask" not in sync.mapping

    def test_synchronize_with_ephys_interface(self, tmp_path):
        """behavioral_events.synchronize_with_ephys calls only convert_behavior_to_ephys."""
        sync = SyncResultsPklSync(self._write(tmp_path, -100.0))
        # video 1.79e9 + 200 -> pulse 1.79e9 + 100 (offset -100) -> ephys ~100 s
        out = sync.convert_behavior_to_ephys([1.79e9 + 200.0])
        assert out.shape == (1,)
        assert out[0] == pytest.approx(100.0, abs=1e-2)
