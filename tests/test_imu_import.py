"""Tests for ingestion.imu_import and the IMU decoder baseline, on synthetic Trodes analog exports.

The synthetic exports mirror the real ones (checked on cohort 9
``20260929_095542/rat4679``): one int16 file per channel and a uint32
``timestamps.dat`` of absolute sample counts with gaps, all with Trodes
headers, plus an IMU that updates every 288 samples (a zero-order hold).
Nothing here touches //nearline.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ingestion import imu_import
from ingestion.errors import ImuDisabled, MissingCompanionFile
from ingestion.imu_import import (
    ACCEL_G_PER_LSB, GYRO_DPS_PER_LSB, IMU_CHANNELS, HeadstageImuData, bin_imu,
    imu_event_features, load_imu_data,
)

FS = 30000


def _write_trodes(path, fields, data, extra=()):
    lines = ['<Start settings>', 'Description: One analog IO channel. Continuous sampling.',
             'Clockrate: 30000', *extra, f'Fields: {fields}']
    with open(path, 'wb') as f:
        f.write(('\n'.join(lines) + '\n<End settings>\n').encode('ascii'))
        f.write(np.ascontiguousarray(data).tobytes())


def make_analog_dir(root, *, animal='rat4679', stem='20260929_095542_merged',
                    first_count=1000, n=60000, gap=None, values=None,
                    accelerometer=1, gyro=1, skip=()):
    """Write a fake ``<stem>.analog`` directory; return ``(dir, counts)``.

    ``gap=(index, length)`` drops *length* counts before sample *index*.
    ``values`` maps channel -> int16 array of length *n* (default: constants).
    """
    d = Path(root) / animal / f"{stem}.analog"
    d.mkdir(parents=True)
    counts = first_count + np.arange(n, dtype=np.int64)
    if gap is not None:
        idx, length = gap
        counts[idx:] += length
    flags = (f'Gyro: {gyro}', f'Accelerometer: {accelerometer}', 'Magnetometer: 0',
             f'First_timestamp: {first_count}')
    if 'timestamps' not in skip:
        _write_trodes(d / f"{stem}.timestamps.dat", '<time uint32>', counts.astype('<u4'), flags)
    defaults = {'AccelX': 0, 'AccelY': 0, 'AccelZ': 16393, 'GyroX': 0, 'GyroY': 0, 'GyroZ': 1000}
    values = values or {}
    for ch in (*IMU_CHANNELS, 'MagX', 'MagY', 'MagZ'):
        if ch in skip:
            continue
        x = values.get(ch, np.full(n, defaults.get(ch, 0), dtype=np.int16))
        _write_trodes(d / f"{stem}.analog_Headstage_{ch}.dat", '<voltage int16>',
                      np.asarray(x, dtype='<i2'), flags)
    _write_trodes(d / f"{stem}.analog_Controller_Ain1.dat", '<voltage int16>',
                  np.zeros(n, dtype='<i2'), flags)
    return d, counts


def _load(d, tmp_path, **kw):
    return load_imu_data(d, cache_dir=tmp_path / 'cache', **kw)


# ---------------------------------------------------------------------------
# Clock and grid
# ---------------------------------------------------------------------------

class TestClock:
    def test_bin_centres_sit_on_the_absolute_count_grid(self, tmp_path):
        d, counts = make_analog_dir(tmp_path, first_count=1000, n=60000)
        imu = _load(d, tmp_path)
        assert imu.sample_rate_hz == 100.0
        assert imu.t[0] == pytest.approx((1000 // 300 * 300 + 150) / FS)
        assert np.allclose(np.diff(imu.t), 0.01)
        # Every sample falls in a bin whose centre is within half a bin of its own time.
        assert imu.t[0] - 0.005 <= counts[0] / FS and counts[-1] / FS < imu.t[-1] + 0.005

    def test_gap_bins_are_nan_and_counted(self, tmp_path):
        # Counts jump 30899 -> 31800, so bins 103..105 (counts 30900..31799) are empty.
        d, _ = make_analog_dir(tmp_path, first_count=900, n=60000, gap=(30000, 900))
        imu = _load(d, tmp_path)
        assert imu.metadata['n_gaps'] == 1 and imu.metadata['n_gap_samples'] == 900
        nan_rows = np.flatnonzero(~imu.valid)
        assert len(nan_rows) == 3
        gap_lo = (900 + 30000) / FS
        assert np.all((imu.t[nan_rows] > gap_lo) & (imu.t[nan_rows] < gap_lo + 0.03))
        assert np.isnan(imu.accel[nan_rows]).all() and np.isnan(imu.gyro[nan_rows]).all()

    def test_two_animals_share_bin_centres(self, tmp_path):
        a, _ = make_analog_dir(tmp_path / 'a', first_count=1000, n=60000)
        b, _ = make_analog_dir(tmp_path / 'b', first_count=1234, n=50000, animal='rat4678')
        ia, ib = _load(a, tmp_path), _load(b, tmp_path)
        for imu in (ia, ib):
            assert np.all((np.round(imu.t * FS) - 150) % 300 == 0)
        common = np.intersect1d(np.round(ia.t * FS), np.round(ib.t * FS))
        assert len(common) >= len(ib.t) - 1

    def test_rate_must_divide_the_clock(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        with pytest.raises(ValueError, match='divide'):
            _load(d, tmp_path, sample_rate_hz=7.0)

    def test_other_rates(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, first_count=0, n=60000)
        imu = _load(d, tmp_path, sample_rate_hz=50.0)
        assert len(imu.t) == 100 and np.allclose(np.diff(imu.t), 0.02)

    def test_ids_come_from_the_path(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, animal='rat5675', stem='rat20260927_103821_merged')
        imu = _load(d, tmp_path)
        assert (imu.animal_id, imu.recording_id) == ('rat5675', '20260927_103821')


# ---------------------------------------------------------------------------
# Values and units
# ---------------------------------------------------------------------------

class TestValues:
    def test_units(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        imu = _load(d, tmp_path)
        assert np.allclose(imu.accel[:, 2], 16393 * ACCEL_G_PER_LSB, atol=1e-6)
        assert np.allclose(imu.accel_magnitude, 1.0, atol=1e-3)
        assert np.allclose(imu.gyro[:, 2], 1000 * GYRO_DPS_PER_LSB, atol=1e-4)

    def test_scales_apply_without_reloading(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        _load(d, tmp_path)
        imu = _load(d, tmp_path, accel_scale=1.0, gyro_scale=2.0)
        assert imu.metadata['loaded_from_cache']
        assert np.allclose(imu.accel[:, 2], 16393) and np.allclose(imu.gyro[:, 2], 2000)

    def test_zero_order_hold_is_block_averaged(self, tmp_path):
        """A value held for 288 samples, then another: each 300-sample bin is
        the duration-weighted mean of what it holds."""
        n = 60000
        held = np.repeat(np.arange(n // 288 + 1, dtype=np.int16) * 10, 288)[:n]
        d, counts = make_analog_dir(tmp_path, first_count=0, n=n, values={'GyroX': held})
        imu = _load(d, tmp_path, gyro_scale=1.0)
        k = counts // 300
        expected = np.bincount(k, weights=held.astype(float)) / np.bincount(k)
        assert np.allclose(imu.gyro[:, 0], expected)

    def test_clip_fraction(self, tmp_path):
        x = np.zeros(60000, dtype=np.int16)
        x[:600] = 32767
        x[600:900] = -32768
        d, _ = make_analog_dir(tmp_path, values={'AccelY': x})
        imu = _load(d, tmp_path)
        assert imu.metadata['clip_fraction']['AccelY'] == pytest.approx(900 / 60000)
        assert imu.metadata['clip_fraction']['AccelX'] == 0.0

    def test_chunked_streaming_matches_one_pass(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(0)
        vals = {ch: rng.integers(-3000, 3000, 60000).astype(np.int16) for ch in IMU_CHANNELS}
        d, _ = make_analog_dir(tmp_path, first_count=777, n=60000, gap=(20000, 450), values=vals)
        whole = _load(d, tmp_path, use_cache=False)
        monkeypatch.setattr(imu_import, '_CHUNK_SAMPLES', 1009)
        chunked = _load(d, tmp_path, use_cache=False)
        assert np.allclose(whole.accel, chunked.accel, equal_nan=True)
        assert np.allclose(whole.gyro, chunked.gyro, equal_nan=True)
        assert chunked.metadata['n_gap_samples'] == 450


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------

class TestFailures:
    def test_disabled_imu_raises(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, accelerometer=0, gyro=0)
        with pytest.raises(ImuDisabled, match='off'):
            _load(d, tmp_path)

    def test_one_sensor_off_is_nan(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, accelerometer=1, gyro=0)
        imu = _load(d, tmp_path)
        assert np.isnan(imu.gyro).all() and np.isfinite(imu.accel).all()
        assert imu.valid.all()

    def test_missing_timestamps(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, skip=('timestamps',))
        with pytest.raises(MissingCompanionFile, match='timestamps'):
            _load(d, tmp_path)

    def test_missing_channel(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, skip=('GyroY',))
        with pytest.raises(MissingCompanionFile, match='GyroY'):
            _load(d, tmp_path)

    def test_missing_directory(self, tmp_path):
        with pytest.raises(MissingCompanionFile):
            _load(tmp_path / 'nope.analog', tmp_path)

    def test_length_mismatch(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        f = next(d.glob('*AccelX.dat'))
        f.write_bytes(f.read_bytes()[:-20])
        with pytest.raises(ValueError, match='samples'):
            _load(d, tmp_path)

    def test_backward_counts_raise(self, tmp_path):
        d, counts = make_analog_dir(tmp_path, n=6000)
        ts = next(d.glob('*.timestamps.dat'))
        bad = counts.copy()
        bad[3000] = bad[2999] - 5
        _write_trodes(ts, '<time uint32>', bad.astype('<u4'))
        with pytest.raises(ValueError, match='backwards'):
            _load(d, tmp_path)

    def test_repeated_counts_are_tolerated_and_counted(self, tmp_path):
        """Real exports repeat a count now and then (identically in the kilosort
        companion): ``...010, 011, 012, 012, 013``."""
        d, counts = make_analog_dir(tmp_path, n=6000)
        ts = next(d.glob('*.timestamps.dat'))
        dup = counts.copy()
        dup[3000:] -= 1                      # sample 3000 repeats sample 2999's count
        _write_trodes(ts, '<time uint32>', dup.astype('<u4'))
        imu = _load(d, tmp_path)
        assert imu.metadata['n_duplicate_counts'] == 1
        assert imu.metadata['n_gap_samples'] == 0
        assert np.allclose(imu.accel_magnitude, 1.0, atol=1e-3)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class TestCache:
    def test_round_trip(self, tmp_path):
        d, _ = make_analog_dir(tmp_path, gap=(30000, 900))
        first = _load(d, tmp_path)
        second = _load(d, tmp_path)
        assert not first.metadata['loaded_from_cache'] and second.metadata['loaded_from_cache']
        assert np.array_equal(first.t, second.t)
        assert np.allclose(first.accel, second.accel, equal_nan=True)
        assert second.metadata['n_gap_samples'] == 900

    def test_changed_source_invalidates(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        _load(d, tmp_path)
        f = next(d.glob('*AccelZ.dat'))
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        assert not _load(d, tmp_path).metadata['loaded_from_cache']
        assert _load(d, tmp_path).metadata['loaded_from_cache']

    def test_force_reload_and_no_cache(self, tmp_path):
        d, _ = make_analog_dir(tmp_path)
        _load(d, tmp_path)
        assert not _load(d, tmp_path, force_reload=True).metadata['loaded_from_cache']
        imu = load_imu_data(d, use_cache=False, cache_dir=tmp_path / 'other')
        assert imu.metadata['cache_file'] is None and not (tmp_path / 'other').exists()

    def test_files_are_released_after_loading(self, tmp_path):
        """On Windows an open handle or map would keep the files locked."""
        d, _ = make_analog_dir(tmp_path)
        _load(d, tmp_path, use_cache=False)
        for f in d.iterdir():
            f.unlink()


# ---------------------------------------------------------------------------
# Derived signals
# ---------------------------------------------------------------------------

def _synthetic(accel, gyro=None, rate=100.0, t0=10.0):
    accel = np.asarray(accel, dtype=float)
    n = len(accel)
    gyro = np.zeros((n, 3)) if gyro is None else np.asarray(gyro, dtype=float)
    return HeadstageImuData('rat1', '20260101_000000', t0 + np.arange(n) / rate + 0.5 / rate,
                            accel, gyro, rate)


class TestDerived:
    def test_still_head_has_no_dynamic_acceleration(self):
        imu = _synthetic(np.tile([0.0, 0.0, -1.0], (1000, 1)))
        assert np.allclose(imu.accel_magnitude, 1.0)
        assert np.allclose(imu.vedba(), 0.0, atol=1e-6)
        pitch, roll = imu.pitch_roll()
        assert np.allclose(pitch, 0.0, atol=1e-6) and np.allclose(roll, 0.0, atol=1e-6)

    def test_tilt(self):
        a = np.deg2rad(30)
        imu = _synthetic(np.tile([np.sin(a), 0.0, np.cos(a)], (1000, 1)))
        pitch, roll = imu.pitch_roll()
        assert np.allclose(pitch, -30.0, atol=1e-4) and np.allclose(roll, 0.0, atol=1e-4)

    def test_vedba_sees_shaking_but_not_gravity(self):
        n = 2000
        shake = 0.3 * np.sign(np.sin(2 * np.pi * 5 * np.arange(n) / 100.0))
        imu = _synthetic(np.c_[shake, np.zeros(n), np.ones(n)])
        assert np.nanmedian(imu.vedba()) == pytest.approx(0.3, abs=0.02)

    def test_gyro_magnitude_and_features(self):
        imu = _synthetic(np.tile([0, 0, 1.0], (10, 1)), gyro=np.tile([3.0, 4.0, 0.0], (10, 1)))
        assert np.allclose(imu.gyro_magnitude, 5.0)
        assert np.allclose(imu.feature('gyro_y'), 4.0)
        assert imu.feature_matrix(['accel_z', 'gyro_mag']).shape == (2, 10)
        with pytest.raises(ValueError):
            imu.feature('speed')

    def test_nan_rows_propagate(self):
        acc = np.tile([0.0, 0.0, 1.0], (500, 1))
        acc[200:210] = np.nan
        imu = _synthetic(acc)
        assert np.isnan(imu.vedba()[200:210]).all() and np.isfinite(imu.vedba()[:200]).all()
        assert (~imu.valid).sum() == 0          # gyro still finite there
        assert imu.window == (imu.t[0], imu.t[-1])

    def test_slice_and_dataframe(self):
        imu = _synthetic(np.tile([0, 0, 1.0], (1000, 1)))
        s = imu.slice(12.0, 13.0)
        assert len(s.t) == 100 and s.t[0] >= 12.0 and s.t[-1] < 13.0
        df = imu.to_dataframe(['accel_z', 'vedba'])
        assert list(df.columns) == ['accel_z', 'vedba'] and df.index.name == 't_ephys'


# ---------------------------------------------------------------------------
# Binning and event features
# ---------------------------------------------------------------------------

class TestBinning:
    def test_bin_means_use_the_spike_binning_edges(self):
        from ingestion.kilosort_data_import import bin_spike_trains
        ramp = np.arange(1000, dtype=float)
        imu = _synthetic(np.c_[ramp, np.zeros(1000), np.zeros(1000)], t0=0.0)
        centers, m = bin_imu(imu, 0.5, 1.0, 4.0, features=['accel_x'])
        _, spike_centers = bin_spike_trains([np.array([])], 0.5, 1.0, 4.0)
        assert np.array_equal(centers, spike_centers)
        # Samples at t = 0.005 + i/100; [1.0, 1.5) holds i = 100..149.
        assert m[0, 0] == pytest.approx(np.mean(np.arange(100, 150)))

    def test_bins_without_data_are_nan(self):
        imu = _synthetic(np.tile([0, 0, 1.0], (100, 1)), t0=0.0)
        _, m = bin_imu(imu, 0.5, 0.0, 3.0, features=['accel_z'])
        assert np.allclose(m[0, :2], 1.0) and np.isnan(m[0, 2:]).all()


class TestEventFeatures:
    def test_shape_and_half_open_windows(self):
        ramp = np.arange(3000, dtype=float)
        imu = _synthetic(np.c_[ramp, np.zeros(3000), np.zeros(3000)], t0=0.0)
        events = np.array([5.0, 10.0, 20.0])
        X, valid = imu_event_features(imu, events, (-0.5, 1.0), 0.5,
                                      features=['accel_x', 'accel_mag'])
        assert X.shape == (3, 2, 3) and valid.all()
        # Event at 5.0, bin [-0.5, 0): samples i = 450..499.
        assert X[0, 0, 0] == pytest.approx(np.mean(np.arange(450, 500)))

    def test_same_bin_count_as_firing_rate_features(self):
        from analysis.event_decoding._lda_decoding import extract_firing_rate_features
        imu = _synthetic(np.tile([0, 0, 1.0], (3000, 1)), t0=0.0)
        for window, bs in [((-0.5, 1.0), 0.1), ((-1.0, 2.0), 0.5), ((-0.3, 0.7), 0.25)]:
            X, _ = imu_event_features(imu, np.array([10.0]), window, bs)
            assert X.shape[2] == extract_firing_rate_features([np.array([])], window, bs).shape[1]

    def test_events_in_gaps_or_outside_are_invalid(self):
        acc = np.tile([0, 0, 1.0], (3000, 1))
        acc[1500:1510] = np.nan                     # 15.0 - 15.1 s
        imu = _synthetic(acc, t0=0.0)
        imu.gyro[1500:1510] = np.nan
        events = np.array([5.0, 15.2, 0.2, 29.5, 40.0])
        _, valid = imu_event_features(imu, events, (-0.5, 1.0), 0.5)
        assert valid.tolist() == [True, False, False, False, False]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def _make_recording(animal_dir, stem):
    ks4 = animal_dir / f"{stem}.kilosort" / "kilosort4"
    ks4.mkdir(parents=True)
    (ks4 / 'spike_times.npy').write_bytes(b'\x00')
    (ks4 / 'spike_clusters.npy').write_bytes(b'\x00')


def _config(tmp_path, ephys):
    path = tmp_path / 'paths.json'
    path.write_text(json.dumps({'ephys': str(ephys), 'video': str(tmp_path / 'v'),
                                'tracking': str(tmp_path / 't'), 'events': str(tmp_path / 'e')}))
    return str(path)


class TestPaths:
    def test_analog_beside_kilosort(self, tmp_path):
        from ingestion.data_paths import DataStorageManager, get_analog_path
        day = tmp_path / 'ephys' / '20260929_095542.rec'
        _make_recording(day / 'rat4679', '20260929_095542_merged')
        (day / 'rat4679' / '20260929_095542_merged.analog').mkdir()
        config = _config(tmp_path, tmp_path / 'ephys')
        dsm = DataStorageManager('4679', '20260929_095542', config_path=config, use_cache=False)
        assert dsm.get_analog_path() == day / 'rat4679' / '20260929_095542_merged.analog'
        assert get_analog_path('4679', '20260929', config_path=config) == [dsm.get_analog_path()]

    def test_sibling_rat4_directory(self, tmp_path):
        from ingestion.data_paths import DataStorageManager
        day = tmp_path / 'ephys' / '20251216_094334.rec'
        _make_recording(day / 'rat631', '20251216_094334_merged')
        _make_recording(day / 'rat631', '20251216_144334_merged')
        for stem in ('20251216_094334_merged', '20251216_144334_merged'):
            (day / 'rat4631' / f'{stem}.analog').mkdir(parents=True)
        config = _config(tmp_path, tmp_path / 'ephys')
        dsm = DataStorageManager('rat631', '20251216_144334', config_path=config, use_cache=False)
        assert dsm.get_analog_path() == day / 'rat4631' / '20251216_144334_merged.analog'
        assert dsm.get_kilosort_path().parts[-3] == 'rat631'

    def test_no_analog_export(self, tmp_path):
        from ingestion.data_paths import DataStorageManager
        from ingestion.imu_import import load_imu_for_session
        day = tmp_path / 'ephys' / '20251210_110059.rec'
        _make_recording(day / 'rat613', '20251210_110059_merged')
        config = _config(tmp_path, tmp_path / 'ephys')
        dsm = DataStorageManager('613', '20251210', config_path=config, use_cache=False)
        assert dsm.get_analog_path() is None
        with pytest.raises(MissingCompanionFile):
            load_imu_for_session(dsm)

    def test_cache_round_trips_analog_path_and_rejects_v7(self, tmp_path):
        from ingestion.data_paths import DataStorageManager
        day = tmp_path / 'ephys' / '20260929_095542.rec'
        _make_recording(day / 'rat4679', '20260929_095542_merged')
        analog = day / 'rat4679' / '20260929_095542_merged.analog'
        analog.mkdir()
        config = _config(tmp_path, tmp_path / 'ephys')
        cache = tmp_path / 'cache'
        cache.mkdir()
        stale = {'version': 7, 'animal_id': '4679', 'session_id': '20260929_095542',
                 'kilosort_path': None, 'dio_paths': {}, 'video_files': [],
                 'tracking_files': [], 'behavioral_event_files': [], 'pulse_log_path': None}
        (cache / '4679_20260929_095542.json').write_text(json.dumps(stale))
        first = DataStorageManager('4679', '20260929_095542', config_path=config, cache_dir=cache)
        assert first.get_analog_path() == analog
        second = DataStorageManager('4679', '20260929_095542', config_path=config, cache_dir=cache)
        assert second.get_analog_path() == analog
        assert json.loads((cache / '4679_20260929_095542.json').read_text())['version'] == 8


# ---------------------------------------------------------------------------
# Multi-animal grid
# ---------------------------------------------------------------------------

class TestMultiAnimal:
    def test_common_binned_imu_matches_rate_grid(self):
        from ingestion.kilosort_data_import import bin_spike_trains
        from ingestion.multi_animal_session import MultiAnimalSession
        s = MultiAnimalSession.__new__(MultiAnimalSession)
        s.session_id, s.animal_ids = '20260929', ['a', 'b']
        s.imu_by_animal = {'a': _synthetic(np.tile([0, 0, 1.0], (3000, 1)), t0=0.0),
                           'b': _synthetic(np.tile([0, 0, 2.0], (2000, 1)), t0=0.0)}
        centers, out = s.get_common_binned_imu(0.5, 1.0, 25.0, features=['accel_mag'])
        _, ref = bin_spike_trains([np.array([])], 0.5, 1.0, 25.0)
        assert np.array_equal(centers, ref)
        assert out['a'].shape == (1, len(ref)) and np.allclose(out['a'], 1.0)
        assert np.allclose(out['b'][0, centers < 20.0], 2.0) and np.isnan(out['b'][0, centers > 20.0]).all()


# ---------------------------------------------------------------------------
# Decoder baseline
# ---------------------------------------------------------------------------

def _movement_imu(event_times, labels, moving_label, t_end=1200.0, seed=0):
    """IMU where events of *moving_label* carry a burst of head turning."""
    rng = np.random.default_rng(seed)
    n = int(t_end * 100)
    t = np.arange(n) / 100.0 + 0.005
    gyro = rng.normal(0, 5, (n, 3))
    for et, lab in zip(event_times, labels):
        if lab == moving_label:
            sel = (t >= et) & (t < et + 1.0)
            gyro[sel] += 150.0
    accel = np.tile([0, 0, 1.0], (n, 1)) + rng.normal(0, 0.01, (n, 3))
    return HeadstageImuData('rat1', '20260101_000000', t, accel, gyro, 100.0)


class TestImuBaseline:
    def _events(self, seed=0, n=40):
        rng = np.random.default_rng(seed)
        times = np.sort(rng.uniform(20, 1100, n))
        labels = np.array(['ratA', 'ratB'] * (n // 2))
        rng.shuffle(labels)
        return times, labels

    def test_movement_locked_labels_are_decodable(self):
        from analysis.event_decoding._imu_baseline import imu_baseline_decode
        times, labels = self._events()
        imu = _movement_imu(times, labels, 'ratA')
        res = imu_baseline_decode(imu, times, labels, (-0.5, 1.0), 0.5, n_shuffles=20)
        assert res['status'] == 'success'
        assert res['accuracy_mean'] > 0.9 > res['baseline_accuracy']
        assert res['paired_with_neural'] and res['n_events_dropped_no_imu'] == 0
        assert res['p_value'] == pytest.approx(1 / 21)

    def test_unrelated_movement_is_not(self):
        from analysis.event_decoding._imu_baseline import imu_baseline_decode
        times, labels = self._events(seed=1, n=60)
        imu = _movement_imu(times, labels, 'nobody', seed=2)
        res = imu_baseline_decode(imu, times, labels, (-0.5, 1.0), 0.5)
        assert res['accuracy_mean'] < 0.75

    def test_events_without_imu_are_dropped_and_reported(self):
        from analysis.event_decoding._imu_baseline import imu_baseline_decode
        times, labels = self._events()
        imu = _movement_imu(times, labels, 'ratA', t_end=600.0)
        res = imu_baseline_decode(imu, times, labels, (-0.5, 1.0), 0.5)
        n_out = int(np.sum(times + 1.0 > 600.0))
        assert n_out > 0 and res['n_events_dropped_no_imu'] == n_out
        assert not res['paired_with_neural'] and res['n_events_used'] == len(times) - n_out

    def test_too_few_events_fail_cleanly(self):
        from analysis.event_decoding._imu_baseline import imu_baseline_decode
        times, labels = self._events()
        imu = _movement_imu(times, labels, 'ratA', t_end=60.0)
        res = imu_baseline_decode(imu, times, labels, (-0.5, 1.0), 0.5)
        assert res['status'] == 'failed' and 'cross-validate' in res['error']


class _StubKS:
    def __init__(self, spikes):
        self._spikes = list(spikes)
        self.ks_ids = list(range(len(self._spikes)))
        self.spike_times_by_cell = self._spikes

    def get_filtered_cells_spike_times(self, **_):
        return list(self.ks_ids), list(self._spikes)

    def quality_ephys_window(self, **_):
        return (float(min(s[0] for s in self._spikes)), float(max(s[-1] for s in self._spikes)))


def _decoder_inputs(seed=0):
    from video.behavioral_events import BehavioralEventsData
    rng = np.random.default_rng(seed)
    spikes = [np.sort(np.r_[10.0, 1190.0, rng.uniform(10, 1190, 3000)]) for _ in range(3)]
    rows = [('EC', 'rat631', 'rat613' if i % 2 else 'rat615', float(t))
            for i, t in enumerate(rng.uniform(30, 1150, 40))]
    df = pd.DataFrame(rows, columns=['type', 'initiator', 'victim', 'ts_start_ephys'])
    df['ts_end_ephys'] = df['ts_start_ephys'] + 0.5
    return _StubKS(spikes), BehavioralEventsData(session_id='20260929', events_data=df,
                                                 synchronized=True)


class TestOpponentDecoderHook:
    def test_off_by_default_and_nothing_else_changes(self):
        from analysis.event_decoding.decode_opponent_identity import (
            decode_opponent_identity_population,
        )
        ks, ev = _decoder_inputs()
        kw = dict(ks_data=ks, behavior_data=ev, animal_of_interest='631', behavior_type='EC',
                  time_window=(-0.5, 1.0), time_bin_size=0.5)
        off = decode_opponent_identity_population(**kw)
        assert off['status'] == 'success' and off['imu_baseline'] is None
        assert off['parameters']['imu_features'] is None

        imu = _movement_imu(off['event_times'], off['labels'], 'rat613')
        on = decode_opponent_identity_population(**kw, imu_data=imu)
        assert on['population_accuracy_mean'] == off['population_accuracy_mean']
        assert np.array_equal(on['event_times'], off['event_times'])
        assert on['imu_baseline']['status'] == 'success'
        assert on['imu_baseline']['accuracy_mean'] > 0.9
        assert on['parameters']['imu_features'] == ['accel_mag', 'gyro_mag', 'vedba']

    def test_time_resolved_hook(self):
        from analysis.event_decoding.decode_opponent_identity import (
            decode_opponent_identity_time_resolved,
        )
        ks, ev = _decoder_inputs()
        kw = dict(ks_data=ks, behavior_data=ev, animal_of_interest='631', behavior_type='EC',
                  time_window=(-0.5, 1.0), time_bin_size=0.5)
        off = decode_opponent_identity_time_resolved(**kw)
        assert off['status'] == 'success' and off['imu_baseline'] is None
        imu = _movement_imu(off['event_times'], off['labels'], 'rat613')
        on = decode_opponent_identity_time_resolved(**kw, imu_data=imu)
        assert on['imu_baseline']['accuracy_mean'] > 0.9
