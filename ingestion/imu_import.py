"""
Headstage IMU import: :class:`HeadstageImuData` and :func:`load_imu_data`.

On disk, one recording's IMU is part of the Trodes analog export,
``<rec>/<rat>/<stem>.analog/``:

- ``<stem>.analog_Headstage_{AccelX,AccelY,AccelZ,GyroX,GyroY,GyroZ}.dat``.
  Each is a Trodes header (``Fields: <voltage int16>``) followed by one int16
  per 30 kHz tick. Also present: ``Headstage_Mag{X,Y,Z}`` and
  ``Controller_Ain1``, which are all zeros wherever checked
  (``Magnetometer: 0``) and are not read.
- ``<stem>.timestamps.dat`` (``<time uint32>``) holds the absolute hardware
  sample count of every sample. Per-rat exports drop samples (292 gaps and
  31,654 samples for ``20260929_095542/rat4679``), so a sample's time is
  ``timestamps[i] / SAMPLE_RATE`` and never ``first_timestamp + i``. Some
  exports also repeat a count now and then (``n_duplicate_counts``); that is
  tolerated, but a count going backwards raises. That is
  exactly the spike clock of :mod:`ingestion.kilosort_data_import`, so IMU
  data needs **no sync of its own**: it is on the ephys clock already, like
  ``spike_times_by_cell`` and the synced events' ``ts_*_ephys``.

The 30 kHz stream is a zero-order hold. The IMU itself updates about every
288 ticks (9.6 ms, ~104 Hz; now and then 384), and accel and gyro update on
different ticks. ``load_imu_data`` therefore decimates while streaming: every
sample goes to bin ``count // block`` (``block = 30000 / sample_rate_hz``)
and each bin is averaged. Bins sit on the **absolute** count grid, so every
animal in a session gets identical bin centres without any coordination.
A bin with no samples (a recording gap) is NaN.

Units come from SpikeGadgets' headstage spec: accelerometer ±2 g at
:data:`ACCEL_G_PER_LSB`, gyroscope ±2000 °/s at :data:`GYRO_DPS_PER_LSB`. The
raw signal saturates near ±32767 during vigorous movement, so the per-axis
``clip_fraction`` is reported in ``metadata``.

The header's ``Accelerometer`` / ``Gyro`` flags record whether each sensor
was on. Cohort 7 recorded with both off: its analog files exist but are all
zeros, and loading one raises :class:`ingestion.errors.ImuDisabled`.

The first load streams ~1 GB per channel from the share. The decimated result
is cached as ``.npz`` under ``.cache/imu/``, keyed on the analog directory
and the rate. Each load checks the cache against the source files'
sizes and mtimes and recomputes when they differ.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ingestion._conventions import RECORDING_STAMP_RE, SAMPLE_RATE
from ingestion.errors import ImuDisabled, MissingCompanionFile
from ingestion.trodes_to_python import parse_fields, read_trodes_header

logger = logging.getLogger(__name__)

#: SpikeGadgets headstage accelerometer: ±2 g full scale, 0.000061 g per step.
ACCEL_G_PER_LSB = 0.000061
#: SpikeGadgets headstage gyroscope: ±2000 °/s full scale, 0.061 °/s per step.
GYRO_DPS_PER_LSB = 0.061

#: The six IMU channels, in the column order of ``accel`` then ``gyro``.
IMU_CHANNELS: Tuple[str, ...] = ('AccelX', 'AccelY', 'AccelZ', 'GyroX', 'GyroY', 'GyroZ')

#: A raw sample at or beyond this magnitude counts as clipped.
CLIP_THRESHOLD_LSB = 32700

#: Every name :meth:`HeadstageImuData.feature` accepts.
FEATURE_NAMES: Tuple[str, ...] = (
    'accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z',
    'accel_mag', 'gyro_mag', 'vedba', 'pitch', 'roll',
)

#: Orientation-free movement features: the default for event-aligned use.
DEFAULT_EVENT_FEATURES: Tuple[str, ...] = ('accel_mag', 'gyro_mag', 'vedba')

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "imu"

#: Bump when the cache layout changes; old files are then recomputed.
#: 2: ``n_duplicate_counts`` added (repeated counts no longer raise).
_CACHE_FORMAT = 2

#: Samples per streamed chunk (int16 channel: 64 MB; timestamps: 128 MB).
_CHUNK_SAMPLES = 1 << 25


# ---------------------------------------------------------------------------
# HeadstageImuData
# ---------------------------------------------------------------------------

@dataclass
class HeadstageImuData:
    """One animal's headstage IMU for one recording, on the ephys clock.

    Attributes
    ----------
    animal_id, recording_id : str
        Read off the analog directory path (``rat4679``, ``20260929_095542``).
    t : (n,) float64
        Bin centres in ephys seconds, i.e. the clock of
        ``KilosortData.spike_times_by_cell`` and ``ts_*_ephys``. Uniform at
        ``sample_rate_hz`` across the whole recording, gaps included.
    accel : (n, 3) float32
        Acceleration in g (X, Y, Z in the headstage frame). Includes gravity.
    gyro : (n, 3) float32
        Angular velocity in deg/s (X, Y, Z in the headstage frame).
    sample_rate_hz : float
    metadata : dict
        Provenance and QC: ``source_signature``, ``imu_flags``,
        ``n_gap_samples``, ``clip_fraction``, the scales used, the cache file.

    Rows where a recording gap left a bin empty are NaN in both arrays. All
    derived signals below are aligned to ``t`` and propagate those NaNs.
    """

    animal_id: str
    recording_id: str
    t: np.ndarray
    accel: np.ndarray
    gyro: np.ndarray
    sample_rate_hz: float
    metadata: Dict = field(default_factory=dict)
    _derived: Dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64)
        self.accel = np.asarray(self.accel, dtype=np.float32)
        self.gyro = np.asarray(self.gyro, dtype=np.float32)
        n = len(self.t)
        for name, arr in (('accel', self.accel), ('gyro', self.gyro)):
            if arr.shape != (n, 3):
                raise ValueError(f"{name} has shape {arr.shape}; expected ({n}, 3) to match t")

    def __repr__(self) -> str:
        lo, hi = self.window
        return (f"HeadstageImuData({self.animal_id}/{self.recording_id}, "
                f"{len(self.t)} samples @ {self.sample_rate_hz:g} Hz, "
                f"window [{lo:.1f}, {hi:.1f}] s)")

    # --- basic geometry ------------------------------------------------------

    @property
    def n_samples(self) -> int:
        return len(self.t)

    @property
    def valid(self) -> np.ndarray:
        """Bins holding data from at least one sensor (False in recording gaps)."""
        return np.isfinite(self.accel).all(axis=1) | np.isfinite(self.gyro).all(axis=1)

    @property
    def window(self) -> Tuple[float, float]:
        """``(first, last)`` ephys time with data, or ``(nan, nan)`` if there is none."""
        idx = np.flatnonzero(self.valid)
        if idx.size == 0:
            return float('nan'), float('nan')
        return float(self.t[idx[0]]), float(self.t[idx[-1]])

    # --- derived signals -----------------------------------------------------

    @property
    def accel_magnitude(self) -> np.ndarray:
        """|accel| in g, gravity included (≈1 g when the head is still)."""
        return np.linalg.norm(self.accel, axis=1)

    @property
    def gyro_magnitude(self) -> np.ndarray:
        """Angular speed |gyro| in deg/s: orientation-free head-turning vigour."""
        return np.linalg.norm(self.gyro, axis=1)

    def gravity(self, window_sec: float = 2.0) -> np.ndarray:
        """Static (gravity) component of ``accel``: an (n, 3) centred rolling mean, in g.

        The mean is NaN-aware and needs at least half the window to hold data.
        Rows that are NaN in ``accel`` stay NaN.
        """
        key = ('gravity', float(window_sec))
        if key not in self._derived:
            w = max(1, int(round(window_sec * self.sample_rate_hz)))
            g = (pd.DataFrame(self.accel.astype(np.float64))
                 .rolling(w, center=True, min_periods=max(1, w // 2)).mean()
                 .to_numpy())
            g[~np.isfinite(self.accel).all(axis=1)] = np.nan
            self._derived[key] = g.astype(np.float32)
        return self._derived[key]

    def dynamic_accel(self, window_sec: float = 2.0) -> np.ndarray:
        """``accel - gravity(window_sec)``: the movement-driven part, (n, 3) in g."""
        return self.accel - self.gravity(window_sec)

    def vedba(self, window_sec: float = 2.0) -> np.ndarray:
        """Vectorial dynamic body acceleration ``|dynamic_accel|`` in g: an activity index."""
        return np.linalg.norm(self.dynamic_accel(window_sec), axis=1)

    def pitch_roll(self, window_sec: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
        """Head ``(pitch, roll)`` in degrees, from the gravity direction.

        Angles are in the **headstage frame**. How the headstage sits on the
        head has not been checked, so zero does not mean "level head". Use
        changes over time, or differences between conditions, rather than
        absolute values. Z is taken as the vertical axis, with its sign
        flipped if needed so that the recording's median gravity points
        along +Z. That keeps typical roll near 0° instead of ±180°.
        """
        g = self.gravity(window_sec).astype(np.float64)
        med_z = np.nanmedian(g[:, 2]) if np.isfinite(g[:, 2]).any() else 1.0
        if med_z < 0:
            g = -g
        gx, gy, gz = g[:, 0], g[:, 1], g[:, 2]
        pitch = np.degrees(np.arctan2(-gx, np.hypot(gy, gz)))
        roll = np.degrees(np.arctan2(gy, gz))
        return pitch, roll

    def feature(self, name: str, gravity_window_sec: float = 2.0) -> np.ndarray:
        """One named signal, aligned to ``t``; see :data:`FEATURE_NAMES`."""
        axes = {'x': 0, 'y': 1, 'z': 2}
        if name.startswith('accel_') and name[-1] in axes and len(name) == 7:
            return self.accel[:, axes[name[-1]]].astype(np.float64)
        if name.startswith('gyro_') and name[-1] in axes and len(name) == 6:
            return self.gyro[:, axes[name[-1]]].astype(np.float64)
        if name == 'accel_mag':
            return self.accel_magnitude.astype(np.float64)
        if name == 'gyro_mag':
            return self.gyro_magnitude.astype(np.float64)
        if name == 'vedba':
            return self.vedba(gravity_window_sec).astype(np.float64)
        if name in ('pitch', 'roll'):
            pitch, roll = self.pitch_roll(gravity_window_sec)
            return pitch if name == 'pitch' else roll
        raise ValueError(f"Unknown IMU feature {name!r}; choose from {FEATURE_NAMES}")

    def feature_matrix(self, features: Sequence[str],
                       gravity_window_sec: float = 2.0) -> np.ndarray:
        """``(n_features, n)`` stack of :meth:`feature` outputs."""
        return np.vstack([self.feature(f, gravity_window_sec) for f in features])

    # --- views ----------------------------------------------------------------

    def slice(self, t_start: float, t_end: float) -> 'HeadstageImuData':
        """A copy restricted to ``t_start <= t < t_end``.

        Derived signals that use a gravity window are recomputed on the
        slice, so their first and last ``window_sec / 2`` seconds differ a
        little from the same rows computed on the full recording.
        """
        mask = (self.t >= t_start) & (self.t < t_end)
        return replace(self, t=self.t[mask], accel=self.accel[mask], gyro=self.gyro[mask],
                       metadata={**self.metadata, 'sliced': (float(t_start), float(t_end))})

    def to_dataframe(self, features: Optional[Sequence[str]] = None,
                     gravity_window_sec: float = 2.0) -> pd.DataFrame:
        """Columns = *features* (default: the six raw axes), index ``t_ephys``."""
        features = list(features) if features is not None else list(FEATURE_NAMES[:6])
        data = {f: self.feature(f, gravity_window_sec) for f in features}
        return pd.DataFrame(data, index=pd.Index(self.t, name='t_ephys'))


# ---------------------------------------------------------------------------
# Locating files
# ---------------------------------------------------------------------------

def find_imu_files(analog_dir: Union[str, Path]) -> Tuple[Dict[str, Path], Path]:
    """``({channel: path}, timestamps_path)`` inside one ``*.analog`` directory.

    Raises :class:`MissingCompanionFile` if the directory, a channel file or
    the timestamps file is missing.
    """
    analog_dir = Path(analog_dir)
    if not analog_dir.is_dir():
        raise MissingCompanionFile(f"Analog directory not found: {analog_dir}")
    channels: Dict[str, Path] = {}
    for ch in IMU_CHANNELS:
        matches = sorted(analog_dir.glob(f"*Headstage_{ch}.dat"))
        if not matches:
            raise MissingCompanionFile(f"No '*Headstage_{ch}.dat' in {analog_dir}")
        if len(matches) > 1:
            raise ValueError(f"Several '*Headstage_{ch}.dat' files in {analog_dir}: {matches}")
        channels[ch] = matches[0]
    ts = sorted(analog_dir.glob("*.timestamps.dat"))
    if not ts:
        raise MissingCompanionFile(f"No '*.timestamps.dat' in {analog_dir}")
    if len(ts) > 1:
        raise ValueError(f"Several '*.timestamps.dat' files in {analog_dir}: {ts}")
    return channels, ts[0]


def _ids_from_analog_dir(analog_dir: Path) -> Tuple[str, str]:
    stamp = RECORDING_STAMP_RE.search(analog_dir.name)
    return analog_dir.parent.name or 'unknown_animal', stamp.group(1) if stamp else 'unknown_recording'


def _source_signature(paths: Sequence[Path]) -> List[List]:
    out = []
    for p in paths:
        st = p.stat()
        out.append([p.name, int(st.st_size), int(st.st_mtime_ns)])
    return out


def _header_flags(header: Dict[str, str]) -> Dict[str, Optional[bool]]:
    def flag(key):
        val = header.get(key)
        return None if val is None else val.strip() not in ('0', 'false', 'False')
    return {'accelerometer': flag('accelerometer'), 'gyro': flag('gyro'),
            'magnetometer': flag('magnetometer')}


# ---------------------------------------------------------------------------
# Streaming decimation
# ---------------------------------------------------------------------------

def _payload(path: Path, expected: np.dtype) -> Tuple[Dict[str, str], int, int]:
    """``(header, offset, n_records)`` for one Trodes file, checking its Fields line."""
    header, offset = read_trodes_header(path)
    dtype = parse_fields(header.get('fields', ''))
    if len(dtype.names or ()) != 1 or dtype[0] != expected:
        raise ValueError(f"{path.name}: expected a single {expected} field, got {header.get('fields')!r}")
    n_bytes = path.stat().st_size - offset
    if n_bytes % expected.itemsize:
        raise ValueError(f"{path.name}: payload is not a whole number of {expected} records")
    return header, offset, n_bytes // expected.itemsize


def _decimate(channel_paths: Dict[str, Path], ts_path: Path, block: int) -> Dict:
    """Stream the channels and timestamps once; return per-bin means in raw LSB.

    Reads with ``np.fromfile`` from plain file handles, closed on exit, so
    nothing stays locked on Windows.
    """
    ts_dtype = np.dtype('<u4')
    ch_dtype = np.dtype('<i2')
    _, ts_offset, n = _payload(ts_path, ts_dtype)
    headers: Dict[str, Dict[str, str]] = {}
    offsets: Dict[str, int] = {}
    for ch, p in channel_paths.items():
        headers[ch], offsets[ch], n_ch = _payload(p, ch_dtype)
        if n_ch != n:
            raise ValueError(f"{p.name} has {n_ch} samples but {ts_path.name} has {n}")
    if n == 0:
        raise ValueError(f"{ts_path} holds no samples")

    with open(ts_path, 'rb') as f:
        f.seek(ts_offset)
        first = int(np.fromfile(f, dtype=ts_dtype, count=1)[0])
        f.seek(ts_offset + (n - 1) * ts_dtype.itemsize)
        last = int(np.fromfile(f, dtype=ts_dtype, count=1)[0])
    if last < first:
        raise ValueError(f"{ts_path.name}: last count {last} precedes first {first}")
    k0 = first // block
    n_bins = last // block - k0 + 1

    sums = np.zeros((len(IMU_CHANNELS), n_bins), dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    n_clip = np.zeros(len(IMU_CHANNELS), dtype=np.int64)
    n_gap_samples = 0
    n_gaps = 0
    n_duplicate_counts = 0
    prev_last: Optional[int] = None

    handles = {}
    try:
        f_ts = open(ts_path, 'rb')
        handles['ts'] = f_ts
        f_ts.seek(ts_offset)
        for ch, p in channel_paths.items():
            handles[ch] = open(p, 'rb')
            handles[ch].seek(offsets[ch])

        done = 0
        while done < n:
            m = min(_CHUNK_SAMPLES, n - done)
            ts = np.fromfile(f_ts, dtype=ts_dtype, count=m).astype(np.int64)
            if len(ts) != m:
                raise ValueError(f"{ts_path.name}: short read at sample {done}")
            steps = np.diff(ts) if prev_last is None else np.diff(np.r_[prev_last, ts])
            if (steps < 0).any():
                bad = int(np.flatnonzero(steps < 0)[0])
                raise ValueError(f"{ts_path.name}: sample counts go backwards near sample {done + bad}")
            # A repeated count (step 0) is a Trodes export artifact, present
            # identically in the .kilosort companion (cohort 9 merge day: 37 in
            # rat4678, 30 in rat5675, always one tick). Both samples land in the
            # same bin, so it only double-weights one 30 kHz sample of ~300.
            n_duplicate_counts += int(np.count_nonzero(steps == 0))
            gaps = steps[steps > 1]
            n_gaps += int(gaps.size)
            n_gap_samples += int((gaps - 1).sum())
            prev_last = int(ts[-1])

            k = ts // block - k0
            starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
            kk = k[starts]
            counts[kk] += np.diff(np.r_[starts, m])
            for c, ch in enumerate(IMU_CHANNELS):
                x = np.fromfile(handles[ch], dtype=ch_dtype, count=m)
                if len(x) != m:
                    raise ValueError(f"{channel_paths[ch].name}: short read at sample {done}")
                n_clip[c] += int(np.count_nonzero(np.abs(x.astype(np.int32)) >= CLIP_THRESHOLD_LSB))
                sums[c, kk] += np.add.reduceat(x.astype(np.float64), starts)
            done += m
    finally:
        for h in handles.values():
            h.close()

    with np.errstate(invalid='ignore', divide='ignore'):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).astype(np.float32)
    return {
        'k0': k0,
        'means_lsb': means,
        'header': headers[IMU_CHANNELS[0]],
        'n_raw_samples': int(n),
        'first_count': first,
        'last_count': last,
        'n_gaps': n_gaps,
        'n_gap_samples': n_gap_samples,
        'n_duplicate_counts': n_duplicate_counts,
        'clip_fraction': {ch: float(n_clip[c] / n) for c, ch in enumerate(IMU_CHANNELS)},
    }


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_path(cache_dir: Path, analog_dir: Path, animal: str, recording: str,
                sample_rate_hz: float) -> Path:
    digest = hashlib.sha1(str(analog_dir.resolve()).encode()).hexdigest()[:8]
    return cache_dir / f"{recording}_{animal}_{sample_rate_hz:g}Hz_{digest}.npz"


def _read_cache(path: Path, signature: List[List]) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta_json']))
            if meta.get('cache_format') != _CACHE_FORMAT:
                logger.info("IMU cache %s has an old format; recomputing", path.name)
                return None
            if meta.get('source_signature') != signature:
                logger.info("IMU cache %s is stale (source files changed); recomputing", path.name)
                return None
            return {'means_lsb': z['means_lsb'], **meta}
    except (OSError, ValueError, KeyError) as e:
        logger.warning("Could not read IMU cache %s (%s); recomputing", path, e)
        return None


def _write_cache(path: Path, payload: Dict) -> None:
    meta = {k: v for k, v in payload.items() if k != 'means_lsb'}
    meta['cache_format'] = _CACHE_FORMAT
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + '.tmp.npz')
        np.savez(tmp, means_lsb=payload['means_lsb'], meta_json=np.array(json.dumps(meta)))
        os.replace(tmp, path)
    except OSError as e:
        logger.warning("Could not write IMU cache %s: %s", path, e)


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_imu_data(analog_dir: Union[str, Path], *,
                  sample_rate_hz: float = 100.0,
                  force_reload: bool = False,
                  use_cache: bool = True,
                  cache_dir: Optional[Union[str, Path]] = None,
                  accel_scale: float = ACCEL_G_PER_LSB,
                  gyro_scale: float = GYRO_DPS_PER_LSB) -> HeadstageImuData:
    """Load one recording's headstage IMU from its ``*.analog`` directory.

    Parameters
    ----------
    analog_dir
        ``<rec>/<rat>/<stem>.analog``; see ``DataStorageManager.get_analog_path``.
    sample_rate_hz
        Output rate. Must divide 30000 evenly (100 Hz means 300-tick blocks).
        The IMU's own rate is ~104 Hz, so going above 100 Hz adds no
        information.
    force_reload, use_cache, cache_dir
        The decimated means are cached as ``.npz`` (default ``.cache/imu/``)
        and reused while the source files' sizes and mtimes are unchanged.
    accel_scale, gyro_scale
        Raw-to-physical conversion (g and deg/s per LSB). These are applied
        after the cache, so changing them never needs a reload.

    Raises
    ------
    MissingCompanionFile
        The directory, an IMU channel or the timestamps file is missing.
    ImuDisabled
        The header says both accelerometer and gyro were off (cohort 7).
    """
    analog_dir = Path(analog_dir)
    block_f = SAMPLE_RATE / float(sample_rate_hz)
    block = int(round(block_f))
    if block < 1 or abs(block - block_f) > 1e-9:
        raise ValueError(f"sample_rate_hz={sample_rate_hz} must divide {SAMPLE_RATE:g} evenly")

    channel_paths, ts_path = find_imu_files(analog_dir)
    flags = _header_flags(read_trodes_header(channel_paths[IMU_CHANNELS[0]])[0])
    if flags['accelerometer'] is False and flags['gyro'] is False:
        raise ImuDisabled(
            f"Headstage IMU was off for {analog_dir} (header: Accelerometer: 0, Gyro: 0); "
            "its analog channels are zeros, not a motionless animal")

    animal, recording = _ids_from_analog_dir(analog_dir)
    signature = _source_signature([ts_path, *channel_paths.values()])
    cache_root = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cache_file = _cache_path(cache_root, analog_dir, animal, recording, sample_rate_hz)

    payload = None
    from_cache = False
    if use_cache and not force_reload:
        payload = _read_cache(cache_file, signature)
        from_cache = payload is not None
    if payload is None:
        logger.info("Decimating IMU from %s to %g Hz (streams ~%.1f GB)", analog_dir,
                    sample_rate_hz, sum(s[1] for s in signature) / 1e9)
        payload = _decimate(channel_paths, ts_path, block)
        payload.update({
            'source_signature': signature,
            'block_samples': block,
            'sample_rate_hz': float(sample_rate_hz),
            'analog_dir': str(analog_dir),
        })
        if use_cache:
            _write_cache(cache_file, payload)

    means = np.asarray(payload['means_lsb'], dtype=np.float32)
    n_bins = means.shape[1]
    k = int(payload['k0']) + np.arange(n_bins, dtype=np.int64)
    t = (k * block + block / 2.0) / SAMPLE_RATE

    accel = (means[:3].T * accel_scale).astype(np.float32)
    gyro = (means[3:].T * gyro_scale).astype(np.float32)
    if flags['accelerometer'] is False:
        accel[:] = np.nan
    if flags['gyro'] is False:
        gyro[:] = np.nan
    for name, arr, on in (('accelerometer', accel, flags['accelerometer']),
                          ('gyro', gyro, flags['gyro'])):
        if on is not False and np.isfinite(arr).any() and not np.any(arr[np.isfinite(arr)]):
            logger.warning("%s: %s is flagged on but every sample is zero", analog_dir, name)

    metadata = {
        'analog_dir': str(analog_dir),
        'files': {ch: str(p) for ch, p in channel_paths.items()} | {'timestamps': str(ts_path)},
        'source_signature': signature,
        'imu_flags': flags,
        'header': payload['header'],
        'n_raw_samples': payload['n_raw_samples'],
        'first_count': payload['first_count'],
        'last_count': payload['last_count'],
        'n_gaps': payload['n_gaps'],
        'n_gap_samples': payload['n_gap_samples'],
        'n_duplicate_counts': payload.get('n_duplicate_counts', 0),
        'clip_fraction': payload['clip_fraction'],
        'block_samples': block,
        'accel_scale_g_per_lsb': accel_scale,
        'gyro_scale_dps_per_lsb': gyro_scale,
        'cache_file': str(cache_file) if use_cache else None,
        'loaded_from_cache': from_cache,
    }
    return HeadstageImuData(animal_id=animal, recording_id=recording, t=t, accel=accel,
                            gyro=gyro, sample_rate_hz=float(sample_rate_hz), metadata=metadata)


def load_imu_for_session(dsm, **kwargs) -> HeadstageImuData:
    """:func:`load_imu_data` on ``dsm.get_analog_path()`` (a ``DataStorageManager``)."""
    path = dsm.get_analog_path()
    if path is None:
        raise MissingCompanionFile(
            f"No '*.analog' directory resolved for {dsm.animal_id}/{dsm.session_id}")
    return load_imu_data(path, **kwargs)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _window_means(t: np.ndarray, values: np.ndarray, lo: np.ndarray, hi: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Means of *values* (n_features, n) over half-open ``[lo, hi)`` windows.

    Uses cumulative sums, so cost does not depend on window length. Returns
    ``(means, n_finite, n_total)``. The means have shape
    ``(n_features, *lo.shape)``. ``n_total`` counts grid samples in the
    window, NaN ones included.
    """
    finite = np.isfinite(values)
    cs = np.concatenate([np.zeros((values.shape[0], 1)),
                         np.cumsum(np.where(finite, values, 0.0), axis=1)], axis=1)
    cn = np.concatenate([np.zeros((values.shape[0], 1), dtype=np.int64),
                         np.cumsum(finite, axis=1)], axis=1)
    i_lo = np.searchsorted(t, lo, side='left')
    i_hi = np.searchsorted(t, hi, side='left')
    sums = cs[:, i_hi] - cs[:, i_lo]
    n_fin = cn[:, i_hi] - cn[:, i_lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        means = np.where(n_fin > 0, sums / np.maximum(n_fin, 1), np.nan)
    return means, n_fin, (i_hi - i_lo)


def bin_imu(imu: HeadstageImuData, bin_size_sec: float, t_start: float, t_end: float,
            features: Sequence[str] = DEFAULT_EVENT_FEATURES,
            gravity_window_sec: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """IMU features averaged into ``(n_features, n_bins)`` on a spike-binning grid.

    The edges are ``np.arange(t_start, t_end + bin_size_sec, bin_size_sec)``,
    the same as :func:`ingestion.kilosort_data_import.bin_spike_trains`, so the
    same arguments give the same bins as the firing-rate matrices. Each value
    is the **mean of the IMU samples inside the bin**, not a point sample. A
    bin with no finite samples is NaN.

    Returns ``(bin_centers, matrix)``.
    """
    edges = np.arange(t_start, t_end + bin_size_sec, bin_size_sec)
    values = imu.feature_matrix(features, gravity_window_sec)
    means, _, _ = _window_means(imu.t, values, edges[:-1], edges[1:])
    return (edges[:-1] + edges[1:]) / 2, means


def imu_event_features(imu: HeadstageImuData, event_times: np.ndarray,
                       time_window: Tuple[float, float] = (-1.0, 2.0),
                       time_bin_size: float = 0.5,
                       features: Sequence[str] = DEFAULT_EVENT_FEATURES,
                       gravity_window_sec: float = 2.0,
                       min_fill: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
    """Event-aligned IMU features: ``(X, valid)``.

    ``X`` has shape ``(n_events, n_features, n_bins)``. Each entry is the
    feature's mean over the half-open window ``[t + b0, t + b1)``. The bin
    edges are ``np.arange(time_window[0], time_window[1] + time_bin_size,
    time_bin_size)``, the same grid as
    ``analysis.event_decoding._lda_decoding.extract_firing_rate_features``,
    so bin *j* here is bin *j* of the firing-rate features.

    ``valid[i]`` is False when some bin of event *i* is incomplete: it holds
    fewer than ``min_fill`` of its expected samples (the event is outside the
    IMU window), or any NaN sample (it overlaps a recording gap). Drop those
    events rather than imputing them.
    """
    event_times = np.asarray(event_times, dtype=np.float64)
    edges = np.arange(time_window[0], time_window[1] + time_bin_size, time_bin_size)
    lo = event_times[:, None] + edges[None, :-1]
    hi = event_times[:, None] + edges[None, 1:]
    values = imu.feature_matrix(features, gravity_window_sec)
    means, n_fin, n_tot = _window_means(imu.t, values, lo, hi)
    expected = time_bin_size * imu.sample_rate_hz
    complete = (n_tot >= np.floor(min_fill * expected)) & (n_tot > 0)
    no_nan = (n_fin == n_tot[None, ...]).all(axis=0)
    valid = (complete & no_nan).all(axis=1) if len(event_times) else np.zeros(0, dtype=bool)
    return np.transpose(means, (1, 0, 2)), valid
