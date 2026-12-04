"""
Exceptions that say *which* piece of data is missing.

Every one subclasses :class:`FileNotFoundError`, which is what these paths
raised before, so existing ``except FileNotFoundError`` handlers still catch
them; new code can tell the cases apart:

- :class:`DataRootUnavailable` — a configured root (ephys, video, tracking,
  events) is not reachable at all. On this project that almost always means
  the ``//nearline`` share is not mounted, not that data is absent.
- :class:`RecordingNotFound` — the root is there, but no session / animal /
  recording matches the requested id.
- :class:`MissingCompanionFile` — the recording exists and its primary files
  are present, but a file needed to load it is not (e.g. the
  ``*.timestamps.dat`` beside ``kilosort4/``).

One exception is not about a missing file and is not a ``FileNotFoundError``:
:class:`ImuDisabled` (a ``ValueError``). There the file exists but holds no
data, because the sensor was off.
"""


class DataRootUnavailable(FileNotFoundError):
    """A configured data root does not exist or cannot be reached."""


class RecordingNotFound(FileNotFoundError):
    """No session, animal or recording matches the requested id."""


class MissingCompanionFile(FileNotFoundError):
    """A recording's primary files exist but a file needed to load it does not."""


class ImuDisabled(ValueError):
    """The headstage IMU was switched off for this recording.

    Not a :class:`FileNotFoundError`: the ``*.analog`` export exists, but its
    Trodes header says ``Accelerometer: 0`` and ``Gyro: 0`` and every
    Headstage channel is zeros (all of cohort 7). Raised so that no caller
    ever reads those zeros as a motionless animal.
    """
