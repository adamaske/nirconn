"""The :class:`Epochs` container -- equal-length segments of one recording.

Connectivity is often estimated per experimental trial (event-locked epochs)
or per sliding window (dynamic connectivity) rather than over one continuous
recording. :class:`Epochs` is the shared segmentation primitive for both: it
holds a parent :class:`~nirconn.core.timeseries.NirsTimeSeries` plus a list of
equal-length sample windows, and yields each window as a plain
:class:`NirsTimeSeries` -- so every estimator works on epochs unchanged.

Two constructors cover the two use cases:

* :meth:`Epochs.from_events` -- windows locked to event onsets (trials).
* :meth:`Epochs.fixed_length` -- a regular grid of (optionally overlapping)
  windows, the substrate of sliding-window dynamic connectivity.

Both are defined in seconds and therefore require a known sampling frequency.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from .exceptions import DataError
from .timeseries import TIME_DIM, NirsTimeSeries


def _require_sfreq(ts: NirsTimeSeries, what: str) -> float:
    if not ts.sfreq:
        raise DataError(
            f"{what} is defined in seconds and needs a sampling frequency; "
            f"construct the NirsTimeSeries with sfreq=..."
        )
    return float(ts.sfreq)


class Epochs:
    """Equal-length segments of a :class:`NirsTimeSeries`.

    Iterating yields each segment as a :class:`NirsTimeSeries` (chromophore
    layout, channel labels and sampling frequency preserved), so an
    :class:`Epochs` plugs directly into any estimator or into
    :func:`nirconn.epoch_connectivity`.

    Build instances with :meth:`from_events` or :meth:`fixed_length` rather
    than calling the constructor directly.
    """

    __slots__ = ("_ts", "_starts", "_n_samples")

    def __init__(self, ts: NirsTimeSeries, starts: Sequence[int], n_samples: int):
        ts = NirsTimeSeries.coerce(ts)
        _require_sfreq(ts, "Epochs")
        if n_samples < 2:
            raise DataError(
                f"Epochs need at least 2 samples each, got {n_samples}."
            )
        if len(starts) == 0:
            raise DataError("Epochs needs at least one window.")
        bad = [s for s in starts if s < 0 or s + n_samples > ts.n_times]
        if bad:
            raise DataError(
                f"Epoch windows fall outside the recording "
                f"(0..{ts.n_times} samples): starts {bad} with "
                f"length {n_samples}."
            )
        self._ts = ts
        self._starts = [int(s) for s in starts]
        self._n_samples = int(n_samples)

    # -- constructors --------------------------------------------------------

    @classmethod
    def from_events(
        cls,
        ts: NirsTimeSeries,
        onsets: Sequence[float],
        *,
        tmin: float = 0.0,
        tmax: float,
        drop_bad: bool = False,
    ) -> Epochs:
        """Epochs locked to event onsets.

        Each epoch spans ``[onset + tmin, onset + tmax)`` seconds. Windows
        that fall outside the recording raise :class:`DataError`, unless
        ``drop_bad=True`` silently drops them (dropping *all* of them still
        raises).
        """
        ts = NirsTimeSeries.coerce(ts)
        sfreq = _require_sfreq(ts, "Epochs.from_events")
        if tmax <= tmin:
            raise DataError(f"tmax ({tmax}) must be greater than tmin ({tmin}).")

        n_samples = int(round((tmax - tmin) * sfreq))
        starts, bad = [], []
        for onset in onsets:
            start = int(round((float(onset) + tmin) * sfreq))
            if start < 0 or start + n_samples > ts.n_times:
                bad.append(float(onset))
            else:
                starts.append(start)

        if bad and not drop_bad:
            raise DataError(
                f"Events at {bad} s give windows outside the recording "
                f"(0..{ts.n_times / sfreq:g} s); pass drop_bad=True to skip "
                f"them."
            )
        if not starts:
            raise DataError("No event window falls inside the recording.")
        return cls(ts, starts, n_samples)

    @classmethod
    def fixed_length(
        cls,
        ts: NirsTimeSeries,
        duration: float,
        *,
        step: float | None = None,
    ) -> Epochs:
        """A regular grid of ``duration``-second windows.

        ``step`` is the spacing between consecutive window starts and defaults
        to ``duration`` (non-overlapping, back-to-back); a smaller ``step``
        gives overlapping sliding windows.
        """
        ts = NirsTimeSeries.coerce(ts)
        sfreq = _require_sfreq(ts, "Epochs.fixed_length")
        if duration <= 0:
            raise DataError(f"duration must be positive, got {duration}.")
        if step is None:
            step = duration
        if step <= 0:
            raise DataError(f"step must be positive, got {step}.")

        n_samples = int(round(duration * sfreq))
        step_samples = max(1, int(round(step * sfreq)))
        if n_samples > ts.n_times:
            raise DataError(
                f"A {duration:g} s window ({n_samples} samples) is longer than "
                f"the recording ({ts.n_times} samples at {sfreq:g} Hz)."
            )
        starts = list(range(0, ts.n_times - n_samples + 1, step_samples))
        return cls(ts, starts, n_samples)

    # -- properties ----------------------------------------------------------

    @property
    def parent(self) -> NirsTimeSeries:
        """The recording the epochs were cut from."""
        return self._ts

    @property
    def n_epochs(self) -> int:
        return len(self._starts)

    @property
    def n_samples(self) -> int:
        """Samples per epoch (all epochs are equal length)."""
        return self._n_samples

    @property
    def duration(self) -> float:
        """Epoch length in seconds."""
        return self._n_samples / float(self._ts.sfreq)

    @property
    def starts(self) -> list[int]:
        """Start of each epoch, in samples into the recording."""
        return list(self._starts)

    @property
    def start_times(self) -> np.ndarray:
        """Start of each epoch, in seconds."""
        return np.asarray(self._starts, dtype=float) / float(self._ts.sfreq)

    @property
    def center_times(self) -> np.ndarray:
        """Centre of each epoch, in seconds -- the natural time coordinate
        for time-resolved connectivity."""
        return self.start_times + self.duration / 2.0

    # -- access --------------------------------------------------------------

    def __len__(self) -> int:
        return self.n_epochs

    def __getitem__(self, i: int) -> NirsTimeSeries:
        start = self._starts[i]
        sub = self._ts.data.isel({TIME_DIM: slice(start, start + self._n_samples)})
        return NirsTimeSeries(sub, sfreq=self._ts.sfreq, name=self._ts.name)

    def __iter__(self) -> Iterator[NirsTimeSeries]:
        for i in range(self.n_epochs):
            yield self[i]

    def __repr__(self) -> str:
        return (
            f"Epochs({self.n_epochs} x {self.duration:g} s, "
            f"{self._ts.n_channels} ch)"
        )
