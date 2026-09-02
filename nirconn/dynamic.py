"""Epoch-averaged and dynamic (time-resolved) connectivity.

Two entry points build on the :class:`~nirconn.core.epochs.Epochs` primitive:

* :func:`epoch_connectivity` -- estimate connectivity per epoch (trial) and
  average across epochs, or return the per-epoch results.
* :func:`dynamic_connectivity` -- slide a window along the recording and keep
  every windowed matrix, returning a :class:`DynamicConnectivity` whose
  matrices carry a time coordinate (the window centres).

Averaging follows the package's cardinal statistics rule: correlation-valued
matrices are averaged in Fisher-*z* space and reported back in *r*-units;
everything else (coherence/PLV magnitudes, Granger indices) uses a plain
``nanmean``. Directed matrices get their diagonal reset to 0 after averaging.

Per-epoch p-values are *not* averaged -- an average of p-values is not a
p-value -- so averaged matrices carry ``pvalues=None``; use ``average=False``
to keep each epoch's own inference, or a group-level test across epochs.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from .core.epochs import Epochs
from .core.exceptions import DataError
from .core.registry import create_estimator
from .core.result import SOURCE_DIM, TARGET_DIM, ConnectivityMatrix, ConnectivityResult
from .core.timeseries import NirsTimeSeries
from .core.types import Chromophore, ConnectivityKind

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

TIME_COORD = "time"


def _average_stack(stack: np.ndarray, *, category: str, directed: bool) -> np.ndarray:
    """Average a ``(n_epochs, n, n)`` stack the statistically correct way."""
    if category == "correlation":
        from .stats.transforms import average_correlations

        avg = average_correlations(stack)
    else:
        with warnings.catch_warnings():
            # All-NaN edges legitimately average to NaN.
            warnings.simplefilter("ignore", category=RuntimeWarning)
            avg = np.nanmean(stack, axis=0)
    if directed:
        # A directed index has no self-influence; keep the diagonal at 0.
        np.fill_diagonal(avg, 0.0)
    return avg


def _variability_stack(stack: np.ndarray) -> np.ndarray:
    """Edge-wise standard deviation across a ``(n_windows, n, n)`` stack."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        std = np.nanstd(stack, axis=0)
    np.fill_diagonal(std, 0.0)
    return std


def _per_epoch_results(epochs: Epochs, method: str, **params):
    estimator = create_estimator(method, **params)
    results = [estimator.estimate(seg) for seg in epochs]
    return estimator, results


def epoch_connectivity(
    epochs: Epochs,
    method: str = "pearson",
    *,
    average: bool = True,
    **params,
) -> ConnectivityResult | list[ConnectivityResult]:
    """Estimate connectivity per epoch, optionally averaged across epochs.

    Parameters
    ----------
    epochs:
        An :class:`~nirconn.core.epochs.Epochs` (see
        :meth:`Epochs.from_events` / :meth:`Epochs.fixed_length`).
    method:
        Registered estimator name.
    average:
        When ``True`` (default), return one :class:`ConnectivityResult` whose
        matrices are the across-epoch average (Fisher-*z* for correlations,
        ``nanmean`` otherwise; ``pvalues=None``). When ``False``, return the
        list of per-epoch results untouched.
    **params:
        Estimator-specific parameters.
    """
    estimator, results = _per_epoch_results(epochs, method, **params)
    if not average:
        return results

    category = type(estimator).category
    first = results[0]
    matrices: dict[str, ConnectivityMatrix] = {}
    for chrom in first.chromophores:
        stack = np.stack([r[chrom].values for r in results])
        avg = _average_stack(stack, category=category, directed=first.directed)
        template = first[chrom]
        matrices[chrom] = ConnectivityMatrix(
            avg,
            template.labels,
            method=first.method,
            kind=first.kind,
            directed=first.directed,
            chromophore=chrom,
            pvalues=None,
            params=estimator.params,
        )

    return ConnectivityResult(
        matrices,
        method=first.method,
        kind=first.kind,
        directed=first.directed,
        params=estimator.params,
        provenance={
            **first.provenance,
            "n_epochs": epochs.n_epochs,
            "epoch_duration": epochs.duration,
            "averaging": "fisher_z" if category == "correlation" else "nanmean",
        },
    )


class DynamicConnectivity:
    """Time-resolved connectivity: one matrix per sliding window.

    Behaves like a mapping ``{chromophore: xarray.DataArray}`` where each
    array has dims ``(time, source, target)`` -- ``time`` holds the window
    centres in seconds. For the common single-chromophore case, :attr:`data`
    gives the one array directly.
    """

    __slots__ = (
        "_arrays",
        "method",
        "kind",
        "directed",
        "params",
        "provenance",
        "window",
        "step",
        "_category",
    )

    def __init__(
        self,
        arrays: Mapping[str, xr.DataArray],
        *,
        method: str,
        kind: ConnectivityKind = ConnectivityKind.FUNCTIONAL,
        directed: bool = False,
        category: str,
        window: float,
        step: float,
        params: Mapping | None = None,
        provenance: Mapping | None = None,
    ):
        if not arrays:
            raise DataError("DynamicConnectivity requires at least one array.")
        self._arrays: dict[str, xr.DataArray] = dict(arrays)
        self.method = method
        self.kind = ConnectivityKind(kind)
        self.directed = bool(directed)
        self.params = dict(params or {})
        self.provenance = dict(provenance or {})
        self.window = float(window)
        self.step = float(step)
        self._category = category

    # -- mapping access ------------------------------------------------------

    @property
    def chromophores(self) -> list[str]:
        return list(self._arrays.keys())

    @property
    def data(self) -> xr.DataArray:
        """The single ``(time, source, target)`` array, when there is exactly
        one chromophore."""
        if len(self._arrays) != 1:
            raise DataError(
                f"DynamicConnectivity holds {len(self._arrays)} chromophores "
                f"({self.chromophores}); index by chromophore instead, "
                f"e.g. dyn['HbO']."
            )
        return next(iter(self._arrays.values()))

    def __getitem__(self, chromophore: str) -> xr.DataArray:
        key = str(Chromophore.coerce(chromophore))
        if key in self._arrays:
            return self._arrays[key]
        if chromophore in self._arrays:
            return self._arrays[chromophore]
        raise DataError(
            f"No dynamic matrices for chromophore {chromophore!r}; "
            f"available: {self.chromophores}."
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)

    def items(self):
        return self._arrays.items()

    # -- coordinates ---------------------------------------------------------

    @property
    def times(self) -> np.ndarray:
        """Window-centre times in seconds (shared by every chromophore)."""
        first = next(iter(self._arrays.values()))
        return np.asarray(first.coords[TIME_COORD].values, dtype=float)

    @property
    def n_windows(self) -> int:
        first = next(iter(self._arrays.values()))
        return int(first.sizes[TIME_COORD])

    @property
    def labels(self) -> list[str]:
        first = next(iter(self._arrays.values()))
        return [str(x) for x in first.coords[SOURCE_DIM].values]

    # -- summaries -----------------------------------------------------------

    def _reduce(self, reducer, *, tag: str) -> ConnectivityResult:
        matrices = {
            chrom: ConnectivityMatrix(
                reducer(np.asarray(da.values)),
                self.labels,
                method=self.method,
                kind=self.kind,
                directed=self.directed,
                chromophore=chrom,
                params={**self.params, "dynamic_statistic": tag},
            )
            for chrom, da in self._arrays.items()
        }
        return ConnectivityResult(
            matrices,
            method=self.method,
            kind=self.kind,
            directed=self.directed,
            params={**self.params, "dynamic_statistic": tag},
            provenance={
                **self.provenance,
                "n_windows": self.n_windows,
                "window": self.window,
                "step": self.step,
            },
        )

    def mean(self) -> ConnectivityResult:
        """Across-window average (Fisher-*z* for correlations).

        With overlapping windows (``step < window``) interior samples are
        counted more than once, so this is the average *windowed*
        connectivity -- not the same estimand as connectivity over the whole
        recording.
        """
        return self._reduce(
            lambda stack: _average_stack(
                stack, category=self._category, directed=self.directed
            ),
            tag="mean",
        )

    def variability(self) -> ConnectivityResult:
        """Edge-wise standard deviation across windows -- the classic
        dynamic-connectivity variability map. Diagonal is 0."""
        return self._reduce(_variability_stack, tag="std")

    def edge_series(
        self, source: str, target: str, chromophore: str | None = None
    ) -> pd.Series:
        """One edge's weight over time, as a :class:`pandas.Series` indexed by
        window-centre time and named with the edge id (``src--tgt`` or
        ``src->tgt``)."""
        import pandas as pd

        da = self.data if chromophore is None else self[chromophore]
        sep = "->" if self.directed else "--"
        series = da.sel({SOURCE_DIM: source, TARGET_DIM: target})
        return pd.Series(
            np.asarray(series.values, dtype=float),
            index=pd.Index(self.times, name=TIME_COORD),
            name=f"{source}{sep}{target}",
        )

    def to_dataset(self) -> xr.Dataset:
        """Stack every chromophore's windowed matrices into one Dataset."""
        return xr.Dataset(dict(self._arrays))

    def __repr__(self) -> str:
        return (
            f"DynamicConnectivity({self.method}, {self.n_windows} windows x "
            f"{self.window:g} s (step {self.step:g} s), "
            f"chromophores={self.chromophores})"
        )


def dynamic_connectivity(
    data,
    method: str = "pearson",
    *,
    window: float,
    step: float | None = None,
    sfreq: float | None = None,
    channels=None,
    chromophores=None,
    chromophore=None,
    **params,
) -> DynamicConnectivity:
    """Sliding-window (time-resolved) connectivity.

    Parameters
    ----------
    data:
        A :class:`NirsTimeSeries`, NumPy array or :class:`xarray.DataArray`
        (same coercion as :func:`nirconn.connectivity`).
    method:
        Registered estimator name.
    window:
        Window length in seconds.
    step:
        Spacing between window starts in seconds; defaults to ``window``
        (non-overlapping). Use a smaller step for overlapping windows.
    sfreq, channels, chromophores, chromophore:
        Forwarded to :class:`NirsTimeSeries` when ``data`` is a raw array.
    **params:
        Estimator-specific parameters.

    Returns
    -------
    DynamicConnectivity
        Windowed matrices with a time coordinate (window centres), plus
        :meth:`~DynamicConnectivity.mean`,
        :meth:`~DynamicConnectivity.variability` and
        :meth:`~DynamicConnectivity.edge_series`.
    """
    if not isinstance(data, NirsTimeSeries):
        data = NirsTimeSeries(
            data,
            sfreq=sfreq,
            channels=channels,
            chromophores=chromophores,
            chromophore=chromophore,
        )

    epochs = Epochs.fixed_length(data, duration=window, step=step)
    estimator, results = _per_epoch_results(epochs, method, **params)
    first = results[0]
    centers = epochs.center_times
    # Report the spacing actually used: step is rounded to whole samples,
    # so at non-integer step*sfreq it differs from the requested value.
    if epochs.n_epochs > 1:
        effective_step = float(epochs.start_times[1] - epochs.start_times[0])
    else:
        effective_step = epochs.duration

    arrays: dict[str, xr.DataArray] = {}
    for chrom in first.chromophores:
        stack = np.stack([r[chrom].values for r in results])
        labels = first[chrom].labels
        arrays[chrom] = xr.DataArray(
            stack,
            dims=(TIME_COORD, SOURCE_DIM, TARGET_DIM),
            coords={
                TIME_COORD: centers,
                SOURCE_DIM: labels,
                TARGET_DIM: labels,
            },
            name=f"{method}_{chrom}",
        )

    return DynamicConnectivity(
        arrays,
        method=first.method,
        kind=first.kind,
        directed=first.directed,
        category=type(estimator).category,
        window=epochs.duration,
        step=effective_step,
        params=estimator.params,
        provenance={
            **first.provenance,
            "n_times": data.n_times,
            "n_windows": epochs.n_epochs,
        },
    )
