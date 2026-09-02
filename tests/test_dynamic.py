"""Tests for epoch-averaged and dynamic (time-resolved) connectivity."""

import numpy as np
import pytest

import nirconn as cn
from nirconn.core.exceptions import DataError
from nirconn.stats.transforms import average_correlations


@pytest.fixture
def ts(correlated_data):
    data, labels = correlated_data  # (4, 600) @ 10 Hz
    return cn.NirsTimeSeries(data, sfreq=10.0, channels=labels)


@pytest.fixture
def cube_ts(chromophore_cube):
    cube, labels = chromophore_cube
    return cn.NirsTimeSeries(cube, sfreq=10.0, channels=labels)


class TestEpochConnectivity:
    def test_averaged_result(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=20.0)
        res = cn.epoch_connectivity(ep, method="pearson")
        assert isinstance(res, cn.ConnectivityResult)
        m = res.matrix
        assert m.n == 4
        # Symmetric with unit diagonal.
        np.testing.assert_allclose(m.values, m.values.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(m.values), 1.0, atol=1e-6)
        # The strong A-B correlation survives averaging.
        assert m.values[0, 1] > 0.9
        # Averaged matrices carry no p-values.
        assert m.pvalues is None
        assert res.provenance["n_epochs"] == 3

    def test_average_false_returns_per_epoch_results(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=20.0)
        results = cn.epoch_connectivity(ep, method="pearson", average=False)
        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, cn.ConnectivityResult)
            assert r.matrix.pvalues is not None

    def test_averaging_is_fisher_z_for_correlations(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=20.0)
        per = cn.epoch_connectivity(ep, method="pearson", average=False)
        stack = np.stack([r.matrix.values for r in per])
        expected = average_correlations(stack)
        got = cn.epoch_connectivity(ep, method="pearson").matrix.values
        off = ~np.eye(4, dtype=bool)
        np.testing.assert_allclose(got[off], expected[off], atol=1e-12)

    def test_granger_uses_arithmetic_mean_and_zero_diagonal(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=30.0)
        per = cn.epoch_connectivity(ep, method="granger", order=2, average=False)
        stack = np.stack([r.matrix.values for r in per])
        expected = np.nanmean(stack, axis=0)
        np.fill_diagonal(expected, 0.0)
        avg = cn.epoch_connectivity(ep, method="granger", order=2)
        np.testing.assert_allclose(avg.matrix.values, expected, atol=1e-12)
        assert np.all(np.diag(avg.matrix.values) == 0.0)
        assert avg.directed

    def test_chromophore_cube(self, cube_ts):
        ep = cn.Epochs.fixed_length(cube_ts, duration=20.0)
        res = cn.epoch_connectivity(ep, method="pearson")
        assert set(res.chromophores) == {"HbO", "HbR"}


class TestDynamicConnectivity:
    def test_shapes_and_times(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=10.0, step=5.0)
        assert dyn.n_windows == 11
        da = dyn["HbO"] if "HbO" in dyn.chromophores else dyn.data
        assert da.shape == (11, 4, 4)
        # Window centers: 5.0, 10.0, ...
        np.testing.assert_allclose(dyn.times[:2], [5.0, 10.0])

    def test_windows_match_direct_estimates(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=20.0)
        direct = cn.connectivity(
            ts.to_numpy()[:, :200], method="pearson", sfreq=10.0
        ).matrix.values
        np.testing.assert_allclose(dyn.data.values[0], direct, atol=1e-12)

    def test_mean_matches_fisher_average(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=20.0)
        expected = average_correlations(dyn.data.values)
        mean = dyn.mean().matrix
        off = ~np.eye(4, dtype=bool)
        np.testing.assert_allclose(mean.values[off], expected[off], atol=1e-12)
        assert isinstance(mean, cn.ConnectivityMatrix)

    def test_variability(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=10.0, step=5.0)
        var = dyn.variability().matrix
        assert var.values.shape == (4, 4)
        off = ~np.eye(4, dtype=bool)
        assert np.all(var.values[off] >= 0)
        assert np.all(np.diag(var.values) == 0.0)

    def test_edge_series(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=10.0, step=5.0)
        s = dyn.edge_series("A", "B")
        assert len(s) == dyn.n_windows
        np.testing.assert_allclose(s.index.values, dyn.times)
        np.testing.assert_allclose(
            s.values, dyn.data.sel(source="A", target="B").values
        )
        assert s.name == "A--B"

    def test_raw_array_input(self, correlated_data):
        data, labels = correlated_data
        dyn = cn.dynamic_connectivity(
            data, method="pearson", window=20.0, sfreq=10.0, channels=labels
        )
        assert dyn.n_windows == 3
        assert dyn.data.coords["source"].values.tolist() == labels

    def test_requires_sfreq(self, correlated_data):
        data, labels = correlated_data
        with pytest.raises(DataError):
            cn.dynamic_connectivity(data, method="pearson", window=20.0)

    def test_window_too_long(self, ts):
        with pytest.raises(DataError):
            cn.dynamic_connectivity(ts, method="pearson", window=100.0)

    def test_chromophore_cube(self, cube_ts):
        dyn = cn.dynamic_connectivity(cube_ts, method="pearson", window=20.0)
        assert set(dyn.chromophores) == {"HbO", "HbR"}
        assert dyn["HbO"].shape == (3, 4, 4)
        with pytest.raises(DataError):
            _ = dyn.data  # ambiguous with two chromophores

    def test_effective_step_reported(self, ts):
        # 0.33 s at 10 Hz rounds to 3 samples = 0.3 s effective spacing.
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=10.0, step=0.33)
        assert dyn.step == pytest.approx(0.3)
        np.testing.assert_allclose(np.diff(dyn.times), 0.3)

    def test_to_dataset(self, cube_ts):
        dyn = cn.dynamic_connectivity(cube_ts, method="pearson", window=20.0)
        ds = dyn.to_dataset()
        assert set(ds.data_vars) == {"HbO", "HbR"}
        assert ds["HbO"].dims == ("time", "source", "target")

    def test_repr_smoke(self, ts):
        dyn = cn.dynamic_connectivity(ts, method="pearson", window=10.0)
        assert "DynamicConnectivity" in repr(dyn)
        assert "pearson" in repr(dyn)
