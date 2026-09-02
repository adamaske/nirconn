"""Tests for the Epochs container (nirconn.core.epochs)."""

import numpy as np
import pytest

import nirconn as cn
from nirconn.core.exceptions import DataError


@pytest.fixture
def ts(correlated_data):
    data, labels = correlated_data  # (4, 600)
    return cn.NirsTimeSeries(data, sfreq=10.0, channels=labels)


@pytest.fixture
def cube_ts(chromophore_cube):
    cube, labels = chromophore_cube  # (2, 4, 600)
    return cn.NirsTimeSeries(cube, sfreq=10.0, channels=labels)


class TestFixedLength:
    def test_non_overlapping_default(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=10.0)  # 100 samples each
        assert ep.n_epochs == 6
        assert len(ep) == 6
        for seg in ep:
            assert isinstance(seg, cn.NirsTimeSeries)
            assert seg.n_times == 100
            assert seg.n_channels == 4
            assert seg.sfreq == 10.0

    def test_overlapping_step(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=10.0, step=5.0)
        # starts at 0, 50, 100, ... last start <= 600 - 100 = 500 -> 11 epochs
        assert ep.n_epochs == 11
        assert ep.starts[0] == 0
        assert ep.starts[1] == 50

    def test_epoch_values_match_parent_slice(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=10.0, step=5.0)
        seg = ep[2]
        np.testing.assert_allclose(
            seg.to_numpy(), ts.to_numpy()[:, 100:200]
        )

    def test_start_and_center_times(self, ts):
        ep = cn.Epochs.fixed_length(ts, duration=10.0, step=5.0)
        np.testing.assert_allclose(ep.start_times[:3], [0.0, 5.0, 10.0])
        np.testing.assert_allclose(ep.center_times[:2], [5.0, 10.0])

    def test_requires_sfreq(self, correlated_data):
        data, labels = correlated_data
        ts = cn.NirsTimeSeries(data, channels=labels)  # no sfreq
        with pytest.raises(DataError):
            cn.Epochs.fixed_length(ts, duration=10.0)

    def test_duration_longer_than_data(self, ts):
        with pytest.raises(DataError):
            cn.Epochs.fixed_length(ts, duration=1000.0)

    def test_bad_duration_or_step(self, ts):
        with pytest.raises(DataError):
            cn.Epochs.fixed_length(ts, duration=0.0)
        with pytest.raises(DataError):
            cn.Epochs.fixed_length(ts, duration=10.0, step=-1.0)

    def test_chromophore_cube_preserved(self, cube_ts):
        ep = cn.Epochs.fixed_length(cube_ts, duration=20.0)
        seg = ep[0]
        assert seg.has_chromophore
        assert seg.chromophores == ["HbO", "HbR"]
        assert seg.n_times == 200


class TestFromEvents:
    def test_basic_event_windows(self, ts):
        ep = cn.Epochs.from_events(ts, onsets=[5.0, 25.0, 45.0], tmin=0.0, tmax=10.0)
        assert ep.n_epochs == 3
        assert ep.starts == [50, 250, 450]
        for seg in ep:
            assert seg.n_times == 100

    def test_negative_tmin(self, ts):
        ep = cn.Epochs.from_events(ts, onsets=[10.0], tmin=-2.0, tmax=8.0)
        assert ep.starts == [80]
        assert ep[0].n_times == 100

    def test_out_of_bounds_raises(self, ts):
        with pytest.raises(DataError):
            cn.Epochs.from_events(ts, onsets=[55.0], tmin=0.0, tmax=10.0)
        with pytest.raises(DataError):
            cn.Epochs.from_events(ts, onsets=[1.0], tmin=-2.0, tmax=5.0)

    def test_drop_bad_skips_out_of_bounds(self, ts):
        ep = cn.Epochs.from_events(
            ts, onsets=[5.0, 58.0], tmin=0.0, tmax=10.0, drop_bad=True
        )
        assert ep.n_epochs == 1
        assert ep.starts == [50]

    def test_all_bad_raises(self, ts):
        with pytest.raises(DataError):
            cn.Epochs.from_events(
                ts, onsets=[999.0], tmin=0.0, tmax=10.0, drop_bad=True
            )

    def test_tmax_not_greater_than_tmin(self, ts):
        with pytest.raises(DataError):
            cn.Epochs.from_events(ts, onsets=[5.0], tmin=5.0, tmax=5.0)

    def test_requires_sfreq(self, correlated_data):
        data, labels = correlated_data
        ts = cn.NirsTimeSeries(data, channels=labels)
        with pytest.raises(DataError):
            cn.Epochs.from_events(ts, onsets=[5.0], tmax=10.0)


def test_raw_constructor_requires_sfreq(correlated_data):
    data, labels = correlated_data
    no_sfreq = cn.NirsTimeSeries(data, channels=labels)
    with pytest.raises(DataError):
        cn.Epochs(no_sfreq, [0], 100)


def test_raw_constructor_accepts_ndarray_starts(ts):
    ep = cn.Epochs(ts, np.array([0, 100]), 100)
    assert ep.n_epochs == 2


def test_repr_smoke(ts):
    ep = cn.Epochs.fixed_length(ts, duration=10.0)
    assert "Epochs" in repr(ep)
    assert "6" in repr(ep)
