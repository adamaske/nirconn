"""Params-as-run: results echo the full effective parameter set.

Every declared schema key must be present on ``ConnectivityResult.params``
(and each matrix's ``params``) with the value the estimator actually ran with,
not just what the caller passed. Band-aware estimators must honor the
``band_low_hz``/``band_high_hz`` parameters.
"""

import numpy as np
import pytest

import nirconn as cn
from nirconn.core.registry import registered_estimators


@pytest.fixture
def data(rng):
    return rng.standard_normal((3, 1200))


def test_defaults_filled_for_every_schema_key():
    for name, klass in registered_estimators().items():
        est = klass()  # no caller-supplied params at all
        for spec in klass.param_schema:
            assert spec["key"] in est.params, (name, spec["key"])
            assert est.params[spec["key"]] == spec["default"], (name, spec["key"])


def test_result_params_echo_effective_values(data):
    res = cn.connectivity(data, method="pearson")
    assert res.params["compute_pvalues"] is True  # default, not caller-passed
    assert res.matrix.params["compute_pvalues"] is True

    res = cn.connectivity(data, method="partial", compute_pvalues=False)
    assert res.params == {"compute_pvalues": False, "shrinkage": 0.0}


def test_band_params_echoed_as_run(data):
    res = cn.connectivity(
        data, method="coherence", sfreq=5.0, band_low_hz=0.03, band_high_hz=0.07
    )
    assert res.params["band_low_hz"] == 0.03
    assert res.params["band_high_hz"] == 0.07

    # The legacy fmin/fmax aliases land in the canonical keys.
    res = cn.connectivity(data, method="coherence", sfreq=5.0, fmin=0.02, fmax=0.09)
    assert res.params["band_low_hz"] == 0.02
    assert res.params["band_high_hz"] == 0.09


@pytest.mark.parametrize("method", ["coherence", "plv", "wavelet_coherence"])
def test_band_params_are_honored(method, rng):
    # band_low_hz/band_high_hz must select the same band the legacy
    # fmin/fmax aliases do, and a different band must change the estimate.
    fs = 2.0
    n = 3000
    t = np.arange(n) / fs
    shared = np.sin(2 * np.pi * 0.05 * t)
    data = np.vstack(
        [
            shared + 0.3 * rng.standard_normal(n),
            shared + 0.3 * rng.standard_normal(n),
            rng.standard_normal(n),
        ]
    )

    new = cn.connectivity(
        data, method=method, sfreq=fs, band_low_hz=0.03, band_high_hz=0.07
    ).matrix.values
    legacy = cn.connectivity(
        data, method=method, sfreq=fs, fmin=0.03, fmax=0.07
    ).matrix.values
    np.testing.assert_allclose(new, legacy)

    other = cn.connectivity(
        data, method=method, sfreq=fs, band_low_hz=0.2, band_high_hz=0.5
    ).matrix.values
    assert not np.allclose(new, other)
