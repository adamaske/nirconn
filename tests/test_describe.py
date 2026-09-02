"""Tests for nirconn.describe() -- the machine-readable capability catalog.

The wire shape is a pinned cross-repo contract (NIRWizard holds a fixture
generated from describe()); these tests hold nirconn's side of it.
"""

import inspect
import json

import numpy as np
import pytest

import nirconn as cn
from nirconn.core.registry import registered_estimators

ESTIMATOR_KEYS = {
    "id", "label", "kind", "category", "description", "directed",
    "bandRole", "params",
}
PARAM_KEYS = {"key", "label", "type", "default", "min", "max", "choices", "unit"}
METRIC_KEYS = {"id", "label", "scope", "description"}


@pytest.fixture(scope="module")
def desc():
    return cn.describe()


def test_top_level_shape(desc):
    assert set(desc) == {"version", "estimators", "graphMetrics"}
    assert desc["version"] == cn.__version__
    assert set(desc["graphMetrics"]) == {"params", "metrics"}


def test_is_json_serializable(desc):
    rt = json.loads(json.dumps(desc))
    assert rt == desc


def test_every_registered_estimator_appears(desc):
    ids = [e["id"] for e in desc["estimators"]]
    assert sorted(ids) == sorted(registered_estimators())
    assert len(ids) == len(set(ids))


def test_estimator_entry_shape(desc):
    for entry in desc["estimators"]:
        assert set(entry) == ESTIMATOR_KEYS, entry["id"]
        assert entry["kind"] in {"functional", "effective"}
        assert entry["category"] in {"correlation", "spectral", "effective"}
        assert entry["bandRole"] in {"prefilter", "param"}
        assert isinstance(entry["directed"], bool)
        assert entry["label"]
        assert entry["description"]
        for p in entry["params"]:
            assert set(p) == PARAM_KEYS, (entry["id"], p)
            assert p["type"] in {"float", "int", "bool", "enum"}
            if p["type"] == "enum":
                assert p["choices"], (entry["id"], p["key"])
            else:
                assert p["choices"] is None


def test_shipped_categories_and_band_roles(desc):
    got = {e["id"]: (e["category"], e["bandRole"]) for e in desc["estimators"]}
    assert got == {
        "pearson": ("correlation", "prefilter"),
        "spearman": ("correlation", "prefilter"),
        "partial": ("correlation", "prefilter"),
        "coherence": ("spectral", "param"),
        "plv": ("spectral", "param"),
        "wavelet_coherence": ("spectral", "param"),
        "granger": ("effective", "prefilter"),
    }


def test_every_estimator_declares_its_own_param_schema():
    # A registered estimator without a declared (non-empty) schema is a bug:
    # describe() would silently advertise it as parameterless.
    for name, klass in registered_estimators().items():
        assert "param_schema" in vars(klass), f"{name} inherits param_schema"
        assert klass.param_schema, f"{name} declares an empty param_schema"


def test_every_schema_key_is_accepted_by_init():
    for name, klass in registered_estimators().items():
        sig = inspect.signature(klass.__init__)
        named = {
            p.name
            for p in sig.parameters.values()
            if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        }
        for spec in klass.param_schema:
            assert spec["key"] in named, (
                f"{name}: schema key {spec['key']!r} is not an explicit "
                f"__init__ keyword parameter"
            )
        # And the defaults actually construct a working estimator.
        klass(**{s["key"]: s["default"] for s in klass.param_schema})


def test_band_aware_estimators_declare_band_params(desc):
    for entry in desc["estimators"]:
        keys = {p["key"] for p in entry["params"]}
        if entry["bandRole"] == "param":
            assert {"band_low_hz", "band_high_hz"} <= keys, entry["id"]
        else:
            assert not ({"band_low_hz", "band_high_hz"} & keys), entry["id"]


def test_graph_metric_params_accepted_by_graph_metrics(desc):
    from nirconn.graph.metrics import graph_metrics

    sig = inspect.signature(graph_metrics)
    for p in desc["graphMetrics"]["params"]:
        assert set(p) == PARAM_KEYS
        assert p["key"] in sig.parameters


def test_graph_metrics_list_matches_computation(desc):
    pytest.importorskip("networkx")
    from nirconn.graph.metrics import graph_metrics

    rng = np.random.default_rng(0)
    m = cn.connectivity(rng.standard_normal((5, 300)), method="pearson").matrix
    out = graph_metrics(m)
    for metric in desc["graphMetrics"]["metrics"]:
        assert set(metric) == METRIC_KEYS
        assert metric["scope"] in {"nodal", "global"}
        if metric["scope"] == "global":
            assert metric["id"] in out, metric["id"]
        else:
            assert metric["id"] in out["nodal"], metric["id"]
