"""``nirconn.describe()`` -- the machine-readable capability catalog.

One JSON-serialisable dict describing everything a UI needs to offer nirconn's
analyses without hardcoding method knowledge: every registered estimator (id,
labels, category, band handling, declared parameter schema) plus the graph
metric battery. Built entirely from the ``@register_estimator`` registry and
the catalogs that live next to the implementations -- there is no parallel
hand-maintained table.

The wire shape (camelCase keys, every parameter descriptor carrying the full
key set with ``null`` for absent fields) is a **stable contract**: NIRWizard
pins it with a fixture generated from this very function
(``docs/describe-<version>.json``). Extend additively; never rename keys.
"""

from __future__ import annotations

from ._version import __version__
from .core.registry import registered_estimators

#: Every key a parameter descriptor carries on the wire, always emitted (with
#: ``null`` when the schema row omits the field) so the shape is stable.
_PARAM_WIRE_KEYS = ("key", "label", "type", "default", "min", "max", "choices", "unit")


def _param_entry(spec: dict) -> dict:
    return {k: spec.get(k) for k in _PARAM_WIRE_KEYS}


def describe() -> dict:
    """Describe nirconn's capabilities as a JSON-serialisable dict.

    Returns ``{"version", "estimators", "graphMetrics"}`` where each estimator
    entry is ``{"id", "label", "kind", "category", "description", "directed",
    "bandRole", "params"}`` and ``graphMetrics`` carries the parameter schema
    and metric list of :func:`nirconn.graph.metrics.graph_metrics`.
    """
    from .graph.metrics import GRAPH_METRIC_PARAMS, GRAPH_METRICS

    estimators = []
    for name, klass in sorted(registered_estimators().items()):
        estimators.append(
            {
                "id": name,
                "label": klass.label or name,
                "kind": str(klass.kind),
                "category": klass.category,
                "description": (klass.__doc__ or "").strip().split("\n")[0],
                "directed": bool(klass.directed),
                "bandRole": klass.band_role,
                "params": [_param_entry(s) for s in klass.param_schema],
            }
        )

    return {
        "version": __version__,
        "estimators": estimators,
        "graphMetrics": {
            "params": [_param_entry(s) for s in GRAPH_METRIC_PARAMS],
            "metrics": [
                {
                    "id": m["id"],
                    "label": m["label"],
                    "scope": m["scope"],
                    "description": m["description"],
                }
                for m in GRAPH_METRICS
            ],
        },
    }
