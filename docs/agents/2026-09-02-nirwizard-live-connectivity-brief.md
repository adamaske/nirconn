# Brief: nirconn public API for NIRWizard live connectivity

**Date:** 2026-09-02. **Source:** NIRWizard's approved design
(`~/dev/nirwizard/docs/superpowers/specs/2026-09-02-nirconn-live-connectivity-design.md`,
§2) plus the rollout plan's cross-repo decisions
(`~/dev/nirwizard/docs/nirconn-connectivity-plan.md`). This brief is the
contract; anything not listed stays nirconn-internal and may change freely.

## Superseded: nirconn ships no worker

**Decision (binds both repos):** the worker-protocol shim lives in NIRWizard
(`python/nirconn_worker.py` over there — framing only). `nirconn/worker.py`
and its `python -m nirconn.worker` entry point are **superseded** — delete the
module and `tests/test_worker.py`, and update `CONTEXT.md`/`CLAUDE.md`
accordingly. nirconn's deliverable is the clean public API below; no method
knowledge is ever hardcoded in NIRWizard, and no protocol knowledge lives in
nirconn. (The `"cmd"` verb-field sketch in `CONTEXT.md` is superseded too —
NIRWizard's shim owns the protocol and uses `"type"`.)

## Deliverable 1 — `nirconn.describe()`

A new top-level function (exported from `nirconn/__init__.py`) returning a
JSON-serializable dict built **from the `@register_estimator` registry** (no
parallel hand-maintained table). Exact wire shape (camelCase keys, this is
pinned by a fixture test in NIRWizard — do not deviate):

```json
{
  "version": "<nirconn.__version__>",
  "estimators": [
    {
      "id": "pearson",
      "label": "Pearson correlation",
      "kind": "functional",
      "category": "correlation",
      "description": "one line",
      "directed": false,
      "bandRole": "prefilter",
      "params": [
        {
          "key": "compute_pvalues",
          "label": "Compute p-values",
          "type": "bool",
          "default": true,
          "min": null,
          "max": null,
          "choices": null,
          "unit": null
        }
      ]
    }
  ],
  "graphMetrics": {
    "params": [
      {"key": "threshold", "label": "Edge threshold", "type": "float",
       "default": 0.5, "min": 0.0, "max": 1.0, "choices": null, "unit": "|r|"},
      {"key": "weighted", "label": "Weighted graph", "type": "bool",
       "default": true, "min": null, "max": null, "choices": null, "unit": null}
    ],
    "metrics": [
      {"id": "degree", "label": "Degree / strength", "scope": "nodal",
       "description": "one line"}
    ]
  }
}
```

Rules:

- `id` is the registry key. `kind` is `"functional" | "effective"`.
- `category` is `"correlation"` (pearson, spearman, partial), `"spectral"`
  (coherence, plv, wavelet_coherence), `"effective"` (granger). Add a
  `category: ClassVar[str]` to the estimator classes so the registry carries
  it — `describe()` must read class attributes, not a lookup table.
- `bandRole` is `"prefilter"` (time-domain: pearson, spearman, partial,
  granger — the caller band-filters before calling) or `"param"` (band-aware:
  coherence, plv, wavelet_coherence — the band arrives as estimator params).
  Also a `ClassVar` on the classes. Band-aware estimators must accept
  `band_low_hz` / `band_high_hz` float params (declared in their schema, with
  sensible defaults 0.01/0.1) and honor them in the estimate.
- `params` is the estimator's **declared schema**: introduce a
  `param_schema: ClassVar[list[dict]]` on each estimator class describing its
  `__init__` keyword parameters — every key must be accepted by `__init__`.
  `type` ∈ `"float" | "int" | "bool" | "enum"`; `choices` (list of strings)
  only for enum; `min`/`max`/`unit` optional (emit `null` when absent — always
  emit every key so the shape is stable).
- `graphMetrics.metrics` lists what `nirconn.graph.metrics.graph_metrics`
  actually computes, `scope` ∈ `"nodal" | "global"`.
- Every estimator in the registry must appear; a registered estimator with no
  `param_schema` is a test failure in nirconn's own suite.

## Deliverable 2 — params-as-run echo

`ConnectivityResult.params` must be the **defaults-filled** parameter set the
estimator actually ran with (every schema key present with its effective
value), not just the caller-supplied kwargs. Today `self.params = params`
keeps only what was passed; fill from the schema defaults (or from the bound
`__init__` values). Add a test.

## Deliverable 3 — CSV metadata header

nirconn's CSV edge-table writers must emit the `# key: value` metadata header
that NIRWizard's importer already parses (see
`~/dev/nirwizard/src-tauri/src/analysis/connectivity/import.rs` and
`docs/OUTPUT_FORMAT.md` here): at minimum `# nirconn_version`, `# method`,
`# chromophore`, `# directed`, `# params: <json>`, plus `# band_low_hz` /
`# band_high_hz` when a band applied, and `# test` / `# correction` /
`# alpha` when inference ran. Closes the known §8.8 gap.

## Deliverable 4 — version + release

- Keep `__version__` the single source of truth; `describe()` reports it.
- Bump to **0.3.0**, commit, and tag `v0.3.0`. NIRWizard gates on ≥ 0.3.0.

## Deliverable 5 — the real describe JSON

After implementing, write the actual output to `docs/describe-0.3.0.json`:

```bash
python -c "import json, nirconn; print(json.dumps(nirconn.describe(), indent=2))" > docs/describe-0.3.0.json
```

NIRWizard replaces its hand-authored contract fixture with this file verbatim.

## Phase 4 hooks (do not build now, do not foreclose)

Group entry points will later be reached through `Study` /
`GroupConnectivity` + `stats/group.py`; the future worker verbs are named
`group_compute` / `group_test`. Nothing to do beyond not renaming those
surfaces casually.

## Quality bar

- `python -m pytest tests` green; new tests for `describe()` shape (every
  registered estimator appears, every param key is accepted by `__init__`),
  params-as-run, CSV header round-trip.
- No new dependencies.
