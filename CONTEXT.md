# nirconn — ubiquitous language

## Bridge terms

- **Worker (superseded here)** — nirconn ships **no** worker process. The
  worker-protocol shim NIRWizard drives lives in the NIRWizard repo
  (`python/nirconn_worker.py`, framing only, `"type"`-keyed messages);
  `nirconn/worker.py` and `python -m nirconn.worker` (the old `"cmd"`-keyed
  sketch) were deleted in 0.3.0. No protocol knowledge lives in nirconn, and no
  method knowledge is hardcoded in NIRWizard.
- **Capability catalog** — `nirconn.describe()`: the JSON-serialisable dict of
  every registered estimator (id, label, kind, category, bandRole, declared
  param schema) plus the graph-metric battery. The one surface a UI reads to
  offer nirconn's methods; built from the `@register_estimator` registry, never
  a hand-maintained table. Pinned by a NIRWizard fixture generated from it
  (`docs/describe-<version>.json`).
- **Params-as-run** — a result's `params` carries **every** declared schema key
  with its effective value (defaults filled), not just the caller-supplied
  kwargs; this is what the CSV metadata header's `params` JSON echoes.
- **Band role** — how a frequency band reaches an estimator: `prefilter`
  (time-domain methods; the caller band-filters first) or `param` (band-aware
  methods take `band_low_hz`/`band_high_hz` estimator params).
- **Metadata header** — the leading `# key: value` lines
  `cn.tables.write_edges_csv` puts on an edge-table CSV (version, method,
  chromophore, directed, params JSON, band, inference framing); the
  language-agnostic provenance parsers like NIRWizard consume. Spec in
  `docs/OUTPUT_FORMAT.md` §2.
- **Group hooks (future)** — group entry points will be reached through
  `Study`/`GroupConnectivity` + `stats/group.py`; the future worker verbs are
  named `group_compute`/`group_test`. Don't rename these surfaces casually.

## Analysis terms

- **Estimator** — a registered connectivity method (pearson, plv, granger, …);
  the registry's names are the `id`s `describe()` advertises and what
  `cn.connectivity(method=...)` selects.
- **Chromophore** — HbO or HbR; one connectivity call computes matrices for all
  chromophores in the data, and the caller selects which to display.
