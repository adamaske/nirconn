# nirconn — project guide for Claude

## What this project is

**nirconn** (`import nirconn as cn`) is a Python package for functional and
effective connectivity analysis of fNIRS data. It covers the full pipeline:
preprocessed haemoglobin time series → connectivity estimation → group-level
statistics → graph metrics → visualisation and reporting.

The package lives at `C:\Users\adama\dev\cedanirs\` (the *folder* kept the old
name; the *package* is `nirconn/`).

---

## Install

```bash
pip install -e .          # core (numpy, scipy, xarray, pandas, matplotlib, networkx)
pip install -e .[io]      # + h5py for the native SNIRF reader
pip install -e .[dev]     # + pytest, ruff
```

The editable install is mandatory — do not install from PyPI.

---

## Running tests

```bash
python -m pytest          # full suite (~147 tests, ~10-25 s)
python -m pytest tests/test_estimators.py   # estimators only
```

All tests must pass before committing. The three RuntimeWarning lines from
`test_group.py` (scipy precision loss on near-identical data) are expected and
harmless.

---

## Package layout

```
nirconn/
  api.py                  connectivity() — the one-liner entry point
  dynamic.py              epoch_connectivity() + dynamic_connectivity() / DynamicConnectivity
  describe.py             describe() — machine-readable capability catalog (see below)
  _version.py             __version__ — the single source of truth for the version
  core/
    types.py              Chromophore, ConnectivityKind, Domain enums
    exceptions.py         CedanirsError hierarchy (DataError, DependencyError, ...)
    timeseries.py         NirsTimeSeries — (chromophore, channel, time) xarray cube
    result.py             ConnectivityMatrix / ConnectivityResult
    epochs.py             Epochs — event-locked / fixed-length segments of one recording
    group.py              Study + GroupConnectivity — group data model
    registry.py           @register_estimator / get / create / list / registered_estimators
  estimators/
    base.py               ConnectivityEstimator ABC; _surrogate_pvalues helper
    functional/           pearson, spearman, partial, coherence, plv, wavelet_coherence
    effective/            granger (directed, F-test p-values)
  stats/
    significance.py       correlation_pvalues, fdr_correction, bonferroni_correction
    transforms.py         fisher_z, inverse_fisher_z, average_correlations
    surrogates.py         phase_randomize, surrogate_pvalues (Theiler 1992)
    group.py              one_sample, two_sample, paired, regression, nbs
    _results.py           GroupStatResult, NBSResult
  graph/                  networkx graph + metrics (graph_metrics, etc.)
  io/                     native h5py SNIRF reader: read_snirf, read_timeseries
  tables.py               significant_edges_table, nodal_summary_table, ...,
                          write_edges_csv (edge CSV + `# key: value` metadata header)
  viz/
    matrix.py             ConnectivityMatrix heatmap
    poster.py             build_poster() — 8-panel figure
  report/                 summarize_result, result_report() JSON, summarize_group
  preprocessing/          Preprocessor (cedalion backend, lazy)
tests/                    pytest suite — one file per module
examples/
  generate_outputs.py     deterministic synthetic two-group outputs → examples/output/
  sivert_writing/         real-data case study (6 subj × 4 conditions)
    run_connectivity.py   Pearson → output/
    run_wavelet.py        wavelet coherence → output_wavelet/
    run_granger.py        Granger causality → output_granger/
docs/
  OUTPUT_FORMAT.md        machine-readable output contract (CSV/JSON schemas)
```

---

## Key design rules

### Adding a new estimator

1. Create `nirconn/estimators/functional/<name>.py` (or `effective/`).
2. Subclass `ConnectivityEstimator`, set `name`, `label`, `category`
   (`correlation`/`spectral`/`effective`), `band_role` (`prefilter`/`param`),
   `kind`, `directed`, `domain`, and a `param_schema` (every key must be an
   explicit `__init__` keyword; `tests/test_describe.py` enforces all of this).
   Band-aware (`band_role = "param"`) estimators take `band_low_hz`/`band_high_hz`.
3. Implement `_estimate(self, x: np.ndarray) -> EstimateOutput` on a 2-D
   `(channel, time)` array. Return `EstimateOutput(matrix, pvalues)`.
4. Decorate with `@register_estimator(name="...")`.
5. Import in the package's `functional/__init__.py` (or `effective/`).
6. Export from `nirconn/__init__.py`.
7. Add tests in `tests/test_estimators.py`.
8. Regenerate `docs/describe-<version>.json` if the catalog contract changed.

For estimators without analytic p-values (PLV, coherence, WTC), split the math
into a `_statistic(self, x)` method and call `self._surrogate_pvalues(x,
self._statistic)` to support the `surrogates=` opt-in.

### Statistics cardinal rule

- **Aggregate and test in Fisher-z space; report in r-units.**
- `average_correlations()` = `inverse_fisher_z(nanmean(fisher_z(matrices)))`.
- `one_sample` / `two_sample` / `paired` / `regression` all work in z-space.
- GCI (Granger) values are not correlations — use `fisher=False` averaging and
  arithmetic nanmean; see `run_granger.py` for the pattern.

### Group pipeline

```python
study = cn.Study(name="...")
study.add(subject_id, result, condition=..., group=...)

g = study.group("HbO", condition="rest", min_coverage=0.5)
stat = g.one_sample(alpha=0.05, correction="fdr_bh")

stat.table()            # pandas DataFrame — significant edges
cn.build_poster(stat, group_mean=g.mean())
```

### Epochs & dynamic connectivity

```python
ep = cn.Epochs.from_events(ts, onsets=[10, 70, 130], tmin=0.0, tmax=20.0)
ep = cn.Epochs.fixed_length(ts, duration=30.0, step=15.0)   # step defaults to duration

res = cn.epoch_connectivity(ep, method="pearson")           # across-epoch average
per = cn.epoch_connectivity(ep, method="pearson", average=False)  # list of results

dyn = cn.dynamic_connectivity(ts, method="pearson", window=30.0, step=5.0)
dyn.data          # (time, source, target) DataArray; dyn["HbO"] when 3-D
dyn.mean(); dyn.variability(); dyn.edge_series("S1_D1", "S2_D2")
```

- Averaging obeys the cardinal rule automatically: Fisher-z for
  `category == "correlation"`, arithmetic nanmean otherwise; directed
  diagonals reset to 0.
- Averaged matrices carry `pvalues=None` (a mean of p-values is not a
  p-value); use `average=False` to keep per-epoch inference.
- Both epoching constructors are in seconds and require `sfreq`.

### Directed matrices (Granger)

- `matrix[src, tgt]` = influence of `src` on `tgt` (row = source, col = target).
- `edges()` lists all N×(N-1) ordered pairs.
- Diagonal is 0 (not 1) for GCI — set explicitly after any averaging.
- Poster threshold must be scaled to GCI magnitude (~0.05, not 0.5).

---

## SNIRF loading

```python
ts = cn.read_timeseries("sub01.snirf", bandpass=(0.01, 0.1))
# Returns NirsTimeSeries with HbO/HbR chromophores, sfreq set.
# Native h5py reader — no MNE needed for already-processed files.
```

The Sivert dataset lives at `~/nirs/sivertdata/relabeled/results/<condition>/`.
Pass `SIVERT_ROOT` env var to the analysis scripts to point at it.

---

## Surrogate significance

Coherence, PLV and wavelet coherence support empirical p-values:

```python
m = cn.connectivity(ts, method="plv", sfreq=10.0,
                    band_low_hz=0.01, band_high_hz=0.1,
                    surrogates=500, surrogate_seed=0).matrix
```

(`fmin`/`fmax` remain accepted as legacy aliases. PLV band-passes to
0.01–0.1 Hz by default; pass `band_low_hz=None, band_high_hz=None` for
pre-filtered data.)

Surrogates are Fourier phase-randomised (Theiler 1992): per-channel independent
random phases, preserving each channel's power spectrum. The null is one-sided
("greater"). Note: pure-sinusoid test data defeats the surrogate (the power
spectrum is a single spike, so surrogates stay phase-locked). Use broadband data.

---

## Output format

`docs/OUTPUT_FORMAT.md` is the stable parsing contract. Key points:
- Edge ID: `src--tgt` (undirected) or `src->tgt` (directed).
- `p` = raw p-value; `q` = FDR-corrected; `significant` = bool.
- NaN → empty field in CSV; booleans as `True`/`False`.
- Parse by column name, not position.
- The `result_report()` JSON is the canonical machine-readable single-subject summary.
- `cn.tables.write_edges_csv` writes edge CSVs with the `# key: value` metadata
  header (version, method, chromophore, directed, params-as-run JSON, band,
  inference framing) that external importers parse.

---

## NIRWizard bridge

nirconn ships **no worker process** — the worker-protocol shim lives in the
NIRWizard repo (`python/nirconn_worker.py`, framing only). nirconn's side of
the contract is the clean public API:

- `nirconn.describe()` — the capability catalog (estimators + graph metrics),
  built from the `@register_estimator` registry. Its camelCase wire shape is
  pinned by a NIRWizard fixture generated verbatim from
  `docs/describe-<version>.json`; regenerate that file when the catalog changes:
  `python -c "import json, nirconn; print(json.dumps(nirconn.describe(), indent=2))" > docs/describe-<version>.json`
- **Params-as-run**: `ConnectivityResult.params` always carries every declared
  schema key with its effective value.
- The CSV metadata header above.

Future group worker verbs are named `group_compute`/`group_test`; the group
entry points stay `Study`/`GroupConnectivity` + `stats/group.py` — don't rename
these surfaces casually.

