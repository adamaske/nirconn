# NIRWizard worker protocol conventions

Audit of `~/dev/nirwizard/python/nirwizard_worker.py` and the Rust driver in
`~/dev/nirwizard/src-tauri/src/preprocessing/{pool,worker,kernel}.rs` (plus
`utils/subprocess_commands.rs`, `qc/worker_engine.rs`). These are the exact
conventions a `python -m nirconn.worker` must mirror so NIRWizard's pool code
can drive it near-unchanged. (Issue #2; map issue #1.)

## 1. Message framing

- **One JSON object per line**, UTF-8, terminated with `\n`, in both
  directions. Rust writes `serde_json::to_string(cmd) + "\n"`, flushes, then
  blocks on a single `read_line` and parses `resp_line.trim()`
  (`worker.rs::PythonWorker::request`). Strictly **one request, one response
  line** — no unsolicited messages, no multi-line replies, no progress events.
- The Python loop is `for raw in sys.stdin:`; blank lines are skipped; a
  JSON parse failure gets `{"ok": false, "error": "JSON parse error: ..."}`
  and the loop continues (never exits on bad input).
- **Stdout is sacred.** The worker dups fd 1 to a private reply stream at
  import time and redirects fd 1 → stderr, so any library print/HDF5 chatter
  lands on stderr and can never corrupt the protocol:

  ```python
  _reply_fd = os.dup(1)
  os.dup2(2, 1)
  _reply_stream = os.fdopen(_reply_fd, "w", buffering=1)
  ```

  Replies go only through `_reply_stream.write(json.dumps(obj) + "\n")` +
  `flush()`. Also `os.environ.setdefault("TQDM_DISABLE", "1")` to kill
  progress bars.
- **Stderr is a free-form log**: Rust spawns with `Stdio::inherit()` for
  stderr (goes to terminal/tracing). Write diagnostics there freely.
- Rust also passes `python -u` (unbuffered), so don't rely on buffering.

## 2. Lifecycle commands

Dispatch on `msg["type"]`; unknown types get
`{"ok": false, "error": "Unknown command type: '<t>'"}`.

### `{"type": "ping"}`
```json
{"ok": true, "version": "<primary lib version or 'unknown'>",
 "versions": {"python": "3.12.1", "<lib>": "<ver>", "<lib>_error": "<msg>"}}
```
- **Metadata-only**: versions come from `importlib.metadata.version()` —
  nothing is imported, so ping is cheap and `ok` is true whenever the script
  runs. Cached after the first call.
- Per-library availability: a key `<lib>` with a version string means the
  distribution is installed; a key `<lib>_error` with a message means it is
  not (`PackageNotFoundError` → `"<dist> is not installed"`). Rust's version
  parsing keeps only string-valued entries.
- Rust gates backends on these versions **before** any real call
  (`pool.rs::backend_refusal_from` + `check_*_version` with a min-version
  floor and an exact install command in the refusal text). A nirconn worker
  should report at least `python` and `nirconn` (and heavy deps if any), and
  nirconn's Rust-side gate would check `nirconn` / `nirconn_error`.
- `version` (singular) is the "primary" library version; Rust stores it as
  `WorkerVersions.primary` and falls back to it when the backend lib key is
  absent.

### `{"type": "warm", "backend": "..."}`
```json
{"ok": true, "seconds": 3.2}
{"ok": false, "error": "<full traceback>"}
```
Imports the heavy libraries so the first real command doesn't pay the
cold-import cost. Optional — real commands import on demand regardless. Rust
fires it from a background thread.

### `{"type": "exit"}`
Replies `{"ok": true}` then breaks out of the loop and exits cleanly. Sent
best-effort from Rust's `Drop for PythonWorker`
(`stdin.write_all(b"{\"type\":\"exit\"}\n")`, flush, `child.wait()` to reap);
the worker must also exit cleanly on stdin EOF (the `for` loop ends).

## 3. Response shape conventions

- Every reply carries `"ok": true|false`. Rust checks
  `resp["ok"].as_bool() == Some(true)`; anything else is a failure.
- Failure replies carry `"error"` (concise, human-readable message) and, for
  unexpected exceptions, `"traceback"` (full `traceback.format_exc()`). Rust
  shows `error` to the user and dumps `traceback` to the log only.
- The work command (`apply`) adds structured failure fields:
  `"failed_step": {"index": <0-based int>, "id": "<step_id>"}` plus
  `"executed_steps": [<echo of steps completed before the failure>]`. Rust
  formats this as ``step {index+1} `id` failed: {error}``.
- Success replies for work commands carry per-command payload fields beside
  `ok` — for `apply`: `"backend": {"name": ..., "version": ...}` and
  `"executed_steps": [...]` (the as-executed provenance echo: per step
  `id`, `params_as_executed`, `library_function`, `unverified` list, and
  optional `excluded_channels` / `annotations`). An `ok` reply **without**
  the echo is tolerated (parsed as `None`, labeled "configured, unverified")
  — extra fields are additive, never breaking.
- A capability the worker doesn't have answers
  `{"ok": false, "not_available": true, "error": "..."}` (the `qc` command on
  the MNE backend); Rust recognises `not_available` and falls back to a
  native path instead of erroring at the user.

## 4. How the Rust pool drives workers

- **Spawn** (`worker.rs::PythonWorker::spawn`):
  `Command::new(python_exe).arg("-u").arg(script_path)` with piped
  stdin/stdout, **inherited stderr**, and `current_dir(std::env::temp_dir())`
  (AppImage cwd is read-only; some libs write logs to cwd at import).
  `sanitize_python_env` strips AppImage-injected `PYTHONHOME`/`PYTHONPATH`
  entries; `hide_console` hides the window on Windows.
  For nirconn the spawn would be `python -m nirconn.worker` (args instead of
  a script path) — everything else identical.
- **Interpreter discovery** (`resolve_python_exe_for`): env var
  `NIRWIZARD_PYTHON_PATH` first, then `python3`, then `python`; each
  candidate is probed with `--version`. A backend-specific override
  (`NIRWIZARD_CEDALION_PYTHON_PATH`) takes precedence for that backend; a
  set-but-broken override is an **error, never a silent fallback**. The
  analogous knob for connectivity would be `NIRWIZARD_NIRCONN_PYTHON_PATH`
  (same pattern: dedicated env can coexist with the default one).
- **Pooling**: one persistent process (slot) per resolved **interpreter
  executable**; backends resolving to the same exe share the process. Each
  slot has its own mutex — the protocol is strictly **one request at a time
  per pipe**, so the slot lock is held across a call while the pool registry
  lock is always released first (a slow apply must not block status reads).
- **First use**: spawn → immediate `ping` → cache `WorkerVersions` → version
  gate (`refusal`) before any real command. Ping failure keeps the process
  and records `last_error`; the next apply surfaces the real problem.
- **Restart**: before each use, `is_alive()` = `child.try_wait()` is
  `Ok(None)`; a dead child is dropped and respawned transparently. There is
  no health ping per request — liveness is process-level.
- **Timeouts: none.** `read_line` blocks indefinitely. Long calls are made
  survivable by running them on background threads
  (`utils::thread::spawn_logged` in `commands.rs`), not by killing the
  worker. A nirconn worker must therefore always reply exactly once per
  request, even on catastrophic failure — a swallowed request hangs the
  slot's pipe forever.
- **Dispose**: `Drop` sends `exit`, flushes, and `wait()`s (reaps). No kill
  escalation in the happy path.

## 5. Assumptions that carry over vs. not

Carry over to a nirconn worker:
- JSON-per-line framing, fd-1 hijack for protocol isolation, stderr as log,
  `TQDM_DISABLE`.
- `ping` metadata-only with `versions` / `<lib>_error`; `warm`; `exit`;
  unknown-type error reply; one reply per request, always.
- `ok`/`error`/`traceback` shape; `not_available` for capability misses;
  additive payload fields; concise `error` + log-only `traceback` split.
- **All-or-nothing on outputs**: on any failure, delete whatever was written
  to `output_path` before replying (`apply` handler does
  `os.remove(output_path)` on `StepFailure`); Rust discards partial output
  regardless. File paths in, file paths out — no bulk data through the pipe.
- Env-var interpreter override with probe-and-refuse (never silent
  fallback); spawn from a writable cwd; assume no read timeout.

Do **not** carry over (preprocessing-specific):
- **Single-block SNIRF in / single-block SNIRF out** (ADR 0001): Rust
  extracts one data block to a temp SNIRF and splices the worker's single
  output block back beside its source. Connectivity consumes a (possibly
  multi-block, processed-concentration) SNIRF and produces **matrices /
  tables / JSON**, not a SNIRF — the output contract should instead follow
  nirconn's `docs/OUTPUT_FORMAT.md` (`result_report()` JSON is the natural
  reply payload or output file).
- The step registry / `params_as_executed` / `unverified` /
  `excluded_channels` / `annotations` echo machinery and kind-token chain
  (`amp`/`od`/`conc`) — connectivity is one estimator call, not a mutable
  pipeline. Worth keeping in spirit: echo the **effective** parameters
  (method, fmin/fmax, surrogates, seed, channels used) so provenance is what
  ran, not what was requested.
- `failed_step` indexing — only meaningful if a nirconn command runs a
  multi-stage recipe; a flat `error` + `traceback` suffices otherwise.
- The MNE/Cedalion dual-backend switch and SNIRF staging/clock-restoration
  workarounds.

## 6. Minimal command set for `python -m nirconn.worker`

```
{"type": "ping"}   → {"ok": true, "version": <nirconn>, "versions": {"python":…, "nirconn":…, "numpy":…, "scipy":…, "h5py"|"h5py_error":…}}
{"type": "warm"}   → {"ok": true, "seconds": s} | {"ok": false, "error": tb}
{"type": "connectivity", "snirf_path": …, "method": …, "params": {…}, "output_path": …}
                   → {"ok": true, "engine": {"name": "nirconn", "version": …}, "params_as_executed": {…}, …}
                   → {"ok": false, "error": msg, "traceback": tb}   (output_path removed)
{"type": "exit"}   → {"ok": true}
```
