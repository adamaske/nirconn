"""Persistent stdin/stdout JSON-lines worker for external front-ends.

``python -m nirconn.worker`` speaks the same line protocol as NIRWizard's
``nirwizard_worker.py``, so NIRWizard's existing Rust spawning/pool code can
drive nirconn without new plumbing.

Protocol
--------
Each message is a single UTF-8 JSON object on one line, ``\\n``-terminated,
both directions; the worker sends **exactly one** reply line per request.
Every reply carries ``ok``; failures carry a concise ``error`` plus a full
``traceback`` (destined for the caller's log). Malformed JSON gets an error
reply and the loop continues; the worker exits cleanly on ``exit`` or stdin
EOF.

Commands (stdin -> worker):

  {"type": "ping"}
      -> {"ok": true, "version": "<nirconn version or 'unknown'>",
          "versions": {"python": ..., "nirconn": ..., "numpy": ...,
                       "<lib>_error": "..."},
          "estimators": [{"name": ..., "kind": ..., "directed": ...,
                          "domain": ..., "description": ...}, ...]}
        Version reporting is metadata-only (importlib.metadata), so ``ok`` is
        true whenever the script runs. The ``estimators`` catalog needs the
        nirconn registry (a real import); if that import fails the reply
        carries ``estimators_error`` instead of failing the ping.

  {"type": "warm"}
      -> {"ok": true, "seconds": 1.2}
         {"ok": false, "error": "...", "traceback": "..."}
        Imports nirconn (numpy/scipy/xarray/pandas stack) so the first
        connectivity call doesn't pay the cold-import cost.

  {"type": "connectivity", "snirf_path": "<path>",
   "method": "<estimator name>", "bandpass": [fmin, fmax] | null,
   "params": {...}}
      -> {"ok": true, "nirconn_version": "...",
          "method": ..., "directed": ..., "bandpass": ...,
          "params_as_passed": {...},
          "report": <result_report() JSON>,
          "matrices": {"HbO": {"labels": [...], "values": [[...]]}, ...}}
         {"ok": false, "error": "...", "traceback": "..."}
        One request computes all chromophores. ``params`` is opaque: it is
        forwarded verbatim as keyword arguments to ``nirconn.connectivity``,
        so new estimator options need no protocol change. Non-finite floats
        (NaN/inf) are serialised as JSON ``null``.
        The request schema reserves an optional ``output_dir`` field for
        file artifacts (matrix CSV, poster PNG); it is not implemented yet
        and its presence is refused rather than silently ignored.

  {"type": "exit"}
      -> {"ok": true}  (then the worker exits)

``"cmd"`` is accepted as an alias for the ``"type"`` key.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from typing import Any

# ---------------------------------------------------------------------------
# Protocol channel isolation
# ---------------------------------------------------------------------------
# Any stray stdout write (library progress prints, HDF5 chatter, warnings)
# would reach the caller as a malformed reply line. main() dups the real
# stdout (fd 1) to a private reply stream and redirects fd 1 -> stderr, so
# library output lands in the caller's log instead of the protocol channel.
# Done in main(), not at import, so importing this module for tests leaves
# the host process's stdout alone.
_reply_stream: Any = None


def _hijack_stdout() -> None:
    global _reply_stream
    reply_fd = os.dup(1)
    os.dup2(2, 1)
    _reply_stream = os.fdopen(reply_fd, "w", buffering=1)


def _reply(obj: dict) -> None:
    _reply_stream.write(json.dumps(_finite(obj), allow_nan=False) + "\n")
    _reply_stream.flush()


def _finite(obj):
    """Replace non-finite floats with None, recursively — strict JSON parsers
    (serde_json included) reject the bare ``NaN``/``Infinity`` tokens Python's
    default encoder would emit."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# ping — metadata-only versions + estimator catalog
# ---------------------------------------------------------------------------

_versions_cache: dict | None = None


def _library_versions() -> dict:
    """Versions of nirconn and its stack, via ``importlib.metadata`` only —
    nothing is imported, so ping stays cheap. A version present means the
    distribution is installed; a broken install is still caught at warm or
    connectivity time."""
    global _versions_cache
    if _versions_cache is not None:
        return _versions_cache
    import platform
    from importlib import metadata

    versions: dict = {"python": platform.python_version()}
    for name, dist in (
        ("nirconn", "nirconn"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("xarray", "xarray"),
        ("pandas", "pandas"),
        ("networkx", "networkx"),
        ("h5py", "h5py"),
    ):
        try:
            versions[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[f"{name}_error"] = f"{dist} is not installed"
        except Exception as exc:
            versions[f"{name}_error"] = str(exc)
    _versions_cache = versions
    return versions


def _ping_reply() -> dict:
    versions = _library_versions()
    reply: dict = {
        "ok": True,
        "version": versions.get("nirconn", "unknown"),
        "versions": versions,
    }
    # The estimator catalog needs the registry (a real nirconn import, unlike
    # the metadata-only versions above). Populating the caller's method picker
    # is worth the one-time cost, but a broken install must not fail the ping.
    try:
        from nirconn.core.registry import list_estimators

        import nirconn  # noqa: F401  — registers the built-in estimators

        reply["estimators"] = list_estimators()
    except Exception as exc:
        reply["estimators_error"] = str(exc) or type(exc).__name__
    return reply


# ---------------------------------------------------------------------------
# connectivity
# ---------------------------------------------------------------------------


def compute_connectivity(msg: dict) -> dict:
    """Run one connectivity request and build the reply body."""
    import nirconn as cn
    from nirconn.report import result_report

    snirf_path = msg.get("snirf_path", "")
    if not snirf_path:
        raise ValueError("connectivity: 'snirf_path' is required")
    if not os.path.exists(snirf_path):
        raise FileNotFoundError(f"connectivity: no such file: {snirf_path!r}")
    if msg.get("output_dir") is not None:
        raise ValueError(
            "connectivity: 'output_dir' (file artifacts) is reserved but not "
            "implemented yet; drop the field to get the inline JSON reply"
        )
    method = msg.get("method", "pearson")
    bandpass = msg.get("bandpass")
    params: dict = msg.get("params") or {}

    ts = cn.read_timeseries(
        snirf_path, bandpass=tuple(bandpass) if bandpass else None
    )
    result = cn.connectivity(ts, method=method, **params)

    matrices = {
        str(chrom): {
            "labels": [str(lbl) for lbl in m.labels],
            "values": m.values.tolist(),
        }
        for chrom, m in result.items()
    }
    return {
        "ok": True,
        "nirconn_version": _library_versions().get("nirconn", "unknown"),
        "method": result.method,
        "directed": bool(result.directed),
        "bandpass": bandpass,
        "params_as_passed": params,
        "report": result_report(result),
        "matrices": matrices,
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    _hijack_stdout()
    # Progress bars would only add carriage-return noise to the caller's log.
    os.environ.setdefault("TQDM_DISABLE", "1")

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            _reply({"ok": False, "error": f"JSON parse error: {exc}"})
            continue

        cmd_type = msg.get("type", msg.get("cmd", ""))

        if cmd_type == "exit":
            _reply({"ok": True})
            break

        elif cmd_type == "ping":
            _reply(_ping_reply())

        elif cmd_type == "warm":
            import time

            t0 = time.monotonic()
            try:
                import nirconn  # noqa: F401
                import nirconn.io  # noqa: F401  — pulls in h5py

                _reply({"ok": True, "seconds": round(time.monotonic() - t0, 3)})
            except Exception as exc:
                _reply(
                    {
                        "ok": False,
                        "error": str(exc) or type(exc).__name__,
                        "traceback": traceback.format_exc(),
                    }
                )

        elif cmd_type == "connectivity":
            try:
                _reply(compute_connectivity(msg))
            except Exception as exc:
                _reply(
                    {
                        "ok": False,
                        "error": str(exc) or type(exc).__name__,
                        "traceback": traceback.format_exc(),
                    }
                )

        else:
            _reply({"ok": False, "error": f"Unknown command type: {cmd_type!r}"})


if __name__ == "__main__":
    main()
