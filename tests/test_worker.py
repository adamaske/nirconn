"""Tests for the ``python -m nirconn.worker`` JSON-lines protocol.

Drives a real worker subprocess over its stdin/stdout pipe with a synthetic
SNIRF file, mirroring how NIRWizard's Rust pool talks to it: one JSON line per
request, exactly one JSON line back.
"""

import json
import subprocess
import sys

import pytest

pytest.importorskip("h5py")

from tests.test_io import _write_snirf


@pytest.fixture()
def worker():
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "nirconn.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


def ask(proc, msg: dict) -> dict:
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, "worker closed the pipe without replying"
    return json.loads(line)


def test_ping_reports_versions_and_estimators(worker):
    reply = ask(worker, {"type": "ping"})
    assert reply["ok"] is True
    assert reply["versions"]["python"]
    assert reply["version"] == reply["versions"].get("nirconn", "unknown")
    names = {e["name"] for e in reply["estimators"]}
    assert {"pearson", "coherence", "granger"} <= names
    for entry in reply["estimators"]:
        assert set(entry) == {"name", "kind", "directed", "domain", "description"}


def test_warm_then_exit(worker):
    reply = ask(worker, {"type": "warm"})
    assert reply["ok"] is True
    assert reply["seconds"] >= 0
    reply = ask(worker, {"type": "exit"})
    assert reply["ok"] is True
    assert worker.wait(timeout=10) == 0


def test_connectivity_end_to_end(worker, tmp_path):
    path = tmp_path / "synthetic.snirf"
    _write_snirf(path, n_time=400, sfreq=10.0)
    reply = ask(
        worker,
        {
            "type": "connectivity",
            "snirf_path": str(path),
            "method": "pearson",
            "bandpass": None,
            "params": {},
        },
    )
    assert reply["ok"] is True, reply.get("error")
    assert reply["method"] == "pearson"
    assert reply["directed"] is False

    # Inline result_report() JSON.
    report = reply["report"]
    assert report["meta"]["method"] == "pearson"
    assert set(report["chromophores"]) == {"HbO", "HbR"}

    # Raw matrix block per chromophore: labels + full N x N values.
    for chrom in ("HbO", "HbR"):
        block = reply["matrices"][chrom]
        n = len(block["labels"])
        assert n == 3
        assert len(block["values"]) == n
        assert all(len(row) == n for row in block["values"])
        for i in range(n):
            assert block["values"][i][i] == pytest.approx(1.0)
            for j in range(n):
                assert block["values"][i][j] == pytest.approx(block["values"][j][i])


def test_connectivity_params_passthrough(worker, tmp_path):
    path = tmp_path / "synthetic.snirf"
    _write_snirf(path, n_time=400, sfreq=10.0)
    reply = ask(
        worker,
        {
            "type": "connectivity",
            "snirf_path": str(path),
            "method": "pearson",
            "params": {"compute_pvalues": False},
        },
    )
    assert reply["ok"] is True, reply.get("error")
    assert reply["params_as_passed"] == {"compute_pvalues": False}
    for entry in reply["report"]["chromophores"].values():
        assert "significance" not in entry


def test_connectivity_bad_method_is_an_error_reply(worker, tmp_path):
    path = tmp_path / "synthetic.snirf"
    _write_snirf(path)
    reply = ask(
        worker,
        {"type": "connectivity", "snirf_path": str(path), "method": "no-such"},
    )
    assert reply["ok"] is False
    assert "no-such" in reply["error"]
    assert "traceback" in reply
    # The loop survives the failure.
    assert ask(worker, {"type": "ping"})["ok"] is True


def test_connectivity_missing_file(worker):
    reply = ask(
        worker,
        {"type": "connectivity", "snirf_path": "/no/such/file.snirf"},
    )
    assert reply["ok"] is False
    assert "file.snirf" in reply["error"]


def test_connectivity_output_dir_is_refused(worker, tmp_path):
    path = tmp_path / "synthetic.snirf"
    _write_snirf(path)
    reply = ask(
        worker,
        {
            "type": "connectivity",
            "snirf_path": str(path),
            "output_dir": str(tmp_path),
        },
    )
    assert reply["ok"] is False
    assert "output_dir" in reply["error"]


def test_bad_json_and_unknown_command(worker):
    worker.stdin.write("this is not json\n")
    worker.stdin.flush()
    reply = json.loads(worker.stdout.readline())
    assert reply["ok"] is False
    assert "JSON parse error" in reply["error"]

    reply = ask(worker, {"type": "frobnicate"})
    assert reply["ok"] is False
    assert "frobnicate" in reply["error"]


def test_cmd_alias(worker):
    assert ask(worker, {"cmd": "ping"})["ok"] is True


def test_eof_exits_cleanly(worker):
    worker.stdin.close()
    assert worker.wait(timeout=10) == 0
