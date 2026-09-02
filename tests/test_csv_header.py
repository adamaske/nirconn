"""The ``# key: value`` metadata header on edge-table CSVs.

``nirconn.tables.write_edges_csv`` must emit a parseable header carrying
version, method, chromophore, directedness and the params-as-run JSON, plus
the band when one applied and the inference framing when inference ran.
"""

import json

import numpy as np
import pytest

import nirconn as cn
from nirconn.tables import write_edges_csv


def _read_header(path):
    meta = {}
    body_lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# ") and not body_lines:
                key, _, value = line[2:].partition(":")
                meta[key.strip()] = value.strip()
            else:
                body_lines.append(line)
    return meta, "".join(body_lines)


@pytest.fixture
def matrix(rng):
    return cn.connectivity(rng.standard_normal((4, 800)), method="pearson").matrix


def test_matrix_csv_header_round_trip(tmp_path, matrix):
    path = tmp_path / "edges.csv"
    write_edges_csv(path, matrix)
    meta, body = _read_header(path)

    assert meta["nirconn_version"] == cn.__version__
    assert meta["method"] == "pearson"
    assert meta["chromophore"] == str(matrix.chromophore)
    assert meta["directed"] == "false"
    assert json.loads(meta["params"]) == {"compute_pvalues": True}
    # p-values exist, so inference ran on the table.
    assert meta["correction"] == "fdr_bh"
    assert float(meta["alpha"]) == 0.05
    # No band applied -> no band keys.
    assert "band_low_hz" not in meta and "band_high_hz" not in meta

    # The body is an ordinary CSV; pandas skips the header via comment="#".
    import io

    import pandas as pd

    df = pd.read_csv(io.StringIO(body))
    assert list(df.columns)[:4] == ["chromophore", "source", "target", "edge"]
    assert len(df) == 6  # 4 choose 2 undirected edges
    df2 = pd.read_csv(path, comment="#")
    assert df2.equals(df)


def test_band_keys_when_band_applied(tmp_path, rng):
    m = cn.connectivity(
        rng.standard_normal((3, 2000)), method="coherence", sfreq=5.0,
        band_low_hz=0.03, band_high_hz=0.07,
    ).matrix
    write_edges_csv(tmp_path / "coh.csv", m)
    meta, _ = _read_header(tmp_path / "coh.csv")

    assert float(meta["band_low_hz"]) == 0.03
    assert float(meta["band_high_hz"]) == 0.07
    params = json.loads(meta["params"])
    assert params["band_low_hz"] == 0.03
    # Coherence computed no p-values here -> no inference keys.
    assert "correction" not in meta and "alpha" not in meta and "test" not in meta


def test_group_csv_header_carries_inference(tmp_path, rng):
    labels = [f"C{i}" for i in range(5)]
    mats = []
    for _ in range(10):
        v = rng.normal(0.3, 0.2, (5, 5))
        v = (v + v.T) / 2
        np.clip(v, -0.95, 0.95, out=v)
        np.fill_diagonal(v, 1.0)
        mats.append(
            cn.ConnectivityMatrix(v, labels, method="pearson", chromophore="HbO")
        )
    g = cn.GroupConnectivity.from_matrices(
        mats, ids=[f"s{i}" for i in range(len(mats))]
    )
    stat = g.one_sample(alpha=0.01, correction="fdr_bh")

    write_edges_csv(tmp_path / "group.csv", stat)
    meta, _ = _read_header(tmp_path / "group.csv")

    assert meta["nirconn_version"] == cn.__version__
    assert meta["method"] == "pearson"
    assert meta["chromophore"] == "HbO"
    assert meta["directed"] == "false"
    assert meta["test"] == stat.test
    assert meta["correction"] == "fdr_bh"
    assert float(meta["alpha"]) == 0.01
    json.loads(meta["params"])  # valid JSON

    import pandas as pd

    df = pd.read_csv(tmp_path / "group.csv", comment="#")
    assert {"effect", "t", "p", "q", "significant"} <= set(df.columns)
    assert len(df) == 10  # 5 choose 2
