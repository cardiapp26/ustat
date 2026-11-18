"""`/api/stats/{sid}/raw` feeds the Correlation scatter matrix.

A numeric column with a blank used to answer 400: the float column kept its
NaN, and the JSON guard refuses non-finite numbers. The scatter matrix then
stayed empty for any dataset with missing values. Blanks must travel as null.
"""
import numpy as np
import pandas as pd

from conftest import make_session


def _session() -> str:
    df = pd.DataFrame(
        {
            "complete": [1.0, 2.0, 3.0, 4.0],
            "holes": [1.5, np.nan, 3.5, np.nan],
            "infinite": [1.0, np.inf, -np.inf, 4.0],
            "label": ["a", "b", "c", "d"],
        }
    )
    return make_session(df, "raw_missing")


def test_raw_returns_null_for_missing_values(client):
    sid = _session()
    resp = client.get(f"/api/stats/{sid}/raw", params={"columns": "complete,holes"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["complete"] == [1.0, 2.0, 3.0, 4.0]
    assert body["holes"] == [1.5, None, 3.5, None]


def test_raw_returns_null_for_infinite_values(client):
    sid = _session()
    resp = client.get(f"/api/stats/{sid}/raw", params={"columns": "infinite"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["infinite"] == [1.0, None, None, 4.0]


def test_raw_skips_non_numeric_columns(client):
    sid = _session()
    resp = client.get(f"/api/stats/{sid}/raw", params={"columns": "complete,label"})
    assert resp.status_code == 200, resp.text
    assert list(resp.json()) == ["complete"]
