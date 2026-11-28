"""Regression tests for same-column / duplicate-variable selection across routers (F-02)."""
import io
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def samecol_sid(client) -> str:
    rng = np.random.default_rng(19)
    n = 40
    df = pd.DataFrame({
        "id": [f"P{i:02d}" for i in range(n)],
        "x": np.round(rng.normal(50, 10, n), 2),
        "z": np.round(rng.normal(20, 5, n), 2),
        "const1": np.full(n, 7.0),
        "const2": np.full(n, 7.0),
        "ev01": rng.binomial(1, 0.45, n),
        "grp2": rng.choice(["A", "B"], n),
        "grp3": rng.choice(["G1", "G2", "G3"], n),
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    r = client.post("/api/upload/", files={"file": ("samecol.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def test_bland_altman_rejects_same_or_constant_columns_cleanly(client, samecol_sid):
    r_same = client.post("/api/agreement/bland_altman", json={
        "session_id": samecol_sid, "method1": "x", "method2": "x",
    })
    assert r_same.status_code == 422

    r_const = client.post("/api/agreement/bland_altman", json={
        "session_id": samecol_sid, "method1": "const1", "method2": "const2",
    })
    assert r_const.status_code in (200, 400)


def test_paired_tost_rejects_same_column_cleanly(client, samecol_sid):
    r = client.post("/api/stats/tost", json={
        "session_id": samecol_sid, "column": "x", "paired_column": "x",
        "low": -2.0, "high": 2.0, "test_type": "paired",
    })
    assert r.status_code == 422


def test_correlation_matrix_deduplicates_variables_instead_of_crashing(client, samecol_sid):
    r = client.post("/api/stats/correlation_matrix", json={
        "session_id": samecol_sid, "variables": ["x", "x", "z"],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert "x" in body["matrix"] and "z" in body["matrix"]


def test_mcnemar_and_mantel_haenszel_reject_duplicate_columns_cleanly(client, samecol_sid):
    r_mc = client.post("/api/categorical/mcnemar", json={
        "session_id": samecol_sid, "col1": "ev01", "col2": "ev01",
    })
    assert r_mc.status_code == 422

    r_mh = client.post("/api/categorical/mantel_haenszel", json={
        "session_id": samecol_sid, "row_col": "grp2", "col_col": "ev01", "strata_col": "grp2",
    })
    assert r_mh.status_code == 422


def test_friedman_rejects_duplicate_columns_cleanly(client, samecol_sid):
    r = client.post("/api/repeated/friedman", json={
        "session_id": samecol_sid, "columns": ["x", "x", "z"],
    })
    assert r.status_code == 422


def test_factor_pca_rejects_duplicate_items_cleanly(client, samecol_sid):
    r = client.post("/api/factor/factor_pca", json={
        "session_id": samecol_sid, "items": ["x", "x", "z"],
    })
    assert r.status_code == 422


def test_bayesian_paired_and_correlation_reject_same_column_cleanly(client, samecol_sid):
    r_pair = client.post("/api/bayesian", json={
        "session_id": samecol_sid, "analysis_type": "ttest_paired",
        "outcome": "x", "predictor": "x",
    })
    assert r_pair.status_code == 422

    r_corr = client.post("/api/bayesian", json={
        "session_id": samecol_sid, "analysis_type": "correlation",
        "outcome": "x", "predictor": "x",
    })
    assert r_corr.status_code == 422


def test_scatter_dumbbell_and_subgroup_bar_handle_same_columns_without_500(client, samecol_sid):
    r_sc = client.post("/api/charts/scatter", json={
        "session_id": samecol_sid, "x": "x", "y": "x", "fit": "lm",
    })
    assert r_sc.status_code == 200, r_sc.text

    r_db = client.post("/api/charts/dumbbell", json={
        "session_id": samecol_sid, "category": "id", "start": "x", "end": "x",
    })
    assert r_db.status_code in (200, 422)

    r_sb = client.post("/api/charts/subgroup_bar", json={
        "session_id": samecol_sid, "y_col": "x", "subgroup_col": "grp2",
        "xaxis_col": "grp2", "color_col": "grp2",
    })
    assert r_sb.status_code in (200, 422)

