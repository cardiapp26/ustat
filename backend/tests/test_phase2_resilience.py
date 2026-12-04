"""Regression tests for Phase 2 server resilience fixes:
- dynamic_prediction with float-typed state columns
- model_validation accepting model_type='survival' alias and rejecting unknown values
- missing-column requests returning 400/422 instead of HTTP 500 across core routers
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from services import store

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def sid():
    rng = np.random.default_rng(77)
    n = 100
    df = pd.DataFrame({
        "pid": [f"P{i:03d}" for i in range(n)],
        "age": rng.normal(60, 10, n),
        "sbp": rng.normal(130, 15, n),
        "treatment": rng.binomial(1, 0.5, n),
        "group3": rng.choice(["A", "B", "C"], n),
        "hospital": [f"H{i % 5}" for i in range(n)],
        "outcome_bin": rng.binomial(1, 0.45, n),
        "surv_time": rng.uniform(5.0, 48.0, n),
        "surv_event": rng.binomial(1, 0.5, n),
        "from_state": np.zeros(n, dtype=float),
        "to_state": np.ones(n, dtype=float),
        "entry_t": np.zeros(n, dtype=float),
    })
    session_id = "test-phase2-resilience"
    store.save(session_id, df, track_undo=False)
    yield session_id
    store.delete(session_id)


def test_dynamic_prediction_handles_float_state_columns(sid):
    r = client.post("/api/survival_advanced/dynamic_prediction", json={
        "session_id": sid,
        "landmark_time": 10.0,
        "current_state": 0,
        "id_col": "pid",
        "from_state_col": "from_state",
        "to_state_col": "to_state",
        "entry_col": "entry_t",
        "exit_col": "surv_time",
        "event_col": "surv_event",
        "predictors": ["age", "treatment"],
        "horizon": 12.0,
    })
    assert r.status_code == 200, r.text


def test_model_validation_accepts_survival_alias_and_rejects_unknown(sid):
    r = client.post("/api/model_diagnostics/model_validation", json={
        "session_id": sid,
        "duration_col": "surv_time",
        "event_col": "surv_event",
        "predictors": ["age", "treatment"],
        "model_type": "survival",
        "n_boot": 50,
    })
    assert r.status_code == 200, r.text
    assert r.json()["model_type"] == "cox"

    r_bad = client.post("/api/model_diagnostics/model_validation", json={
        "session_id": sid,
        "outcome": "outcome_bin",
        "predictors": ["age"],
        "model_type": "unknown_kind",
    })
    assert r_bad.status_code == 422


@pytest.mark.parametrize("url,payload_fn", [
    ("/api/stats/ttest", lambda s: {"session_id": s, "column": "NO_SUCH", "group_column": "treatment"}),
    ("/api/stats/anova", lambda s: {"session_id": s, "column": "NO_SUCH", "group_column": "group3"}),
    ("/api/stats/mannwhitney", lambda s: {"session_id": s, "column": "NO_SUCH", "group_column": "treatment"}),
    ("/api/stats/chisquare", lambda s: {"session_id": s, "row_column": "NO_SUCH", "col_column": "outcome_bin"}),
    ("/api/stats/fisher", lambda s: {"session_id": s, "row_column": "NO_SUCH", "col_column": "outcome_bin"}),
    ("/api/stats/table1", lambda s: {"session_id": s, "group_column": "treatment", "variables": ["NO_SUCH"]}),
    ("/api/stats/correlation_matrix", lambda s: {"session_id": s, "variables": ["NO_SUCH", "age"]}),
    ("/api/stats/correlation_pair", lambda s: {"session_id": s, "var1": "NO_SUCH", "var2": "age"}),
    ("/api/stats/tost", lambda s: {"session_id": s, "column": "NO_SUCH", "group_column": "treatment", "low": -5, "high": 5}),
    ("/api/models/linear", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/linear_diag", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/logistic", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/logistic_table", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/firth_logistic", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/poisson", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/negbinom", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/gamma", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/polynomial", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictor": "age"}),
    ("/api/models/ordinal", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/models/lmm", lambda s: {"session_id": s, "outcome": "NO_SUCH", "fixed_effects": ["age"], "group_col": "hospital"}),
    ("/api/models/gee", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"], "group_col": "hospital"}),
    ("/api/models/stepwise", lambda s: {"session_id": s, "outcome": "NO_SUCH", "candidates": ["age", "sbp"]}),
    ("/api/models/iptw", lambda s: {"session_id": s, "treatment_col": "treatment", "covariates": ["age"], "outcome_col": "NO_SUCH"}),
    ("/api/models/survival/km", lambda s: {"session_id": s, "duration_col": "NO_SUCH", "event_col": "surv_event"}),
    ("/api/models/survival/cox", lambda s: {"session_id": s, "duration_col": "NO_SUCH", "event_col": "surv_event", "predictors": ["age"]}),
    ("/api/decision_curve/dca", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/decision_curve/calibration", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/decision_curve/hosmer_lemeshow", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/model_diagnostics/logistic_diagnostics", lambda s: {"session_id": s, "outcome": "NO_SUCH", "predictors": ["age"]}),
    ("/api/charts/boxplot", lambda s: {"session_id": s, "x": "NO_SUCH", "y": "sbp"}),
])
def test_missing_column_never_500(sid, url, payload_fn):
    r = client.post(url, json=payload_fn(sid))
    assert r.status_code in (400, 422), f"{url} returned {r.status_code}: {r.text}"
