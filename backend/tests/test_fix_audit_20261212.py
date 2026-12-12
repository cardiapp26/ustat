"""Regression tests for findings F-01 through F-06 from the 2026-12-12 100x30 full audit."""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def _make_session(df: pd.DataFrame, sid: str) -> str:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post("/api/upload/", files={"file": (f"{sid}.csv", buf, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _cohort_df() -> pd.DataFrame:
    rng = np.random.default_rng(20261212)
    n = 100
    age = np.round(np.clip(rng.normal(60.5, 9.8, n), 36.0, 82.0), 1)
    diabetes = rng.binomial(1, 0.30, n)
    arm = np.where(rng.binomial(1, 0.45, n) == 1, "treatment", "control")
    nyha_class = rng.choice(["I", "II", "III"], size=n, p=[0.35, 0.45, 0.20])
    biomarker_a = np.round(np.clip(1.8 + 0.03 * (age - 60) + rng.normal(0, 0.85, n), 0.25, 6.5), 3)
    mediator_m = np.round(1.8 * (arm == "treatment") + 0.2 * biomarker_a + rng.normal(0, 1.0, n), 3)
    qol_score = np.round(
        68.0 + 6.0 * (arm == "treatment") + 0.55 * mediator_m - 0.3 * (age - 60) - 4.0 * diabetes + rng.normal(0, 5.0, n),
        2,
    )
    time_months = np.round(np.clip(rng.uniform(1.0, 36.0, n), 1.0, 36.0), 2)
    event_mace = rng.binomial(1, 1 / (1 + np.exp(-(-1.0 + 0.8 * biomarker_a - 0.5 * (arm == "treatment")))))
    mu = (time_months / 12.0) * np.exp(-0.2 + 0.5 * biomarker_a + 0.3 * diabetes)
    r_disp = 0.6
    er_visits = rng.negative_binomial(r_disp, r_disp / (r_disp + mu))
    df = pd.DataFrame({
        "age": age,
        "diabetes": diabetes,
        "arm": arm,
        "nyha_class": nyha_class,
        "biomarker_a": biomarker_a,
        "mediator_m": mediator_m,
        "qol_score": qol_score,
        "time_months": time_months,
        "event_mace": event_mace,
        "er_visits": er_visits,
    })
    df.loc[[0, 5, 10, 15, 20, 25], "qol_score"] = np.nan
    return df


def test_f01_negbinom_with_exposure_converges_and_does_not_collapse_to_poisson():
    """F-01: Overdispersed counts with exposure must not silently collapse to alpha~0."""
    df = _cohort_df()
    sid = _make_session(df, "audit_f01_nb")
    r = client.post("/api/models/negbinom", json={
        "session_id": sid,
        "outcome": "er_visits",
        "predictors": ["age", "diabetes", "biomarker_a"],
        "exposure_col": "time_months",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["converged"] is True
    assert body["alpha"] > 0.2, f"Expected overdispersed alpha > 0.2, got {body['alpha']}"


def test_f02_missing_data_sensitivity_handles_categorical_predictor_and_validates_columns():
    """F-02: Categorical predictors must not raise 500 TypeError; unknown columns return 400."""
    df = _cohort_df()
    sid = _make_session(df, "audit_f02_mds")
    r = client.post("/api/model_diagnostics/missing_data_sensitivity", json={
        "session_id": sid,
        "outcome": "qol_score",
        "predictors": ["arm", "age", "diabetes"],
        "model_type": "linear",
        "mechanism": "MNAR",
    })
    assert r.status_code == 200, r.text
    assert len(r.json()["results"]) > 0

    r_bad = client.post("/api/model_diagnostics/missing_data_sensitivity", json={
        "session_id": sid,
        "outcome": "qol_score",
        "predictors": ["nonexistent_col"],
        "model_type": "linear",
    })
    assert r_bad.status_code == 400
    assert "nonexistent_col" in r_bad.json()["detail"]


def test_f03_ml_survival_benchmark_rejects_missing_column_with_400():
    """F-03: Unknown predictor column must return 400, never 500 KeyError."""
    df = _cohort_df()
    sid = _make_session(df, "audit_f03_mlsurv")
    r = client.post("/api/survival_advanced/ml_survival_benchmark", json={
        "session_id": sid,
        "duration_col": "time_months",
        "event_col": "event_mace",
        "predictors": ["age", "nonexistent_col"],
        "n_estimators": 10,
        "cv_folds": 3,
    })
    assert r.status_code == 400, r.text
    assert "nonexistent_col" in r.json()["detail"]


def test_f04_causal_sem_encodes_binary_text_treatment():
    """F-04: Two-level text treatments should be encoded rather than coerced to NaN."""
    df = _cohort_df()
    sid = _make_session(df, "audit_f04_sem")
    r = client.post("/api/causal/sem", json={
        "session_id": sid,
        "treatments": ["arm"],
        "mediators": ["mediator_m"],
        "outcomes": ["qol_score"],
        "covariates": ["age"],
        "bootstrap": 40,
    })
    assert r.status_code == 200, r.text
    assert r.json()["n"] == 94


def test_f05_nomogram_supports_categorical_predictors():
    """F-05: Logistic and Cox nomograms must dummy-code categorical predictors."""
    df = _cohort_df()
    df["time"] = df["time_months"]
    sid = _make_session(df, "audit_f05_nomo")

    r_log = client.post("/api/nomogram/build", json={
        "session_id": sid,
        "outcome": "event_mace",
        "predictors": ["age", "arm", "nyha_class", "biomarker_a"],
        "model_type": "logistic",
    })
    assert r_log.status_code == 200, r_log.text
    preds = [p["predictor"] for p in r_log.json()["predictors_table"]]
    assert "arm_treatment" in preds
    assert any(p.startswith("nyha_class_") for p in preds)

    r_cox = client.post("/api/nomogram/build", json={
        "session_id": sid,
        "outcome": "event_mace",
        "predictors": ["age", "arm", "biomarker_a"],
        "model_type": "cox",
    })
    assert r_cox.status_code == 200, r_cox.text
    assert any(p["predictor"] == "arm_treatment" for p in r_cox.json()["predictors_table"])


def test_f06_zinb_warns_on_inflation_boundary_without_overflow():
    """F-06: ZINB boundary inflation must surface a warning and avoid exp overflow."""
    df = _cohort_df()
    sid = _make_session(df, "audit_f06_zinb")
    r = client.post("/api/models/zinb", json={
        "session_id": sid,
        "outcome": "er_visits",
        "predictors": ["age", "diabetes", "biomarker_a"],
        "exposure_col": "time_months",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    infl = body["inflation_coefficients"]
    if any(row["se"] > 100.0 or row.get("or_ci_high") is None for row in infl):
        assert any("boundary" in w.lower() or "separation" in w.lower() for w in body["warnings"])


def test_m01_mice_rejects_all_blank_column_with_422():
    """M-01: MICE on a 100% blank column must return 422, never 500."""
    df = _cohort_df()
    df["all_blank"] = np.nan
    sid = _make_session(df, "audit_m01_mice")
    r = client.post("/api/survival_advanced/mice", json={
        "session_id": sid,
        "columns": ["all_blank", "age"],
    })
    assert r.status_code == 422, r.text
    assert "all_blank" in r.json()["detail"]


def test_m02_mcar_zero_missing_reports_not_applicable_never_p_one():
    """M-02: Zero-missing columns must report applicable=False and p=None, never p=1.0."""
    df = _cohort_df().dropna().reset_index(drop=True)
    sid = _make_session(df, "audit_m02_mcar")
    r = client.post("/api/missing_data/mcar_test", json={
        "session_id": sid,
        "columns": ["age", "biomarker_a", "qol_score"],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applicable"] is False
    assert body["p"] is None
    assert body["statistic"] is None
    assert body["chi2"] is None
    assert "not applicable" in body["interpretation"].lower()


def test_m03_linear_and_logistic_do_not_impute_missing_outcome():
    """M-03: Imputation modes (mean, median, mice) must exclude rows with missing outcomes (von Hippel MID)."""
    df = _cohort_df()
    # Inject predictor missingness AND keep 6 missing qol_score rows + 4 missing event_mace rows
    df.loc[[1, 2, 3, 4], "biomarker_a"] = np.nan
    df.loc[[10, 11, 12, 13], "event_mace"] = np.nan
    sid = _make_session(df, "audit_m03_mid")

    for mode in ("mean", "median", "mice"):
        r_lin = client.post("/api/models/linear", json={
            "session_id": sid,
            "outcome": "qol_score",
            "predictors": ["arm", "age", "biomarker_a"],
            "imputation": mode,
        })
        assert r_lin.status_code == 200, r_lin.text
        b_lin = r_lin.json()
        assert b_lin["n"] == 94, f"linear({mode}) should exclude 6 missing-outcome rows, got n={b_lin['n']}"
        assert b_lin["n_excluded_missing_outcome"] == 6
        assert b_lin["outcome_imputed"] is False

        r_log = client.post("/api/models/logistic", json={
            "session_id": sid,
            "outcome": "event_mace",
            "predictors": ["age", "biomarker_a", "diabetes"],
            "imputation": mode,
        })
        assert r_log.status_code == 200, r_log.text
        b_log = r_log.json()
        assert b_log["n"] == 96, f"logistic({mode}) should exclude 4 missing-outcome rows, got n={b_log['n']}"
        assert b_log["n_excluded_missing_outcome"] == 4
        assert b_log["outcome_imputed"] is False
