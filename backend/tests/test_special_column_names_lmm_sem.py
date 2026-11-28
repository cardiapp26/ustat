"""Regression tests for special / leading-digit / punctuated column names in LMM & SEM (F-03)."""
import io
import numpy as np
import pandas as pd


def test_lmm_handles_leading_digit_and_colliding_punctuation_columns(client):
    rng = np.random.default_rng(31)
    n = 48
    df = pd.DataFrame({
        "SBP (mmHg)": np.round(rng.normal(130, 14, n), 1),
        "1st Visit": np.round(rng.normal(122, 12, n), 1),
        "LDL/HDL": np.round(rng.uniform(1.5, 4.5, n), 2),
        "Yaş (Yıl)": np.round(rng.normal(61, 9, n), 1),
        "Arm+": np.round(rng.normal(10, 2, n), 2),
        "Arm-": np.round(rng.normal(10, 2, n), 2),
        "Clinic:ID": np.repeat(["C1", "C2", "C3", "C4", "C5", "C6"], n // 6),
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    sid = client.post("/api/upload/", files={"file": ("lmm_spec.csv", buf.getvalue(), "text/csv")}).json()["session_id"]

    r = client.post("/api/models/lmm", json={
        "session_id": sid,
        "outcome": "SBP (mmHg)",
        "fixed_effects": ["1st Visit", "LDL/HDL", "Yaş (Yıl)", "Arm+", "Arm-"],
        "group_col": "Clinic:ID",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n"] == n
    assert body["n_groups"] == 6
    assert len(body["coefficients"]) == 6  # Intercept + 5 distinct predictors


def test_sem_handles_punctuated_and_unicode_clinical_column_names(client):
    rng = np.random.default_rng(32)
    n = 80
    trt = rng.binomial(1, 0.5, n).astype(float)
    age = np.round(rng.normal(60, 10, n), 1)
    med = np.round(0.8 * trt + 0.03 * age + rng.normal(0, 0.7, n), 3)
    out = np.round(120 + 4.0 * med + 2.0 * trt + 0.2 * age + rng.normal(0, 3.0, n), 2)
    df = pd.DataFrame({
        "1st Drug (0/1)": trt,
        "LDL/HDL Ratio": med,
        "SBP (mmHg)": out,
        "Yaş (Yıl)": age,
    })
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    sid = client.post("/api/upload/", files={"file": ("sem_spec.csv", buf.getvalue(), "text/csv")}).json()["session_id"]

    r = client.post("/api/causal/sem", json={
        "session_id": sid,
        "treatments": ["1st Drug (0/1)"],
        "mediators": ["LDL/HDL Ratio"],
        "outcomes": ["SBP (mmHg)"],
        "covariates": ["Yaş (Yıl)"],
        "bootstrap": 120,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n"] == n
    assert any(p["from"] == "1st Drug (0/1)" and p["to"] == "LDL/HDL Ratio" for p in body["paths"])
    assert body["direct_effects"][0]["outcome"] == "SBP (mmHg)"
    assert body["indirect_effects"][0]["boot_ci"] is not None
