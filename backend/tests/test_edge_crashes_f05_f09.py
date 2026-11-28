"""Regression tests for F-05..F-09 statistical & engine corner-case crashes."""
import io
import numpy as np
import pandas as pd


def _upload(client, df: pd.DataFrame, name: str = "edge.csv") -> str:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    r = client.post("/api/upload/", files={"file": (name, buf.getvalue(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def test_f05_kruskal_constant_all_nan_and_empty_subgroup_return_clean_status(client):
    df = pd.DataFrame({
        "const_num": [5.0] * 12,
        "all_nan": [np.nan] * 12,
        "partial": [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0, np.nan, np.nan, np.nan, np.nan],
        "grp": ["A"] * 4 + ["B"] * 4 + ["EmptyGrp"] * 4,
    })
    sid = _upload(client, df, "kruskal_edge.csv")

    r_const = client.post("/api/stats/kruskal", json={
        "session_id": sid, "column": "const_num", "group_column": "grp",
    })
    assert r_const.status_code == 400
    assert "identical" in r_const.json()["detail"].lower() or "constant" in r_const.json()["detail"].lower()

    r_nan = client.post("/api/stats/kruskal", json={
        "session_id": sid, "column": "all_nan", "group_column": "grp",
    })
    assert r_nan.status_code == 400

    # Two non-empty groups + one all-NaN group should drop the empty group and succeed!
    r_part = client.post("/api/stats/kruskal", json={
        "session_id": sid, "column": "partial", "group_column": "grp",
    })
    assert r_part.status_code == 200, r_part.text
    assert len(r_part.json()["groups"]) == 2


def test_f06_power_null_effects_and_invalid_attrition_return_4xx_not_500(client):
    bad_cases = [
        {"test": "t_two", "solve_for": "n", "effect_size": 0.0, "power": 0.8},
        {"test": "t_one", "solve_for": "n", "effect_size": 0.0, "power": 0.8},
        {"test": "anova", "solve_for": "n", "effect_size": 0.0, "k_groups": 3, "power": 0.8},
        {"test": "chi2", "solve_for": "n", "effect_size": 0.0, "k_groups": 3, "power": 0.8},
        {"test": "proportion", "solve_for": "n", "p1": 0.3, "p2": 0.3, "power": 0.8},
        {"test": "logistic", "solve_for": "n", "log_or": 1.0, "p_event": 0.25, "power": 0.8},
        {"test": "survival_cox", "solve_for": "n", "hr": 1.0, "event_rate": 0.4, "power": 0.8},
        {"test": "t_two", "solve_for": "n", "effect_size": 0.5, "power": 0.8, "attrition": 1.0},
    ]
    for payload in bad_cases:
        r = client.post("/api/stats/power", json=payload)
        assert r.status_code in (400, 422), f"Expected 4xx for {payload}, got {r.status_code}: {r.text}"


def test_f07_meta_constant_moderator_and_zero_cell_without_cc_return_422_not_500(client):
    const_mod_studies = [
        {"label": "S1", "effect": -0.4, "se": 0.15, "moderator": 5.0},
        {"label": "S2", "effect": -0.2, "se": 0.12, "moderator": 5.0},
        {"label": "S3", "effect": -0.5, "se": 0.20, "moderator": 5.0},
    ]
    r_reg = client.post("/api/meta/regression", json={"studies": const_mod_studies, "measure": "SMD"})
    assert r_reg.status_code == 422

    zero_cell_studies = [
        {"label": "Z1", "e1": 0, "n1": 50, "e2": 0, "n2": 50},
        {"label": "Z2", "e1": 5, "n1": 50, "e2": 8, "n2": 50},
    ]
    r_or = client.post("/api/meta/analyze", json={"studies": zero_cell_studies, "measure": "OR", "cc": 0.0})
    assert r_or.status_code == 422
    r_rr = client.post("/api/meta/analyze", json={"studies": zero_cell_studies, "measure": "RR", "cc": 0.0})
    assert r_rr.status_code == 422


def test_f08_timeseries_stationarity_rejects_constant_series_cleanly(client):
    df = pd.DataFrame({"const_ts": [42.0] * 30})
    sid = _upload(client, df, "const_ts.csv")
    r = client.post("/api/timeseries/stationarity", json={"session_id": sid, "value_col": "const_ts"})
    assert r.status_code == 400
    assert "constant" in r.json()["detail"].lower()


def test_f09_forest_delegates_meta_to_engine_and_rejects_zero_width_ci(client):
    r_zero = client.post("/api/charts/forest", json={
        "rows": [
            {"label": "Sub A", "est": 1.5, "ci_low": 1.5, "ci_high": 1.5},
            {"label": "Sub B", "est": 0.8, "ci_low": 0.5, "ci_high": 1.2},
        ],
        "do_meta": True,
    })
    assert r_zero.status_code == 422

    rows = [
        {"label": "S1", "est": 1.8, "ci_low": 1.1, "ci_high": 2.9},
        {"label": "S2", "est": 0.7, "ci_low": 0.4, "ci_high": 1.2},
        {"label": "S3", "est": 2.4, "ci_low": 1.4, "ci_high": 4.1},
    ]
    r_dl = client.post("/api/charts/forest", json={
        "rows": rows, "effect_label": "OR", "x_axis": "log", "do_meta": True, "meta_method": "DL",
    })
    r_fe = client.post("/api/charts/forest", json={
        "rows": rows, "effect_label": "OR", "x_axis": "log", "do_meta": True, "meta_method": "FE",
    })
    r_ref = client.post("/api/meta/analyze", json={
        "studies": [{"label": d["label"], "effect": d["est"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]} for d in rows],
        "measure": "OR", "tau2_method": "DL",
    })
    assert r_dl.status_code == 200 and r_fe.status_code == 200 and r_ref.status_code == 200
    assert r_dl.json()["meta"]["pooled_est"] == r_ref.json()["random"]["effect"]
    assert r_fe.json()["meta"]["pooled_est"] == r_ref.json()["fixed"]["effect"]




