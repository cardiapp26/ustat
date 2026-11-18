"""Models > Survival: Kaplan-Meier, Cox family, life table and the advanced methods."""

from __future__ import annotations

from harness import Case, find_key, post

M = "@main"
TE = {"duration_col": "time", "event_col": "status"}
COX = ["age", "arm", "stage", "diabetes"]
MS_COLS = {"id_col": "id", "from_state_col": "from_state", "to_state_col": "to_state",
           "entry_col": "entry", "exit_col": "exit", "event_col": "event"}
REC_COLS = {"id_col": "pid", "start_col": "start", "stop_col": "stop", "event_col": "event"}


def _n_is(expected: int):
    def check(body):
        got = find_key(body, "n") or find_key(body, "n_obs") or find_key(body, "n_total")
        return None if got == expected else f"n = {got}, expected {expected}"
    return check


def km_and_cox() -> list[Case]:
    s, k = "Models", "survival"
    sa = "/api/models/survival"
    return [
        post("KM-01", s, k, f"{sa}/km", {"session_id": M, **TE}),
        post("KM-02", s, k, f"{sa}/km",
             {"session_id": M, **TE, "group_col": "arm", "risk_times": [0, 12, 24, 36], "survival_times": [12, 24]}),
        post("KM-03", s, k, f"{sa}/km",
             {"session_id": M, **TE, "group_col": "smoke", "pairwise": True, "pairwise_correction": "holm"}),
        post("KM-04", s, k, f"{sa}/km", {"session_id": M, **TE, "group_col": "arm", "stratify_col": "sex"}),
        post("LT-01", s, k, f"{sa}/life_table",
             {"session_id": M, "time_col": "time", "event_col": "status", "interval_width": 6}),
        post("LT-02", s, k, f"{sa}/life_table",
             {"session_id": M, "time_col": "time", "event_col": "status", "group_col": "arm", "n_intervals": 6}),
        post("COX-01", s, k, f"{sa}/cox", {"session_id": M, **TE, "predictors": COX}, check=_n_is(100)),
        post("COX-02", s, k, f"{sa}/cox",
             {"session_id": M, **TE, "predictors": [*COX, "crp"], "imputation": "mice"}),
        post("COX-03", s, k, f"{sa}/cox",
             {"session_id": M, **TE, "predictors": COX, "interactions": [["age", "arm"]]}),
        post("COX-04", s, k, f"{sa}/cox_uni_multi", {"session_id": M, **TE, "predictors": COX}),
        post("COX-05", s, k, f"{sa}/cox_model_specs",
             {"session_id": M, **TE, "exposure": "arm", "exposure_reference": "control",
              "specs": [{"label": "Model 1", "covariates": ["age"]},
                        {"label": "Model 2", "covariates": ["age", "stage", "diabetes"]}]}),
        post("COX-06", s, k, f"{sa}/cox_horizons",
             {"session_id": M, **TE, "predictor": "arm", "covariates": ["age"], "horizons": [12.0, 24.0]}),
        post("COX-07", s, k, f"{sa}/cox_rcs",
             {"session_id": M, **TE, "spline_terms": [{"column": "bmi", "n_knots": 4}],
              "covariates": ["age", "arm", "stage"]}),
        post("COX-08", s, k, f"{sa}/cox_rcs",
             {"session_id": M, **TE, "spline_terms": [{"column": "bmi", "n_knots": 3}, {"column": "age", "n_knots": 3}],
              "include_interaction": True}),
        post("COX-09", s, k, f"{sa}/cox_tv", {"session_id": "@rec", **REC_COLS, "predictors": ["age", "arm"]}),
        post("COX-10", s, k, "/api/model_diagnostics/cox_diagnostics", {"session_id": M, **TE, "predictors": COX}),
    ]


def advanced() -> list[Case]:
    s, k = "Models", "survival advanced"
    sa = "/api/survival_advanced"
    return [
        post("ADV-01", s, k, f"{sa}/rmst", {"session_id": M, **TE, "tau": 30, "group_col": "arm"}),
        post("ADV-02", s, k, f"{sa}/landmark",
             {"session_id": M, **TE, "landmark_time": 6, "group_col": "arm", "predictors": ["age", "stage"]}),
        post("ADV-03", s, k, f"{sa}/fine_gray",
             {"session_id": M, "duration_col": "time", "event_col": "cmp_status", "event_of_interest": 1,
              "group_col": "arm"}),
        post("ADV-04", s, k, f"{sa}/fine_gray",
             {"session_id": M, "duration_col": "time", "event_col": "cmp_status", "event_of_interest": 1,
              "predictors": ["age", "arm"]}),
        post("ADV-05", s, k, f"{sa}/interval_censored",
             {"session_id": M, "lower_col": "ic_l", "upper_col": "ic_r", "group_col": "arm"}),
        post("ADV-06", s, k, f"{sa}/interval_censored",
             {"session_id": M, "lower_col": "ic_l", "upper_col": "ic_r", "covariates": ["age", "arm"]}),
        post("ADV-07", s, k, f"{sa}/frailty",
             {"session_id": M, **TE, "cluster_col": "site", "predictors": ["age", "arm"]}),
        post("ADV-08", s, k, f"{sa}/recurrent_lwyy", {"session_id": "@rec", **REC_COLS, "predictors": ["age", "arm"]}),
        post("ADV-09", s, k, f"{sa}/recurrent_lwyy",
             {"session_id": "@rec", **REC_COLS, "predictors": ["age", "arm"], "model_type": "wlw",
              "include_negative_binomial": True}),
        post("ADV-10", s, k, f"{sa}/multistate", {"session_id": "@ms", **MS_COLS, "predictors": ["age", "arm"]}),
        post("ADV-11", s, k, f"{sa}/dynamic_prediction",
             {"session_id": "@ms", **MS_COLS, "landmark_time": 6.0, "current_state": 1,
              "predictors": ["age", "arm"], "horizon": 12.0, "n_points": 5}),
        post("ADV-12", s, k, f"{sa}/joint_model",
             {"session_id_long": "@long", "id_col": "pid", "time_col": "month", "y_cols": ["sbp"],
              "long_predictors": ["arm"], "surv_predictors": ["age", "arm"], "duration_col": "time",
              "event_col": "status"}),
        post("ADV-13", s, k, f"{sa}/external_validation",
             {"session_id": "@ext", **TE, "predicted_lp_col": "pred_lp", "time_points": [12.0, 24.0]}),
        post("ADV-14", s, k, f"{sa}/causal_sensitivity",
             {"observed_estimate": 0.47, "ci_low": 0.27, "ci_high": 0.82, "measure": "hr"}),
        post("ADV-15", s, k, f"{sa}/evalue",
             {"estimate": 0.47, "ci_low": 0.27, "ci_high": 0.82, "measure_type": "HR"}),
    ]


def all_cases() -> list[Case]:
    return [*km_and_cox(), *advanced()]
