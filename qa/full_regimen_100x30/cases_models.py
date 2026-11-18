"""Models section: regression, RCS, threshold, progressive adjustment,
subgroup, ML, time series, validation; plus PSM, IPTW, Causal and DCA."""

from __future__ import annotations

from harness import Case, find_key, post

M = "@main"
LOGIT = ["age", "stage", "diabetes", "arm", "bmi"]
COUNT = ["age", "arm", "diabetes"]
PS_COVS = ["age", "diabetes", "stage", "bmi"]


def _n_is(expected: int):
    def check(body):
        got = find_key(body, "n") or find_key(body, "n_obs") or find_key(body, "nobs")
        return None if got == expected else f"n = {got}, expected {expected}"
    return check


def regression() -> list[Case]:
    s, r = "Models", "regression"
    lin = {"session_id": M, "outcome": "qol", "predictors": ["age", "arm", "stage", "mediator"]}
    logit = {"session_id": M, "outcome": "event_binary", "predictors": LOGIT}
    count = {"session_id": M, "outcome": "admissions", "predictors": COUNT, "exposure_col": "time"}
    return [
        post("REG-01", s, r, "/api/models/linear", lin, check=_n_is(93)),
        post("REG-02", s, r, "/api/models/linear", {**lin, "robust_se": True, "interactions": [["age", "arm"]]}),
        post("REG-03", s, r, "/api/models/linear", {**lin, "imputation": "mice"}),
        post("REG-04", s, r, "/api/models/linear_diag", lin),
        post("REG-05", s, r, "/api/diagnostics/linear_full", lin),
        post("REG-06", s, r, "/api/models/polynomial",
             {"session_id": M, "outcome": "qol", "predictor": "bmi", "degree": 2, "covariates": ["age"]}),
        post("REG-07", s, r, "/api/models/stepwise",
             {"session_id": M, "model_type": "linear", "outcome": "qol", "criterion": "aic",
              "candidates": ["age", "arm", "stage", "mediator", "bmi", "sex", "diabetes"]}),
        post("REG-08", s, r, "/api/models/stepwise",
             {"session_id": M, "model_type": "logistic", "outcome": "event_binary", "candidates": LOGIT}),
        post("REG-09", s, r, "/api/models/logistic", logit, check=_n_is(100)),
        post("REG-10", s, r, "/api/models/logistic",
             {**logit, "predictors": [*LOGIT, "smoke"]}, check=_n_is(94)),
        post("REG-11", s, r, "/api/models/logistic", {**logit, "use_firth": True}),
        post("REG-12", s, r, "/api/models/firth_logistic", logit),
        post("REG-13", s, r, "/api/models/logistic_table", logit),
        post("REG-14", s, r, "/api/model_diagnostics/logistic_diagnostics", logit),
        post("REG-15", s, r, "/api/decision_curve/hosmer_lemeshow", logit),
        post("REG-16", s, r, "/api/nomogram/build", logit, note="categorical predictors stage and arm"),
        post("REG-16b", s, r, "/api/nomogram/build", {**logit, "predictors": ["age", "bmi", "diabetes"]}),
        post("REG-16c", s, r, "/api/nomogram/build",
             {"session_id": M, "outcome": "status", "predictors": ["age", "bmi"], "model_type": "cox"}),
        post("REG-17", s, r, "/api/models/poisson", count),
        post("REG-18", s, r, "/api/models/negbinom", count),
        post("REG-19", s, r, "/api/models/zip", count),
        post("REG-20", s, r, "/api/models/zinb", count),
        post("REG-21", s, r, "/api/models/gamma",
             {"session_id": M, "outcome": "crp", "predictors": ["age", "stage", "arm"]}),
        post("REG-22", s, r, "/api/models/ordinal",
             {"session_id": M, "outcome": "grade", "predictors": ["age", "stage", "arm"],
              "level_order": ["mild", "moderate", "severe"]}),
        post("REG-23", s, r, "/api/models/multinomial",
             {"session_id": M, "outcome": "smoke", "predictors": ["age", "sex"]}, check=_n_is(94)),
        post("REG-24", s, r, "/api/models/lmm",
             {"session_id": M, "outcome": "qol", "fixed_effects": ["arm", "age"], "group_col": "site"}),
        post("REG-25", s, r, "/api/models/lmm",
             {"session_id": "@long", "outcome": "sbp", "fixed_effects": ["arm", "month"], "group_col": "pid"}),
        post("REG-26", s, r, "/api/models/lmm",
             {"session_id": M, "outcome": "qol", "fixed_effects": ["arm", "age"], "group_col": "pid"},
             expect=(422,), note="one row per group must be refused"),
        post("REG-27", s, r, "/api/models/gee",
             {"session_id": M, "outcome": "qol", "predictors": ["arm", "age"], "group_col": "site",
              "cov_struct": "exchangeable"}),
        post("REG-28", s, r, "/api/models/gee",
             {"session_id": M, "outcome": "event_binary", "predictors": ["arm", "age"], "group_col": "site",
              "family": "binomial"}),
        post("REG-29", s, r, "/api/models/multi_outcome_regression",
             {"session_id": M, "outcomes": ["qol", "sbp_m6"], "predictors": ["arm"], "covariates": ["age"]}),
        post("REG-30", s, r, "/api/model_compare/compare_models",
             {"session_id": M, "outcome": "event_binary",
              "model_specs": [{"name": "base", "predictors": ["age", "stage"]},
                              {"name": "full", "predictors": ["age", "stage", "bmi"]}]}),
        post("REG-31", s, r, "/api/model_compare/nested_lr_test",
             {"session_id": M, "outcome": "event_binary", "predictors_reduced": ["age", "stage"],
              "predictors_full": ["age", "stage", "bmi"]}),
        post("REG-32", s, r, "/api/models/causal_sensitivity",
             {"observed_estimate": 0.45, "ci_low": 0.2, "ci_high": 0.95, "measure": "or"}),
        post("REG-33", s, r, "/api/model_diagnostics/causal_sensitivity",
             {"observed_estimate": 0.45, "ci_low": 0.2, "ci_high": 0.95, "measure": "or"}),
        post("REG-34", s, r, "/api/models/mnar_sensitivity",
             {"session_id": M, "columns": ["qol"], "outcome_col": "event_binary", "predictors": ["qol", "age"],
              "delta_values": [-2, 0, 2]}),
        post("REG-35", s, r, "/api/model_diagnostics/missing_data_sensitivity",
             {"session_id": M, "outcome": "event_binary", "predictors": ["age", "crp"]}),
    ]


def rcs_and_friends() -> list[Case]:
    s = "Models"
    rcs = {"session_id": M, "predictor": "bmi", "outcome": "event_binary", "covariates": ["age", "sex", "stage"]}
    return [
        post("RCS-01", s, "rcs", "/api/models/rcs", rcs),
        post("RCS-02", s, "rcs", "/api/models/rcs", {**rcs, "n_knots": 3, "ref_strategy": "nadir"}),
        post("RCS-03", s, "rcs", "/api/models/rcs", {**rcs, "n_knots": 5, "ref_value": 25.0}),
        post("RCS-04", s, "rcs", "/api/models/rcs",
             {"session_id": M, "predictor": "bmi", "outcome": "qol", "model_type": "linear"}),
        post("RCS-05", s, "rcs", "/api/models/rcs",
             {"session_id": M, "predictor": "bmi", "outcome": "admissions", "model_type": "poisson",
              "exposure_col": "time"}),
        post("RCS-06", s, "rcs", "/api/models/rcs",
             {"session_id": M, "predictor": "bmi", "model_type": "cox", "duration_col": "time",
              "event_col": "status", "covariates": ["age", "arm"], "risk_horizon": 24}),
        post("RCS-07", s, "rcs", "/api/models/rcs", {**rcs, "interaction_covariates": ["sex"]}),
        post("RCS-08", s, "rcs", "/api/models/rcs", {**rcs, "covariates": ["age", "smoke"]}),
        post("THR-01", s, "threshold", "/api/threshold/analyze",
             {"session_id": M, "outcome": "qol", "exposure": "bmi", "covariates": ["age"]}),
        post("THR-02", s, "threshold", "/api/threshold/analyze",
             {"session_id": M, "outcome": "event_binary", "exposure": "bmi", "outcome_kind": "binary"}),
        post("THR-03", s, "threshold", "/api/threshold/analyze",
             {"session_id": M, "outcome": "status", "exposure": "bmi", "outcome_kind": "survival",
              "time_col": "time"}),
        post("MM-01", s, "multimodel", "/api/multimodel/analyze",
             {"session_id": M, "outcome": "event_binary", "exposure": "arm", "outcome_kind": "binary",
              "models": [{"label": "Crude", "covariates": []}, {"label": "Model 2", "covariates": ["age", "stage"]}],
              "categorical": ["stage"]}),
        post("MM-02", s, "multimodel", "/api/multimodel/analyze",
             {"session_id": M, "outcome": "qol", "exposure": "bmi",
              "models": [{"label": "Crude", "covariates": []}, {"label": "Adj", "covariates": ["age", "sex"]}],
              "categorical": ["sex"]}),
        post("MM-03", s, "multimodel", "/api/multimodel/analyze",
             {"session_id": M, "outcome": "status", "exposure": "arm", "outcome_kind": "survival",
              "time_col": "time", "models": [{"label": "Crude", "covariates": []},
                                             {"label": "Adj", "covariates": ["age"]}]}),
        post("SUB-01", s, "subgroup", "/api/subgroup/analyze",
             {"session_id": M, "outcome": "event_binary", "exposure": "arm", "exposure_level": "treat",
              "subgroups": ["sex", "diabetes", "stage"], "outcome_kind": "binary"}),
        post("SUB-02", s, "subgroup", "/api/subgroup/analyze",
             {"session_id": M, "outcome": "qol", "exposure": "biomarker", "subgroups": ["sex", "stage"]}),
        post("SUB-03", s, "subgroup", "/api/subgroup/analyze",
             {"session_id": M, "outcome": "status", "exposure": "arm", "exposure_level": "treat",
              "subgroups": ["sex"], "outcome_kind": "survival", "time_col": "time"}),
    ]


def ml_ts_validation() -> list[Case]:
    s = "Models"
    ml = {"session_id": M, "outcome": "event_binary", "predictors": ["age", "bmi", "biomarker", "stage", "arm"],
          "n_estimators": 60, "cv_folds": 3, "n_permutation_repeats": 3}
    ts = {"session_id": M, "value_col": "sbp_base"}
    binary_val = {"session_id": "@scored", "outcome": "event_binary", "prob_column": "prob_base", "n_boot": 50}
    return [
        post("ML-01", s, "ml", "/api/ml/random_forest", ml),
        post("ML-02", s, "ml", "/api/ml/gradient_boosting", ml),
        post("ML-03", s, "ml", "/api/ml/feature_importance", ml),
        post("ML-04", s, "ml", "/api/ml/random_forest", {**ml, "outcome": "qol", "task": "regression"}),
        post("ML-05", s, "ml", "/api/survival_advanced/ml_survival_benchmark",
             {"session_id": M, "duration_col": "time", "event_col": "status",
              "predictors": ["age", "bmi", "biomarker"], "n_estimators": 40, "cv_folds": 3,
              "include_partial_dependence": False}),
        post("TS-01", s, "timeseries", "/api/timeseries/stationarity", {**ts, "n_lags": 10}),
        post("TS-02", s, "timeseries", "/api/timeseries/decompose", {**ts, "period": 12}),
        post("TS-03", s, "timeseries", "/api/timeseries/arima", {**ts, "forecast_steps": 6}),
        post("TS-04", s, "timeseries", "/api/timeseries/arima", {**ts, "auto": True, "forecast_steps": 6}),
        post("VAL-01", s, "validation", "/api/model_diagnostics/model_validation",
             {"session_id": M, "outcome": "event_binary", "predictors": ["age", "stage", "biomarker"],
              "n_boot": 50}),
        post("VAL-02", s, "validation", "/api/model_diagnostics/model_validation", binary_val),
        post("VAL-03", s, "validation", "/api/model_diagnostics/model_validation",
             {"session_id": M, "model_type": "cox", "duration_col": "time", "event_col": "status",
              "predictors": ["age", "arm", "stage"], "n_boot": 50}),
        post("VAL-04", s, "validation", "/api/model_diagnostics/external_validation_logistic",
             {"session_id": "@ext", "outcome": "event_binary", "prob_column": "pred_prob", "dev_auc": 0.75}),
        post("VAL-05", s, "validation", "/api/model_diagnostics/nri_idi",
             {"session_id": "@scored", "outcome": "event_binary", "prob_old": "prob_base", "prob_new": "prob_new",
              "cutoff": 0.3}),
        post("VAL-06", s, "validation", "/api/decision_curve/calibration",
             {"session_id": M, "outcome": "event_binary", "predictors": ["age", "stage", "biomarker"], "n_bins": 5}),
        post("VAL-07", s, "added value (Visual)", "/api/model_compare/added_value",
             {"session_id": M, "outcome": "event_binary", "base_predictors": ["age", "stage"],
              "new_predictors": ["biomarker"], "bootstrap": 50}),
    ]


def propensity_causal_dca() -> list[Case]:
    psm = {"session_id": M, "treatment_col": "arm", "treated_level": "treat", "covariates": PS_COVS,
           "outcome_col": "event_binary"}
    iptw = {"session_id": M, "treatment_col": "arm", "treated_level": "treat", "covariates": PS_COVS,
            "outcome_col": "event_binary"}
    dag = {"edges": [["age", "arm"], ["age", "event"], ["arm", "mediator"], ["mediator", "event"], ["arm", "event"]],
           "treatment": "arm", "outcome": "event"}
    dca = {"session_id": M, "outcome": "event_binary", "threshold_range": [0.05, 0.6], "n_thresholds": 30}
    return [
        post("PSM-01", "PSM", "matching", "/api/models/psm", psm),
        post("PSM-02", "PSM", "matching", "/api/models/psm",
             {**psm, "matching_method": "optimal", "ratio": 2, "compute_rosenbaum": True}),
        post("PSM-03", "PSM", "matching", "/api/models/psm",
             {**psm, "outcome_type": "survival", "outcome_col": None, "survival_duration_col": "time",
              "survival_event_col": "status"}),
        post("PSM-04", "PSM", "matching", "/api/models/psm", {**psm, "treated_level": None},
             expect=(422,), note="text treatment without a chosen level must be refused"),
        post("IPTW-01", "IPTW", "weighting", "/api/models/iptw", iptw),
        post("IPTW-02", "IPTW", "weighting", "/api/models/iptw",
             {**iptw, "estimand": "att", "weight_truncation": "percentile"}),
        post("IPTW-03", "IPTW", "weighting", "/api/models/iptw",
             {**iptw, "outcome_type": "survival", "outcome_col": None, "survival_duration_col": "time",
              "survival_event_col": "status"}),
        post("IPTW-04", "IPTW", "weighting", "/api/models/iptw",
             {**iptw, "outcome_type": "continuous", "outcome_col": "qol"}),
        post("IPTW-05", "IPTW", "weighting", "/api/models/iptw", {**iptw, "outcome_col": "grade"},
             expect=(422,), note="non 0/1 outcome must be refused"),
        post("CAU-01", "Causal", "iv", "/api/causal/iv_2sls",
             {"session_id": M, "outcome": "qol", "endogenous": "arm", "instruments": ["instrument"],
              "covariates": ["age"]}),
        post("CAU-02", "Causal", "mediation", "/api/causal/mediation",
             {"session_id": M, "outcome": "qol", "treatment": "arm", "mediator": "mediator", "bootstrap": 200}),
        post("CAU-03", "Causal", "rdd", "/api/causal/rdd",
             {"session_id": M, "outcome": "qol", "running": "bmi", "cutoff": 28.0}),
        post("CAU-04", "Causal", "did", "/api/causal/did",
             {"session_id": "@long2", "outcome": "sbp", "group_col": "arm", "time_col": "post"}),
        post("CAU-05", "Causal", "target trial", "/api/causal/target_trial",
             {"session_id": M, "treatment": "arm", "outcome": "event_binary", "confounders": PS_COVS,
              "eligibility": [{"column": "age", "op": "gte", "value": 40}], "bootstrap": 50}),
        post("CAU-06", "Causal", "dag", "/api/causal/dag_adjustment", dag),
        post("CAU-07", "Causal", "sem", "/api/causal/sem",
             {"session_id": "@scored_num", "treatments": ["treat"], "mediators": ["mediator"],
              "outcomes": ["qol"], "covariates": ["age"], "bootstrap": 100}),
        post("CAU-08", "Causal", "e-value", "/api/survival_advanced/evalue",
             {"estimate": 0.45, "ci_low": 0.2, "ci_high": 0.95, "measure_type": "OR"}),
        post("DCA-01", "DCA", "model", "/api/decision_curve/dca", {**dca, "predictors": ["age", "stage", "biomarker"]}),
        post("DCA-02", "DCA", "probability column", "/api/decision_curve/dca",
             {**dca, "session_id": "@scored", "probability_col": "prob_base"}),
        post("DCA-03", "DCA", "bootstrap", "/api/decision_curve/dca",
             {**dca, "predictors": ["age", "stage"], "bootstrap_corrected": True, "n_boot": 30}),
        post("DCA-04", "DCA", "survival", "/api/decision_curve/dca",
             {"session_id": "@scored", "risk_col": "prob_base", "duration_col": "time", "event_col": "status",
              "time_horizon": 24, "threshold_range": [0.05, 0.6], "n_thresholds": 30}),
        post("DCA-05", "DCA", "external validation", "/api/decision_curve/integrated_extval_dca",
             {"session_id": "@ext", "duration_col": "time", "event_col": "status", "prediction_col": "pred_lp",
              "time_horizon": 12, "n_boot": 30, "threshold_range": [0.05, 0.6]}),
    ]


def all_cases() -> list[Case]:
    return [*regression(), *rcs_and_friends(), *ml_ts_validation(), *propensity_causal_dca()]
