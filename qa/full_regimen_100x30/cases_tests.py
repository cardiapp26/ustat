"""Summary, Table 1, Tests, Correlation and ROC sections."""

from __future__ import annotations

from harness import Case, find_key, get, post

M = "@main"
SBP = ["sbp_base", "sbp_m3", "sbp_m6"]
CONT = ["age", "bmi", "sbp_base", "egfr", "crp"]


def _n_is(expected: int, key: str = "n"):
    def check(body):
        got = find_key(body, key)
        return None if got == expected else f"{key} = {got}, expected {expected}"
    return check


def summary() -> list[Case]:
    s = "Summary"
    return [
        get("SUM-01", s, "descriptive", f"/api/stats/{M}/descriptive"),
        get("SUM-02", s, "descriptive", f"/api/stats/{M}/descriptive", params={"column": "crp"}),
        get("SUM-03", s, "descriptive", f"/api/stats/{M}/frequency", params={"column": "stage"}),
        get("SUM-04", s, "descriptive", f"/api/stats/{M}/missing"),
        get("SUM-05", s, "descriptive", f"/api/stats/{M}/column_summary", params={"column": "crp"}),
        get("SUM-06", s, "descriptive", f"/api/stats/{M}/column_badges"),
        get("SUM-07", s, "descriptive", f"/api/stats/{M}/sparklines"),
        get("SUM-08", s, "descriptive", f"/api/stats/{M}/raw", params={"columns": "age,crp"}),
        get("SUM-09", s, "descriptive", f"/api/stats/{M}/refresh"),
        post("SUM-10", s, "weighted", "/api/stats/weighted_descriptive",
             {"session_id": M, "value_cols": ["age", "qol"], "weight_col": "time", "group_col": "arm"}),
        post("SUM-11", s, "normality", "/api/stats/normality",
             {"session_id": M, "variables": ["age", "crp", "admissions"]}),
        post("SUM-12", s, "normality", "/api/stats/normality",
             {"session_id": M, "variables": ["qol"], "group_column": "arm"}),
    ]


def table1() -> list[Case]:
    s = "Table 1"
    variables = ["age", "sex", "bmi", "stage", "smoke", "diabetes", "ldl", "crp", "egfr"]
    return [
        post("T1-01", s, "grouped", "/api/stats/table1",
             {"session_id": M, "group_column": "arm", "variables": variables}),
        post("T1-02", s, "ungrouped", "/api/stats/table1", {"session_id": M, "variables": variables}),
        post("T1-03", s, "three groups", "/api/stats/table1",
             {"session_id": M, "group_column": "stage", "variables": ["age", "sex", "crp"]}),
        post("T1-04", s, "docx export", "/api/pub_export/table_docx",
             {"session_id": M, "group_column": "arm", "variables": variables}, binary=True),
    ]


def hypothesis() -> list[Case]:
    s, h = "Tests", "hypothesis"
    return [
        post("TST-01", s, h, "/api/stats/ttest", {"session_id": M, "column": "sbp_m6", "group_column": "arm"}),
        post("TST-02", s, h, "/api/stats/ttest", {"session_id": M, "column": "age", "mu": 60}),
        post("TST-03", s, h, "/api/stats/ttest",
             {"session_id": M, "column": "sbp_m6", "group_column": "arm", "method": "welch"}),
        post("TST-04", s, h, "/api/stats/mannwhitney", {"session_id": M, "column": "crp", "group_column": "arm"}),
        post("TST-05", s, h, "/api/stats/anova", {"session_id": M, "column": "qol", "group_column": "stage"}),
        post("TST-06", s, h, "/api/stats/kruskal", {"session_id": M, "column": "qol", "group_column": "stage"}),
        post("TST-07", s, h, "/api/stats/jonckheere_terpstra",
             {"session_id": M, "column": "qol", "group_column": "stage"}),
        post("TST-08", s, h, "/api/stats/wilcoxon_onesample", {"session_id": M, "column": "crp", "mu": 2.0}),
        post("TST-09", s, h, "/api/stats/sign_test", {"session_id": M, "column": "crp", "mu": 2.0}),
        post("TST-10", s, h, "/api/stats/sign_test",
             {"session_id": M, "column": "sbp_base", "comparison_column": "sbp_m6"}),
        post("TST-11", s, h, "/api/stats/tost",
             {"session_id": M, "column": "sbp_base", "group_column": "sex", "low": -8, "high": 8}),
        post("TST-12", s, h, "/api/stats/tost",
             {"session_id": M, "column": "sbp_base", "paired_column": "sbp_m3", "low": -10, "high": 10,
              "test_type": "paired"}),
        post("TST-13", s, h, "/api/stats/chisquare",
             {"session_id": M, "row_column": "event_binary", "col_column": "arm"}),
        post("TST-14", s, h, "/api/stats/fisher", {"session_id": M, "row_column": "event_binary", "col_column": "arm"}),
        post("TST-15", s, h, "/api/advanced_anova/two_way_anova",
             {"session_id": M, "outcome": "qol", "factor1": "arm", "factor2": "stage"}),
        post("TST-16", s, h, "/api/advanced_anova/ancova",
             {"session_id": M, "outcome": "sbp_m6", "group_col": "arm", "covariates": ["sbp_base"]}),
        post("TST-17", s, h, "/api/advanced_anova/mancova",
             {"session_id": M, "outcomes": ["sbp_m6", "qol"], "group_col": "arm", "covariates": ["age"]}),
    ]


def repeated() -> list[Case]:
    s, r = "Tests", "repeated"
    return [
        post("REP-01", s, r, "/api/repeated/paired_ttest",
             {"session_id": M, "col1": "sbp_base", "col2": "sbp_m6"}, check=_n_is(96)),
        post("REP-02", s, r, "/api/repeated/wilcoxon_signed_rank",
             {"session_id": M, "col1": "sbp_base", "col2": "sbp_m6"}),
        post("REP-03", s, r, "/api/repeated/friedman", {"session_id": M, "columns": SBP}),
        post("REP-04", s, r, "/api/repeated/rm_anova",
             {"session_id": "@long", "subject_col": "pid", "within_col": "visit", "value_col": "sbp"}),
        post("REP-05", s, r, "/api/repeated/mixed_anova",
             {"session_id": "@long", "subject_col": "pid", "within_col": "visit", "between_col": "arm",
              "value_col": "sbp"}),
        post("REP-06", s, r, "/api/models/melt",
             {"session_id": "@scratch2", "id_col": "pid", "value_cols": SBP}),
        post("REP-07", s, r, "/api/summary_measures/compute",
             {"session_id": "@long", "subject_col": "pid", "time_col": "month", "value_col": "sbp",
              "group_col": "arm"}),
    ]


def categorical() -> list[Case]:
    s, c = "Tests", "categorical"
    return [
        post("CAT-01", s, c, "/api/categorical/binomial",
             {"session_id": M, "column": "event_binary", "expected_proportion": 0.3}),
        post("CAT-02", s, c, "/api/categorical/one_proportion",
             {"session_id": M, "column": "event_binary", "null_proportion": 0.3}),
        post("CAT-03", s, c, "/api/categorical/two_proportions",
             {"session_id": M, "column": "event_binary", "group_column": "arm"}),
        post("CAT-04", s, c, "/api/categorical/chisquare_gof", {"session_id": M, "column": "stage"}),
        post("CAT-05", s, c, "/api/categorical/chisquare_gof",
             {"session_id": M, "column": "stage", "expected_proportions": {"I": 0.4, "II": 0.35, "III": 0.25}}),
        post("CAT-06", s, c, "/api/categorical/cochran_armitage",
             {"session_id": M, "ordinal_col": "stage", "event_col": "event_binary",
              "level_order": ["I", "II", "III"]}),
        post("CAT-07", s, c, "/api/categorical/mantel_haenszel",
             {"session_id": M, "row_col": "event_binary", "col_col": "arm", "strata_col": "stage"}),
        post("CAT-08", s, c, "/api/categorical/mcnemar",
             {"session_id": M, "col1": "rater1", "col2": "event_binary"}),
        post("CAT-09", s, c, "/api/categorical/cochran_q",
             {"session_id": M, "columns": ["rater1", "event_binary", "diabetes"]}),
        post("CAT-10", s, c, "/api/categorical/paired_categorical",
             {"session_id": M, "col1": "rater1", "col2": "event_binary", "method": "bowker"}),
        post("CAT-11", s, c, "/api/categorical/paired_categorical",
             {"session_id": M, "col1": "rater1", "col2": "event_binary", "method": "stuart_maxwell"}),
    ]


def other_tests() -> list[Case]:
    s = "Tests"
    families = [
        {"name": "primary", "hypotheses": [{"label": "sbp", "p": 0.004}, {"label": "qol", "p": 0.03}]},
        {"name": "secondary", "hypotheses": [{"label": "crp", "p": 0.2}]},
    ]
    direct = [{"label": "young", "events": 12, "person_time": 4000, "standard_population": 6000},
              {"label": "old", "events": 30, "person_time": 3000, "standard_population": 4000}]
    indirect = [{"label": "young", "observed": 12, "person_time": 4000, "reference_rate": 0.002},
                {"label": "old", "observed": 30, "person_time": 3000, "reference_rate": 0.008}]
    cases = [
        post("REL-01", s, "reliability", "/api/reliability/cronbach", {"session_id": M, "items": SBP}),
        post("NI-01", s, "noninferiority", "/api/stats/noninferiority",
             {"session_id": M, "outcome_col": "event_binary", "group_col": "arm", "test_group": "treat",
              "ref_group": "control", "effect": "RD", "margin": 0.10}),
        post("NI-02", s, "noninferiority", "/api/stats/noninferiority",
             {"session_id": M, "outcome_col": "event_binary", "group_col": "arm", "test_group": "treat",
              "ref_group": "control", "effect": "RR", "margin": 1.2}),
        post("NI-03", s, "noninferiority", "/api/stats/noninferiority",
             {"session_id": M, "outcome_col": "sbp_m6", "group_col": "arm", "test_group": "treat",
              "ref_group": "control", "outcome_type": "continuous", "effect": "MD", "margin": 5}),
        post("GK-01", s, "gatekeeping", "/api/multiplicity/gatekeeping", {"families": families}),
        post("GK-02", s, "gatekeeping", "/api/multiplicity/gatekeeping",
             {"families": families, "method": "holm", "logic": "parallel"}),
        post("EPI-01", s, "epidemiology", "/api/epidemiology/rate_ratio",
             {"events1": 50, "person_time1": 800, "events2": 79, "person_time2": 790}),
        post("EPI-02", s, "epidemiology", "/api/epidemiology/direct_standardisation", {"strata": direct}),
        post("EPI-03", s, "epidemiology", "/api/epidemiology/indirect_standardisation", {"strata": indirect}),
        post("FAC-01", s, "factor", "/api/factor/factor_pca",
             {"session_id": M, "items": ["sbp_base", "sbp_m3", "sbp_m6", "age", "egfr", "bmi"]}),
        post("FAC-02", s, "factor", "/api/factor/factor_pca",
             {"session_id": M, "items": ["sbp_base", "sbp_m3", "sbp_m6", "age", "egfr", "bmi"],
              "extraction": "paf", "rotation": "promax", "n_factors": 2}),
    ]
    bayes = [
        ("ttest_one", {"outcome": "age", "mu": 60}),
        ("ttest_paired", {"outcome": "sbp_base", "predictor": "sbp_m6"}),
        ("ttest_ind", {"outcome": "sbp_m6", "predictor": "arm"}),
        ("correlation", {"outcome": "age", "predictor": "egfr"}),
        ("regression", {"outcome": "qol", "predictors": ["age", "mediator"]}),
        ("anova", {"outcome": "qol", "predictor": "stage"}),
    ]
    cases += [post(f"BAY-{i:02d}", s, "bayesian", "/api/bayesian", {"session_id": M, "analysis_type": kind, **extra})
              for i, (kind, extra) in enumerate(bayes, 1)]
    return cases


def correlation() -> list[Case]:
    s = "Correlation"
    pair = {"session_id": M, "method1": "biomarker", "method2": "biomarker2"}
    cases = [post(f"COR-0{i}", s, "matrix", "/api/stats/correlation_matrix",
                  {"session_id": M, "variables": CONT, "method": m})
             for i, m in enumerate(["pearson", "spearman", "kendall"], 1)]
    cases += [
        get("COR-04", s, "matrix", f"/api/stats/{M}/correlation", params={"method": "spearman"}),
        post("COR-05", s, "pair", "/api/stats/correlation_pair", {"session_id": M, "var1": "age", "var2": "egfr"}),
        post("COR-06", s, "partial", "/api/stats/partial_correlation",
             {"session_id": M, "var1": "age", "var2": "egfr", "controls": ["bmi"]}),
        post("COR-07", s, "ordinal association", "/api/stats/ordinal_association",
             {"session_id": M, "row_column": "stage", "col_column": "grade", "row_order": ["I", "II", "III"],
              "col_order": ["mild", "moderate", "severe"]}),
        post("AGR-01", s, "kappa", "/api/stats/cohens_kappa",
             {"session_id": M, "rater1_col": "rater1", "rater2_col": "event_binary"}),
        post("AGR-02", s, "kappa", "/api/stats/cohens_kappa",
             {"session_id": M, "rater1_col": "stage", "rater2_col": "stage", "weights": "linear",
              "level_order": ["I", "II", "III"]}),
        post("AGR-03", s, "kappa", "/api/stats/fleiss_kappa",
             {"session_id": M, "rater_cols": ["rater1", "event_binary", "diabetes"]}),
        post("AGR-04", s, "icc", "/api/stats/icc", {"session_id": M, "rater1_col": "sbp_base", "rater2_col": "sbp_m3"}),
        post("AGR-05", s, "icc", "/api/stats/icc",
             {"session_id": M, "rater_cols": SBP, "agreement": "consistency", "unit": "average"}),
        post("AGR-06", s, "method comparison", "/api/agreement/bland_altman", pair),
        post("AGR-07", s, "method comparison", "/api/agreement/concordance", pair),
        post("AGR-08", s, "method comparison", "/api/agreement/deming", pair),
        post("AGR-09", s, "method comparison", "/api/agreement/passing_bablok", pair),
    ]
    return cases


def roc() -> list[Case]:
    s = "ROC"
    return [
        post("ROC-01", s, "single", "/api/stats/roc",
             {"session_id": M, "score_column": "biomarker", "outcome_column": "event_binary"}, need=("auc",)),
        post("ROC-02", s, "single", "/api/stats/roc",
             {"session_id": M, "score_column": "biomarker", "outcome_column": "event_binary",
              "manual_cutoff": 11.0, "prevalence": 0.2}),
        post("ROC-03", s, "stratified", "/api/stats/roc",
             {"session_id": M, "score_column": "biomarker", "outcome_column": "event_binary", "stratify_by": "sex"}),
        post("ROC-04", s, "compare", "/api/stats/roc_compare",
             {"session_id": M, "score_column_1": "biomarker", "score_column_2": "biomarker2",
              "outcome_column": "event_binary"}),
        post("ROC-05", s, "multi compare", "/api/stats/roc_multi_compare",
             {"session_id": M, "score_columns": ["biomarker", "biomarker2", "crp"], "outcome_column": "event_binary"}),
        post("ROC-06", s, "combined", "/api/stats/roc_combined",
             {"session_id": M, "predictor_columns": ["biomarker", "age", "stage"], "outcome_column": "event_binary"}),
    ]


def all_cases() -> list[Case]:
    return [*summary(), *table1(), *hypothesis(), *repeated(), *categorical(), *other_tests(),
            *correlation(), *roc()]
