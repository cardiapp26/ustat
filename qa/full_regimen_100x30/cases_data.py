"""Data grid, Compute, Merge, Missing, Meta, Power, output and project sections.

Everything that changes a dataset runs on "@scratch" (a copy of the scored
frame), in the order listed, so the analysis sessions stay untouched.
"""

from __future__ import annotations

from fixtures import DATASET, meta_studies, main_frame
from harness import Case, get, post

M = "@main"
X = "@scratch"
CSV_BYTES = DATASET.read_bytes()
UPLOAD = {"file": ("dataset.csv", CSV_BYTES, "text/csv")}


def _reversed_columns(sessions: dict) -> dict:
    from services import store
    return {"columns": list(reversed(store.get(sessions["scratch"]).columns))}


def data_grid() -> list[Case]:
    s = "Data"
    sx = f"/api/sessions/{X}"
    return [
        post("DAT-01", s, "upload", "/api/upload/", files=UPLOAD, need=("session_id",)),
        get("DAT-02", s, "upload", f"/api/upload/{M}/ingest_report"),
        get("DAT-03", s, "session", f"/api/sessions/{M}", need=("columns",)),
        get("DAT-04", s, "session", f"/api/sessions/{M}/frame", params={"columns": "age,arm"}),
        post("DAT-05", s, "grid", f"/api/sessions/{M}/grid_rows",
             {"sort": [{"col": "age", "dir": "desc"}], "filters": {"arm": "treat"}}),
        post("DAT-06", s, "grid", f"/api/sessions/{M}/grid_rows", {"missing_only": True}),
        get("DAT-07", s, "session", f"/api/sessions/{M}/missing_codes"),
        get("DAT-08", s, "session", f"/api/sessions/{M}/name_suggestions"),
        get("DAT-10", s, "split file", f"/api/sessions/{M}/split_levels", params={"column": "arm"}),
        post("DAT-11", s, "kind override", f"{sx}/kind", {"column": "diabetes", "kind": "categorical"}),
        post("DAT-12", s, "kind override", f"{sx}/kind", {"column": "diabetes", "kind": "numeric"}),
        post("DAT-13", s, "decimals", f"{sx}/decimals", {"column": "crp", "decimals": 1}),
        get("DAT-09", s, "decimals", f"{sx}/decimals"),
        post("DAT-14", s, "dictionary", f"{sx}/metadata",
             {"columns": {"crp": {"label": "C-reactive protein", "units": "mg/L"},
                          "diabetes": {"value_labels": {"0": "No", "1": "Yes"}}}}),
        post("DAT-15", s, "dictionary", f"{sx}/swap_value_labels",
             {"column": "diabetes", "labels": {"0": "No", "1": "Yes"}}),
        Case("DAT-16", s, "cell edit", "PATCH", f"{sx}/cell", {"row_index": 0, "column": "age", "value": 55.5}),
        post("DAT-17", s, "cell edit", f"{sx}/set_cells",
             {"cells": [{"row_index": 1, "column": "age"}, {"row_index": 2, "column": "age"}], "value": "60"}),
        post("DAT-18", s, "cell edit", f"{sx}/clear_cells", {"cells": [{"row_index": 3, "column": "age"}]}),
        post("DAT-19", s, "undo redo", f"{sx}/undo"),
        post("DAT-20", s, "undo redo", f"{sx}/redo"),
        get("DAT-21", s, "audit", f"{sx}/audit"),
        post("DAT-22", s, "select cases", f"{sx}/select_cases",
             {"conditions": [{"column": "age", "operator": "gte", "value": 50}], "apply": True}, need=("selected",)),
        Case("DAT-23", s, "select cases", "DELETE", f"{sx}/select_cases"),
        post("DAT-24", s, "weight cases", f"{sx}/weight_cases", {"column": "admissions"}),
        Case("DAT-25", s, "weight cases", "DELETE", f"{sx}/weight_cases", empty_ok=True),
        post("DAT-26", s, "columns", f"{sx}/reorder_columns", _reversed_columns),
        post("DAT-27", s, "session", f"{sx}/rename", {"filename": "renamed.csv"}),
        Case("DAT-28", s, "rows", "DELETE", f"{sx}/row/99"),
        post("DAT-29", s, "session", "/api/sessions/blank"),
    ]


def compute() -> list[Case]:
    s, c = "Compute", "compute"
    cx = f"/api/compute/{X}"
    cases = [
        post("CMP-01", s, c, f"{cx}/formula", {"formula": "ldl / hdl", "new_col": "ldl_hdl"}),
        post("CMP-02", s, c, f"{cx}/formula", {"formula": "LOG(crp)", "new_col": "log_crp"}),
        post("CMP-03", s, c, f"{cx}/formula", {"formula": "log(crp)", "new_col": "bad"}, expect=(400, 422),
             note="unsupported function must be refused with a hint"),
    ]
    transforms = ["ln", "log10", "sqrt", "square", "zscore", "tscore", "tertile", "quartile", "median_split"]
    cases += [post(f"CMP-{i:02d}", s, "transform", f"{cx}/transform",
                   {"source_col": "crp", "transform": t, "new_col": f"crp_{t}"})
              for i, t in enumerate(transforms, 4)]
    cases += [
        post("CMP-13", s, "recode", f"{cx}/recode",
             {"rules": [{"conditions": [{"col": "age", "op": "<", "val": 60}], "result": "young"}],
              "else_val": "old", "new_col": "age_grp"}),
        post("CMP-14", s, c, f"{cx}/rename", {"old_name": "age_grp", "new_name": "age_group"}),
        post("CMP-15", s, c, f"{cx}/replace_values", {"column": "age_group", "mapping": {"young": "<60", "old": ">=60"}}),
        post("CMP-16", s, c, f"{cx}/find_replace", {"columns": ["site"], "find_value": "s1", "replace_value": "site1"}),
        post("CMP-17", s, c, f"{cx}/duplicate_column", {"column": "qol"}),
        post("CMP-18", s, c, f"{cx}/add_column", {"name": "notes"}),
        post("CMP-19", s, c, f"{cx}/paste_column", {"name": "pasted", "values": ["1", "2", None]}),
        post("CMP-20", s, c, f"{cx}/fill_blanks", {"column": "smoke", "value": "unknown", "new_column": "smoke_f"}),
        post("CMP-21", s, c, f"{cx}/clean_outliers", {"columns": ["crp"]}),
        post("CMP-22", s, c, f"{cx}/parse_dates", {"column": "visit_date", "preview_only": True}),
        post("CMP-23", s, c, f"{cx}/parse_dates", {"column": "visit_date"}),
        post("CMP-24", s, c, f"{cx}/deduplicate", {"key_columns": ["site", "arm"], "dry_run": True}),
        post("CMP-25", s, c, f"{cx}/missing_diagnostics", {"columns": ["qol", "crp"]}),
        get("CMP-26", s, c, f"{cx}/unique/stage"),
        get("CMP-27", s, c, f"{cx}/column_values/stage"),
        post("CMP-28", s, c, f"{cx}/add_row", {}),
        post("CMP-29", s, c, f"{cx}/paste_cells", {"start_row": 0, "start_col": "notes", "tsv": "a\nb"}),
        post("CMP-30", s, c, f"{cx}/paste", {"tsv": "pid\tage\n901\t50\n902\t61", "mode": "append"}),
        post("CMP-31", s, c, f"{cx}/delete_rows", {"row_indices": [0]}),
        post("CMP-32", s, c, f"{cx}/drop_missing", {"columns": ["qol"]}),
        post("CMP-33", s, c, f"{cx}/delete_columns", {"columns": ["notes", "pasted"]}),
        Case("CMP-34", s, c, "DELETE", f"{cx}/column/bad", expect=(404,), note="column never created"),
        Case("CMP-35", s, c, "DELETE", f"{cx}/column/qol_copy", expect=(200, 404)),
    ]
    return cases


def clinical() -> list[Case]:
    """Clinical calculators. The file carries proxy columns for these inputs."""
    cx = f"/api/compute/{X}/clinical"
    maps = {
        "bmi": {"weight": "weight_kg", "height": "height_cm"},
        "bsa": {"weight": "weight_kg", "height": "height_cm"},
        "map": {"sbp": "sbp_base", "dbp": "dbp"},
        "egfr": {"age": "age", "sex": "sex", "creatinine": "creatinine"},
        "fib4": {"age": "age", "ast": "ast", "alt": "alt", "platelets": "platelets"},
        "aip": {"tg": "tg", "hdl": "hdl"},
        "non_hdl": {"total_cholesterol": "tc", "hdl": "hdl"},
        "tc_hdl_ratio": {"total_cholesterol": "tc", "hdl": "hdl"},
        "tg_hdl_ratio": {"tg": "tg", "hdl": "hdl"},
        "cmi": {"tg": "tg", "hdl": "hdl", "waist": "waist", "height": "height_cm"},
        "qtc": {"qt": "qt", "hr": "hr"},
        "chadsvasc": {"age": "age", "sex": "sex", "diabetes": "diabetes"},
        "chadsva": {"age": "age", "diabetes": "diabetes"},
        "hasbled": {"age": "age"},
        "grace": {"age": "age", "hr": "hr", "sbp": "sbp_base", "creatinine": "creatinine"},
        "maggic": {"age": "age", "sbp": "sbp_base", "bmi": "bmi", "creatinine": "creatinine", "ef": "ef"},
        "h2fpef": {"age": "age", "bmi": "bmi"},
        "timi_nstemi": {"age": "age"},
        "timi_stemi": {"age": "age", "sbp": "sbp_base", "hr": "hr"},
    }
    return [post(f"CLN-{i:02d}", "Compute", "clinical scores", f"{cx}/{name}",
                 {"column_map": cm, "female_value": "F", "new_col": f"calc_{name}"})
            for i, (name, cm) in enumerate(maps.items(), 1)]


def merge_missing() -> list[Case]:
    mg = {"session_id": X, "other_session_id": "@merge", "left_on": ["pid"], "right_on": ["pid"], "how": "left"}
    md = "/api/missing_data"
    cols = ["ldl", "hdl", "crp", "qol"]
    return [
        post("MRG-01", "Compute", "merge", "/api/merge/preview", mg),
        post("MRG-02", "Compute", "merge", "/api/merge/apply", mg),
        post("MIS-01", "Missing", "pattern", f"{md}/pattern", {"session_id": M}),
        post("MIS-02", "Missing", "mcar", f"{md}/mcar_test", {"session_id": M, "columns": cols}),
        post("MIS-03", "Missing", "compare", f"{md}/imputation_compare",
             {"session_id": M, "columns": cols, "strategies": ["mean", "median", "mice", "listwise"]}),
        post("MIS-04", "Missing", "mnar", f"{md}/mnar_sensitivity",
             {"session_id": M, "columns": ["qol"], "outcome_col": "event_binary", "predictors": ["qol", "age"],
              "delta_values": [-2, 0, 2]}),
        post("MIS-05", "Missing", "mice", "/api/survival_advanced/mice_preview", {"session_id": M, "columns": cols}),
        post("MIS-06", "Missing", "mice", "/api/survival_advanced/mice",
             {"session_id": X, "columns": ["ldl", "hdl"], "new_columns": True}),
        post("MIS-07", "Missing", "external impute", f"{md}/external_impute_reference_columns", files=UPLOAD),
        post("MIS-08", "Missing", "external impute", f"{md}/external_impute_preview", files=UPLOAD,
             form={"session_id": M, "target": "qol", "predictors": "age,bmi"}),
        post("MIS-09", "Missing", "external impute", f"{md}/external_impute_apply", files=UPLOAD,
             form={"session_id": X, "target": "crp", "predictors": "age,bmi"}),
    ]


def meta_power() -> list[Case]:
    studies = meta_studies(main_frame())
    generic = [{"label": f"S{i}", "effect": e, "ci_low": lo, "ci_high": hi, "moderator": m}
               for i, (e, lo, hi, m) in enumerate([(0.62, 0.35, 1.10, 55), (0.48, 0.25, 0.92, 61),
                                                    (0.81, 0.44, 1.49, 66), (0.70, 0.50, 0.98, 70)], 1)]
    cases = [
        post("META-01", "Meta", "analyze", "/api/meta/analyze", {"studies": studies, "measure": "OR"}),
        post("META-02", "Meta", "analyze", "/api/meta/analyze",
             {"studies": studies, "measure": "RR", "tau2_method": "REML", "hartung_knapp": True}),
        post("META-03", "Meta", "analyze", "/api/meta/analyze", {"studies": generic, "measure": "HR"}),
        post("META-04", "Meta", "bias", "/api/meta/bias", {"studies": studies}),
        post("META-05", "Meta", "subgroup", "/api/meta/subgroup", {"studies": studies}),
        post("META-06", "Meta", "regression", "/api/meta/regression", {"studies": studies}),
    ]
    power = [
        {"test": "t_two", "solve_for": "n", "power": 0.8, "effect_size": 0.5},
        {"test": "t_two", "solve_for": "power", "n": 50, "effect_size": 0.5},
        {"test": "t_two", "solve_for": "effect_size", "n": 50, "power": 0.8},
        {"test": "t_one", "solve_for": "n", "power": 0.8, "effect_size": 0.4},
        {"test": "anova", "solve_for": "n", "power": 0.8, "effect_size": 0.25, "k_groups": 3},
        {"test": "correlation", "solve_for": "n", "power": 0.8, "effect_size": 0.3},
        {"test": "proportion", "solve_for": "n", "power": 0.8, "p1": 0.38, "p2": 0.2},
        {"test": "chi2", "solve_for": "n", "power": 0.8, "effect_size": 0.3},
        {"test": "logistic", "solve_for": "n", "power": 0.8, "log_or": 0.7, "p_event": 0.35},
        {"test": "survival_cox", "solve_for": "n", "power": 0.8, "hr": 0.6, "event_rate": 0.6, "attrition": 0.1},
    ]
    cases += [post(f"PWR-{i:02d}", "Power", p["test"], "/api/stats/power", p) for i, p in enumerate(power, 1)]
    return cases


def output_project() -> list[Case]:
    s = "Output"
    doc = {"items": [{"title": "Result", "blocks": [
        {"type": "heading", "text": "Logistic"}, {"type": "paragraph", "text": "OR 0.41"},
        {"type": "table", "rows": [["Term", "OR"], ["arm", "0.41"]], "header_rows": 1}]}]}
    return [
        get("OUT-01", s, "export data", f"/api/sessions/{M}/export/csv", binary=True),
        get("OUT-02", s, "export data", f"/api/sessions/{M}/export/xlsx", binary=True),
        get("OUT-03", s, "export data", f"/api/sessions/{M}/export", params={"fmt": "sav"}, binary=True),
        get("OUT-04", s, "export data", f"/api/sessions/{M}/export", params={"fmt": "tsv"}, binary=True),
        get("OUT-04b", s, "export data", f"/api/sessions/{M}/export", params={"fmt": "dta"}, expect=(200,),
            note="Stata export; absent if refused"),
        get("OUT-05", s, "session file", f"/api/sessions/{M}/save_session", binary=True),
        post("OUT-06", s, "output viewer", "/api/pub_export/output_docx", doc, binary=True),
        post("OUT-07", s, "styled table", "/api/pub_export/styled_table",
             {"title": "T", "columns": ["Term", "OR"], "rows": [["arm", "0.41"]]}, binary=True),
        post("OUT-08", s, "captions", "/api/pub_export/figure_caption", {"figure_type": "km", "params": {}}),
        post("OUT-09", s, "methods", "/api/pub_export/method_appendix", {"session_id": X}, binary=True),
        get("OUT-10", s, "project", f"/api/project/{X}/save", binary=True),
        post("OUT-11", s, "project", f"/api/project/{X}/save", {"ui_state": {"activeTab": "data"}}, binary=True),
        post("OUT-12", s, "project", f"/api/project/{X}/script", {}, params={"lang": "python"}, binary=True),
        post("OUT-13", s, "project", f"/api/project/{X}/script", {}, params={"lang": "r"}, binary=True),
        post("OUT-14", s, "syntax", "/api/project/syntax",
             {"panel": "hypothesis", "params": {"test": "ttest", "column": "sbp_m6", "group_column": "arm"}}),
        get("SYS-01", "System", "health", "/api/health"),
        get("SYS-02", "System", "engine", "/api/engine/identity"),
        get("SYS-03", "System", "engine", "/api/engine/r/identity"),
        get("SYS-04", "System", "code runner", "/api/code/status"),
        post("SYS-05", "System", "code runner", "/api/code/run",
             {"session_id": M, "code": "print(df.shape)"}, expect=(200, 403, 503), note="disabled unless ENABLE_CODE_RUNNER=1"),
        get("SYS-06", "System", "legal", "/privacy", binary=True),
        get("SYS-07", "System", "legal", "/terms", binary=True),
        get("SYS-08", "System", "legal", "/security", binary=True),
        get("SYS-09", "System", "legal", "/.well-known/security.txt", binary=True),
    ]


def all_cases() -> list[Case]:
    return [*data_grid(), *compute(), *clinical(), *merge_missing(), *meta_power(), *output_project()]
