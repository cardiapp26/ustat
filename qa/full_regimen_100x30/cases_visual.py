"""Visual section: every chart endpoint, composites, forest builder, rendering."""

from __future__ import annotations

from harness import Case, post

M = "@main"
SBP = ["sbp_base", "sbp_m3", "sbp_m6"]
FOREST_ROWS = [
    {"label": "Site 1", "est": 0.62, "ci_low": 0.35, "ci_high": 1.10, "n": 40},
    {"label": "Site 2", "est": 0.48, "ci_low": 0.25, "ci_high": 0.92, "n": 35},
    {"label": "Site 3", "est": 0.81, "ci_low": 0.44, "ci_high": 1.49, "n": 25},
]
FIGURE = {"data": [{"type": "scatter", "x": [1, 2, 3], "y": [2, 1, 3]}], "layout": {"title": {"text": "t"}}}


def basic() -> list[Case]:
    s, c = "Visual", "charts"
    ch = "/api/charts"
    return [
        post("CH-01", s, c, f"{ch}/histogram", {"session_id": M, "x": "crp"}),
        post("CH-02", s, c, f"{ch}/histogram", {"session_id": M, "x": "crp", "color": "arm", "log_x": True}),
        post("CH-03", s, c, f"{ch}/boxplot", {"session_id": M, "x": "stage", "y": "qol"}),
        post("CH-04", s, c, f"{ch}/boxplot", {"session_id": M, "x": "stage", "y": "qol", "color": "arm"}),
        post("CH-05", s, c, f"{ch}/scatter", {"session_id": M, "x": "age", "y": "egfr"}),
        post("CH-06", s, c, f"{ch}/scatter",
             {"session_id": M, "x": "age", "y": "egfr", "color": "arm", "fit": "loess", "fit_per_group": True,
              "ellipse": True, "marginal": True}),
        post("CH-07", s, c, f"{ch}/scatter", {"session_id": M, "x": "age", "y": "egfr", "bin2d": True}),
        post("CH-08", s, c, f"{ch}/bar", {"session_id": M, "x": "stage"}),
        post("CH-09", s, c, f"{ch}/bar", {"session_id": M, "x": "stage", "color": "arm", "y_mode": "percentage"}),
        post("CH-10", s, c, f"{ch}/bar", {"session_id": M, "x": "stage", "y": "qol", "y_mode": "mean", "error": "ci"}, error_ok=True),
        post("CH-11", s, c, f"{ch}/pie", {"session_id": M, "category": "smoke"}),
        post("CH-12", s, c, f"{ch}/ecdf", {"session_id": M, "x": "crp", "group": "arm"}),
        post("CH-13", s, c, f"{ch}/errorplot", {"session_id": M, "y": "qol", "group": "stage"}),
        post("CH-14", s, c, f"{ch}/lineplot", {"session_id": "@long", "x": "month", "y": "sbp", "group": "arm"}),
        post("CH-15", s, c, f"{ch}/ridgeplot", {"session_id": M, "x": "qol", "group": "stage"}),
        post("CH-16", s, c, f"{ch}/splom", {"session_id": M, "variables": ["age", "bmi", "egfr"], "color": "arm"}),
        post("CH-17", s, c, f"{ch}/stackplot", {"session_id": M, "x": "stage", "fill": "grade", "normalize": True}),
        post("CH-18", s, c, f"{ch}/balloon", {"session_id": M, "row": "stage", "col": "grade"}),
        post("CH-19", s, c, f"{ch}/waffle", {"session_id": M, "category": "stage"}),
        post("CH-20", s, c, f"{ch}/waterfall", {"session_id": M, "y": "qol", "group": "arm"}),
        post("CH-21", s, c, f"{ch}/sankey", {"session_id": M, "stages": ["stage", "grade", "arm"]}),
        post("CH-22", s, c, f"{ch}/sets", {"session_id": M, "columns": ["diabetes", "event_binary", "rater1"]}),
        post("CH-23", s, c, f"{ch}/slopeplot", {"session_id": M, "before": "sbp_base", "after": "sbp_m6", "group": "arm"}),
        post("CH-24", s, c, f"{ch}/dumbbell",
             {"session_id": M, "category": "pid", "start": "sbp_base", "end": "sbp_m6", "group": "arm"}),
        post("CH-25", s, c, f"{ch}/paired_box",
             {"session_id": "@long2", "y": "sbp", "group": "visit", "pair_id": "pid"}),
        post("CH-26", s, c, f"{ch}/compare_means", {"session_id": M, "y": "qol", "group": "stage"}),
        post("CH-27", s, c, f"{ch}/summary_stats", {"session_id": M, "y": "qol", "group": "stage"}),
        post("CH-28", s, c, f"{ch}/facet",
             {"session_id": M, "kind": "boxplot", "x": "qol", "facet": "stage"}),
        post("CH-29", s, c, f"{ch}/facet",
             {"session_id": M, "kind": "scatter", "x": "age", "y": "egfr", "facet": "arm", "scales": "free"}),
        post("CH-30", s, c, f"{ch}/render", {"figure": FIGURE, "format": "png"}, binary=True),
        post("CH-31", s, c, f"{ch}/render", {"figure": FIGURE, "format": "svg"}, binary=True),
    ]


def composites() -> list[Case]:
    s = "Visual"
    ch = "/api/charts"
    return [
        post("VIS-01", s, "subgroup bar", f"{ch}/subgroup_bar",
             {"session_id": M, "y_col": "qol", "subgroup_col": "stage", "xaxis_col": "arm"}),
        post("VIS-02", s, "subgroup bar", f"{ch}/subgroup_bar",
             {"session_id": M, "y_col": "event_binary", "subgroup_col": "sex", "xaxis_col": "arm",
              "y_mode": "percentage", "target_value": "1"}),
        post("VIS-03", s, "score composite", f"{ch}/score_composite",
             {"session_id": M, "group_col": "arm",
              "scores": [{"score_col": "admissions", "label": "Burden", "components": ["diabetes", "event_binary"]},
                         {"score_col": "biomarker", "label": "Marker", "components": ["rater1", "status"]}]}),
        post("VIS-04", s, "km composite", f"{ch}/km_composite",
             {"session_id": M, "group_col": "arm",
              "endpoints": [{"duration_col": "time", "event_col": "status", "label": "Primary"}],
              "risk_times": [0, 12, 24, 36]}),
        post("VIS-05", s, "forest builder", f"{ch}/forest", {"rows": FOREST_ROWS}),
        post("VIS-06", s, "forest builder", f"{ch}/forest", {"rows": FOREST_ROWS, "do_meta": True, "meta_method": "REML"}),
    ]


def all_cases() -> list[Case]:
    return [*basic(), *composites()]
