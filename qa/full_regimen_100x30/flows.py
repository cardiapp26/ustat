"""Round trips: calls whose input is another call's output.

Each flow returns the Results of its steps. A step that cannot run because
the one before it failed is reported as WARN "skipped", never silently dropped.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from fastapi.testclient import TestClient

from harness import PASS, WARN, Case, Result, find_key, get, post, run_case_raw

M = "@main"
X = "@scratch"
Runner = Callable[[Case], "tuple[Result, Any]"]


def _skipped(case: Case, why: str) -> Result:
    return Result(case.id, case.section, case.sub, case.method, case.path, case.path, 0, WARN, f"skipped: {why}")


def _json(resp: Any) -> Any:
    try:
        return resp.json() if resp is not None else None
    except ValueError:
        return None


def _session_roundtrip(run: Runner) -> list[Result]:
    saved, resp = run(get("FLOW-01", "Output", "session file", f"/api/sessions/{M}/save_session", binary=True))
    load = post("FLOW-02", "Output", "session file", "/api/sessions/load_session", need=("session_id",))
    if saved.verdict != PASS:
        return [saved, _skipped(load, "save_session failed")]
    files = {"file": ("session.ustat", resp.content, "application/octet-stream")}
    return [saved, run(Case(**{**load.__dict__, "files": files}))[0]]


def _project_roundtrip(run: Runner) -> list[Result]:
    saved, resp = run(get("FLOW-03", "Output", "project", f"/api/project/{M}/save", binary=True))
    load = post("FLOW-04", "Output", "project", "/api/project/load", need=("session_id",))
    if saved.verdict != PASS:
        return [saved, _skipped(load, "project save failed")]
    files = {"file": ("project.ustat", resp.content, "application/octet-stream")}
    return [saved, run(Case(**{**load.__dict__, "files": files}))[0]]


def _logistic_probabilities(run: Runner) -> list[Result]:
    fit, resp = run(post("FLOW-05", "Models", "regression", "/api/models/logistic",
                         {"session_id": X, "outcome": "event_binary", "predictors": ["age", "stage"]},
                         headers={"X-Ustat-Save-Probabilities": "true"}))
    token = find_key(_json(resp), "token")
    save = post("FLOW-06", "Models", "regression", "/api/models/logistic/save_probabilities",
                {"session_id": X, "fit_token": token})
    return [fit, run(save)[0] if token else _skipped(save, "logistic response carries no fit_token")]


def _table1_publication(run: Runner) -> list[Result]:
    t1, resp = run(post("FLOW-07", "Table 1", "publication", "/api/stats/table1",
                        {"session_id": M, "group_column": "arm", "variables": ["age", "sex", "crp"]}))
    fmt_case = post("FLOW-08", "Table 1", "publication", "/api/pub_tables/format", {"table1_result": _json(resp)})
    exp_case = post("FLOW-09", "Table 1", "publication", "/api/pub_tables/export", binary=True)
    if t1.verdict != PASS:
        return [t1, _skipped(fmt_case, "table1 failed"), _skipped(exp_case, "table1 failed")]
    fmt, fresp = run(fmt_case)
    if fmt.verdict != PASS:
        return [t1, fmt, _skipped(exp_case, "format failed")]
    body = {"formatted_table": _json(fresp), "format": "xlsx"}
    return [t1, fmt, run(Case(**{**exp_case.__dict__, "body": body}))[0]]


def _mice_transfer(run: Runner) -> list[Result]:
    prev, resp = run(post("FLOW-10", "Missing", "mice", "/api/survival_advanced/mice_preview",
                          {"session_id": X, "columns": ["biomarker2", "sbp_m6"]}))
    rows = find_key(_json(resp), "preview_rows") or find_key(_json(resp), "rows")
    transfer = post("FLOW-11", "Missing", "mice", "/api/survival_advanced/mice_transfer",
                    {"session_id": X, "preview_rows": rows})
    return [prev, run(transfer)[0] if rows else _skipped(transfer, "preview returned no rows to transfer")]


def _external_impute_transfer(run: Runner) -> list[Result]:
    from fixtures import DATASET
    files = {"file": ("reference.csv", DATASET.read_bytes(), "text/csv")}
    prev, resp = run(post("FLOW-15", "Missing", "external impute", "/api/missing_data/external_impute_preview",
                          files=files, form={"session_id": X, "target": "hdl", "predictors": "age,bmi"}))
    rows = find_key(_json(resp), "preview_rows")
    keep = [{"row_index": r["row_index"], "imputed_value": r["imputed_value"]} for r in rows or []
            if isinstance(r, dict) and "row_index" in r and "imputed_value" in r]
    transfer = post("FLOW-16", "Missing", "external impute", "/api/missing_data/external_impute_transfer",
                    {"session_id": X, "target": "hdl", "preview_rows": keep})
    return [prev, run(transfer)[0] if keep else _skipped(transfer, "preview returned no transferable rows")]


def _export_sav(run: Runner) -> list[Result]:
    frame, resp = run(get("FLOW-12", "Output", "export data", f"/api/sessions/{M}/frame",
                          params={"columns": "pid,age,arm"}))
    data = (_json(resp) or {}).get("data")
    rows = None
    if isinstance(data, dict) and data:
        rows = [dict(zip(data, values)) for values in zip(*data.values())]
    sav = post("FLOW-13", "Output", "export data", "/api/sessions/export_sav",
               {"filename": "snap", "data": rows}, binary=True)
    return [frame, run(sav)[0] if isinstance(rows, list) and rows else _skipped(sav, "frame returned no row list")]


def _article_parser(run: Runner) -> list[Result]:
    files = {"file": ("note.txt", b"Mean age was 62 (SD 10). HR 0.47 (95% CI 0.27-0.82).", "text/plain")}
    return [run(post("FLOW-14", "System", "article parser", "/api/article_parser/parse", files=files,
                     expect=(200, 400, 415, 422), note="a text file must be parsed or refused cleanly"))[0]]


FLOWS = (_session_roundtrip, _project_roundtrip, _logistic_probabilities, _table1_publication,
         _mice_transfer, _external_impute_transfer, _export_sav, _article_parser)


def run_all(client: TestClient, app: Any, sessions: Mapping[str, str]) -> list[Result]:
    def run(case: Case) -> tuple[Result, Any]:
        return run_case_raw(client, app, case, sessions)

    results: list[Result] = []
    for flow in FLOWS:
        results.extend(flow(run))
    return results
