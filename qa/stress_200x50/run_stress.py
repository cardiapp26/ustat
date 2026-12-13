"""Upload qa/stress_200x50/dataset.csv and hit analyses that see missing cells.

Usage:
    backend/.venv/bin/python qa/stress_200x50/run_stress.py http://127.0.0.1:8010
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8010"
CSV = Path(__file__).with_name("dataset.csv")
TIMEOUT = 120


def _request(method: str, path: str, payload: dict | None = None, files: dict | None = None):
    url = BASE + path
    started = time.perf_counter()
    if files is not None:
        boundary = "----ustatstress"
        body = b""
        for name, (filename, raw, mime) in files.items():
            body += (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode()
            body += raw
            body += b"\r\n"
        body += f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    else:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, method=method)
        if payload is not None:
            req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read()
            elapsed = time.perf_counter() - started
            return resp.status, elapsed, raw[:500]
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        return exc.code, elapsed, exc.read()[:800]
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return 0, elapsed, str(exc).encode()


def main() -> None:
    status, elapsed, body = _upload_full()
    print(f"{'upload':<28} {status:>4}  {elapsed:6.2f}s")
    if status != 200:
        print(body[:400])
        raise SystemExit(1)
    doc = json.loads(body)
    sid = doc["session_id"]
    kinds = {c["name"]: c["kind"] for c in doc["columns"]}
    print(f"session {sid}  rows={doc['rows']} cols={len(doc['columns'])}")
    print("kinds:", ", ".join(f"{k}={v}" for k, v in kinds.items() if k in {
        "unused_assay", "singleton_lab", "constant_flag", "rare_marker", "visit_date", "bmi", "ecog"
    }))
    calls = [
        ("GET", f"/api/stats/{sid}/descriptive", None),
        ("GET", f"/api/stats/{sid}/missing", None),
        ("GET", f"/api/stats/{sid}/column_summary?column=age", None),
        ("GET", f"/api/stats/{sid}/column_summary?column=unused_assay", None),
        ("GET", f"/api/stats/{sid}/column_summary?column=singleton_lab", None),
        ("GET", f"/api/stats/{sid}/column_summary?column=constant_flag", None),
        ("GET", f"/api/stats/{sid}/column_summary?column=rare_marker", None),
        ("GET", f"/api/stats/{sid}/frequency?column=smoke", None),
        ("POST", "/api/missing_data/pattern", {"session_id": sid}),
        ("POST", "/api/missing_data/mcar_test", {"session_id": sid, "columns": [
            "age", "bmi", "ldl", "hdl", "crp", "qol", "albumin", "wbc", "rare_marker", "sbp_m6"
        ]}),
        ("POST", "/api/missing_data/imputation_compare", {
            "session_id": sid,
            "columns": ["age", "ldl", "qol", "albumin", "rare_marker"],
            "strategies": ["mean", "median", "listwise"],
        }),
        ("POST", "/api/stats/table1", {
            "session_id": sid,
            "group_column": "arm",
            "variables": [c["name"] for c in doc["columns"] if c["name"] != "arm"],
        }),
        ("POST", "/api/stats/ttest", {"session_id": sid, "column": "qol", "group_column": "arm"}),
        ("POST", "/api/stats/ttest", {"session_id": sid, "column": "unused_assay", "group_column": "arm"}),
        ("POST", "/api/stats/ttest", {"session_id": sid, "column": "singleton_lab", "group_column": "arm"}),
        ("POST", "/api/stats/ttest", {"session_id": sid, "column": "rare_marker", "group_column": "arm"}),
        ("POST", "/api/stats/ttest", {"session_id": sid, "column": "constant_flag", "group_column": "arm"}),
        ("POST", "/api/stats/chisquare", {"session_id": sid, "row_column": "smoke", "col_column": "arm"}),
        ("POST", "/api/stats/anova", {"session_id": sid, "column": "qol", "group_column": "stage"}),
        ("POST", "/api/stats/correlation_matrix", {
            "session_id": sid,
            "variables": ["age", "bmi", "ldl", "hdl", "crp", "qol", "albumin", "sbp_base", "sbp_m6", "rare_marker", "unused_assay"],
            "method": "pearson",
        }),
        ("POST", "/api/stats/correlation_pair", {
            "session_id": sid, "var1": "age", "var2": "unused_assay",
        }),
        ("POST", "/api/stats/normality", {"session_id": sid, "variables": ["crp", "qol", "rare_marker", "unused_assay", "singleton_lab"]}),
        ("POST", "/api/models/logistic", {
            "session_id": sid, "outcome": "event_binary",
            "predictors": ["arm", "age", "bmi", "stage", "diabetes", "smoke", "albumin", "qol"],
            "imputation": "listwise",
        }),
        ("POST", "/api/models/logistic", {
            "session_id": sid, "outcome": "event_binary",
            "predictors": ["arm", "age", "albumin", "rare_marker", "unused_assay"],
            "imputation": "mice",
        }),
        ("POST", "/api/models/linear", {
            "session_id": sid, "outcome": "qol",
            "predictors": ["arm", "age", "stage", "albumin", "smoke"],
            "imputation": "listwise",
        }),
        ("POST", "/api/models/linear", {
            "session_id": sid, "outcome": "qol",
            "predictors": ["arm", "age", "albumin", "rare_marker"],
            "imputation": "mice",
        }),
        ("POST", "/api/models/survival/cox", {
            "session_id": sid, "duration_col": "time", "event_col": "status",
            "predictors": ["arm", "age", "stage", "diabetes", "albumin", "smoke"],
        }),
        ("POST", "/api/models/survival/km", {
            "session_id": sid, "duration_col": "time", "event_col": "status", "group_col": "arm",
        }),
        ("POST", "/api/models/poisson", {
            "session_id": sid, "outcome": "admissions",
            "predictors": ["arm", "age", "stage"], "exposure_col": "followup_years",
        }),
        ("POST", "/api/factor/factor_pca", {
            "session_id": sid, "items": ["item1", "item2", "item3", "item4", "item5"],
            "imputation": "listwise",
        }),
        ("POST", "/api/reliability/cronbach", {
            "session_id": sid, "items": ["item1", "item2", "item3", "item4", "item5"],
        }),
        ("POST", "/api/survival_advanced/fine_gray", {
            "session_id": sid, "duration_col": "time", "event_col": "cmp_status",
            "event_of_interest": 1, "group_col": "arm",
            "predictors": ["age", "stage", "diabetes"],
        }),
        ("POST", "/api/survival_advanced/rmst", {
            "session_id": sid, "duration_col": "time", "event_col": "status",
            "tau": 24, "group_col": "arm",
        }),
        ("POST", "/api/survival_advanced/mice", {
            "session_id": sid,
            "columns": ["age", "ldl", "qol", "albumin", "sbp_m6", "rare_marker"],
            "n_imputations": 3, "max_iter": 5,
        }),
    ]
    failed = 0
    for method, path, payload in calls:
        label = path.split("/api/")[-1][:40]
        if payload and "imputation" in payload:
            label = f"{label}:{payload['imputation']}"
        if payload and payload.get("column") in {"unused_assay", "singleton_lab", "constant_flag", "rare_marker"}:
            label = f"{label}:{payload['column']}"
        if "column=" in path:
            label = path.split("column=")[-1]
        code, secs, blob = _request(method, path, payload)
        flag = "FAIL" if code >= 500 or code == 0 else ("warn" if code >= 400 else "ok")
        if code >= 500 or code == 0:
            failed += 1
        text = blob.decode("utf-8", "replace").replace("\n", " ")[:220]
        print(f"{flag:<4} {code:>4} {secs:6.2f}s  {label:<42} {text}")
    print(f"server_errors={failed}")


def _upload_full():
    boundary = "----ustatstress"
    raw_csv = CSV.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="stress_200x50.csv"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
    ).encode() + raw_csv + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + "/api/upload/", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.status, time.perf_counter() - started, resp.read()


if __name__ == "__main__":
    main()
