"""Case model and executor for the 100 x 30 regimen.

A case is one HTTP call against the in-process app plus what a healthy answer
looks like. Session ids are written as "@main", "@scratch", "@long" and so on
and substituted at run time, so the case tables stay declarative.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

Check = Callable[[Any], "str | None"]

PASS, WARN, REJECTED, CRASH = "PASS", "WARN", "REJECTED", "CRASH"
DETAIL_LIMIT = 300


@dataclass(frozen=True)
class Case:
    id: str
    section: str
    sub: str
    method: str
    path: str
    body: Any = None
    params: Mapping[str, Any] | None = None
    files: Mapping[str, Any] | None = None
    form: Mapping[str, Any] | None = None
    expect: tuple[int, ...] = (200,)
    need: tuple[str, ...] = ()
    check: Check | None = None
    binary: bool = False
    error_ok: bool = False
    empty_ok: bool = False
    headers: Mapping[str, str] | None = None
    note: str = ""


@dataclass(frozen=True)
class Result:
    id: str
    section: str
    sub: str
    method: str
    path: str
    route: str
    status: int
    verdict: str
    detail: str
    keys: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""
    seconds: float = 0.0


def post(id: str, section: str, sub: str, path: str, body: Any = None, **kw: Any) -> Case:
    return Case(id, section, sub, "POST", path, body, **kw)


def get(id: str, section: str, sub: str, path: str, **kw: Any) -> Case:
    return Case(id, section, sub, "GET", path, **kw)


def substitute(value: Any, sessions: Mapping[str, str]) -> Any:
    """Replace "@name" session placeholders anywhere in a payload."""
    if isinstance(value, str):
        out = value
        for name, sid in sessions.items():
            out = out.replace(f"@{name}", sid)
        return out
    if isinstance(value, Mapping):
        return {k: substitute(v, sessions) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [substitute(v, sessions) for v in value]
    return value


def find_key(obj: Any, key: str) -> Any:
    """First non-null value stored under `key` at any depth, else None."""
    if isinstance(obj, Mapping):
        if obj.get(key) is not None:
            return obj[key]
        for v in obj.values():
            hit = find_key(v, key)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = find_key(v, key)
            if hit is not None:
                return hit
    return None


def _is_bad_number(v: Any) -> bool:
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def _generic_problem(body: Any) -> str | None:
    if body is None or body == {} or body == []:
        return "empty response body"
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, str) and err.strip():
            return f"200 with error field: {err[:200]}"
    return None


def route_for(app: Any, method: str, path: str) -> str:
    for r in app.routes:
        if isinstance(r, APIRoute) and method in r.methods and r.path_regex.match(path):
            return r.path
    return ""


def _send(client: TestClient, case: Case, path: str, sessions: Mapping[str, str]) -> Any:
    kwargs: dict[str, Any] = {}
    if case.headers is not None:
        kwargs["headers"] = dict(case.headers)
    if case.params is not None:
        kwargs["params"] = substitute(case.params, sessions)
    if case.files is not None:
        kwargs["files"] = case.files
        if case.form is not None:
            kwargs["data"] = substitute(case.form, sessions)
    elif case.body is not None:
        body = case.body(sessions) if callable(case.body) else case.body
        kwargs["json"] = substitute(body, sessions)
    return client.request(case.method, path, **kwargs)


def _judge(case: Case, resp: Any) -> tuple[str, str, tuple[str, ...]]:
    status = resp.status_code
    if status not in case.expect:
        return (CRASH if status >= 500 else REJECTED), resp.text[:DETAIL_LIMIT], ()
    if case.binary or status != 200:
        size = len(resp.content)
        return (PASS, f"{size} bytes", ()) if size or status != 200 else (WARN, "empty file", ())
    try:
        body = resp.json()
    except ValueError:
        return WARN, "response is not JSON", ()
    keys = tuple(sorted(body.keys())) if isinstance(body, Mapping) else ()
    problem = None if case.error_ok or (case.empty_ok and not body) else _generic_problem(body)
    if problem is None:
        missing = [k for k in case.need if find_key(body, k) is None]
        bad = [k for k in case.need if _is_bad_number(find_key(body, k))]
        if missing:
            problem = f"missing or null: {', '.join(missing)}"
        elif bad:
            problem = f"non-finite: {', '.join(bad)}"
    if problem is None and case.check is not None:
        problem = case.check(body)
    return (WARN, problem, keys) if problem else (PASS, "", keys)


def run_case_raw(client: TestClient, app: Any, case: Case, sessions: Mapping[str, str]) -> tuple[Result, Any]:
    """Run one case; also hand back the response so a flow can chain on it."""
    path = substitute(case.path, sessions)
    route = route_for(app, case.method, path)
    resp = None
    started = time.perf_counter()
    try:
        resp = _send(client, case, path, sessions)
        status = resp.status_code
        verdict, detail, keys = _judge(case, resp)
    except Exception as exc:  # the regimen must outlive one broken endpoint
        status, verdict, detail, keys = 0, CRASH, f"{type(exc).__name__}: {exc}"[:DETAIL_LIMIT], ()
    result = Result(case.id, case.section, case.sub, case.method, case.path, route,
                    status, verdict, detail, keys, case.note, round(time.perf_counter() - started, 2))
    return result, resp


def run_case(client: TestClient, app: Any, case: Case, sessions: Mapping[str, str]) -> Result:
    return run_case_raw(client, app, case, sessions)[0]
