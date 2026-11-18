"""Static gap audit: what exists, what is wired, what is tested.

Four independent questions, each answered by reading files, not by running
anything:
  1. Which backend routes does the regimen never call?
  2. Which backend routes does no frontend source reference (no UI path)?
  3. Which frontend "/api/..." references match no backend route (dead calls)?
  4. Which routes do no backend test mention, and which panels have no test file?
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from fastapi.routing import APIRoute

REPO = Path(__file__).resolve().parents[2]
FRONT_SRC = REPO / "frontend" / "src"
BACK_TESTS = REPO / "backend" / "tests"
COMPONENTS = FRONT_SRC / "components"

API_LITERAL = re.compile(r"/api/[A-Za-z0-9_\-./${}]*")
TEMPLATE_VAR = re.compile(r"\$\{[^}]*\}|\{[^}]*\}")
# Routes the browser never calls on purpose (crawlers, monitors, static pages).
NON_UI_ROUTES = {"/.well-known/security.txt", "/privacy", "/security", "/terms", "/api/health"}


def _normalise(path: str) -> str:
    """Collapse every path variable to "{}" and drop query strings and trailing slashes."""
    path = path.split("?")[0]
    path = TEMPLATE_VAR.sub("{}", path)
    return path.rstrip("/.") or "/"


def backend_routes(app: Any) -> list[tuple[str, str]]:
    return sorted((m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods)


def _source_files(root: Path, tests: bool) -> Iterable[Path]:
    for p in root.rglob("*.ts*"):
        is_test = ".test." in p.name or "/test/" in p.as_posix()
        if is_test == tests:
            yield p


def frontend_references() -> dict[str, set[str]]:
    """Normalised "/api/..." literal -> the source files that contain it."""
    refs: dict[str, set[str]] = {}
    for p in _source_files(FRONT_SRC, tests=False):
        code = "\n".join(line for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()
                         if not line.lstrip().startswith(("//", "*", "/*")))
        for lit in API_LITERAL.findall(code):
            refs.setdefault(_normalise(lit), set()).add(p.relative_to(FRONT_SRC).as_posix())
    return refs


def _matches(ref: str, route: str) -> bool:
    """A reference matches a route exactly, or as a prefix a variable completes."""
    if ref == route:
        return True
    ref_parts, route_parts = ref.split("/"), route.split("/")
    if len(ref_parts) != len(route_parts):
        return False
    return all(a == b or "{}" in (a, b) for a, b in zip(ref_parts, route_parts))


def _prefix_of_any(ref: str, routes: list[str]) -> bool:
    """`/api/compute/{}/clinical/` + a variable name is still a wired family."""
    return any(r.startswith(ref + "/") for r in routes)


def wiring(app: Any) -> tuple[list[str], list[tuple[str, list[str]]]]:
    routes = sorted({_normalise(p) for _, p in backend_routes(app)})
    refs = frontend_references()
    unwired = [r for r in routes if r not in {_normalise(n) for n in NON_UI_ROUTES}
               and not any(_matches(ref, r) for ref in refs)]
    dead = [(ref, sorted(files)) for ref, files in sorted(refs.items())
            if not any(_matches(ref, r) for r in routes) and not _prefix_of_any(ref, routes)]
    return unwired, dead


def untested_routes(app: Any) -> list[str]:
    """Routes whose path no backend test file mentions."""
    corpus = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in BACK_TESTS.rglob("*.py"))
    missing = []
    for path in sorted({p for _, p in backend_routes(app)}):
        static = [seg for seg in re.split(r"\{[^}]*\}", path) if seg.strip("/")]
        tail = static[-1].rstrip("/") if static else path
        head = static[0] if static else path
        needle = tail if len(static) == 1 else None
        found = (needle in corpus) if needle else bool(
            re.search(re.escape(head) + r"[^\"'\s]*" + re.escape(tail), corpus))
        if not found:
            missing.append(path)
    return missing


def panels_without_tests() -> list[str]:
    tested = {p.name.split(".")[0] for p in _source_files(COMPONENTS, tests=True)}
    panels = sorted(p.stem for p in COMPONENTS.glob("*Panel.tsx"))
    return [p for p in panels if p not in tested]


def unused_api_functions() -> list[str]:
    """Functions `api.ts` exports that no other non-test source uses.

    A route can be "referenced" by the client module and still have no screen:
    the export exists, nothing calls it.
    """
    api_ts = FRONT_SRC / "api.ts"
    names = re.findall(r"^export (?:const|async function|function) (\w+)", api_ts.read_text(encoding="utf-8"), re.M)
    others = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                       for p in _source_files(FRONT_SRC, tests=False) if p != api_ts)
    return [n for n in names if not re.search(rf"\b{re.escape(n)}\b", others)]


def uncalled_routes(app: Any, called: set[str]) -> list[tuple[str, str]]:
    return [(m, p) for m, p in backend_routes(app) if p not in called]
