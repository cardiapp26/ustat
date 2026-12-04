"""Fragments every generated sentence is built out of.

Moved verbatim from `services/text_generators.py`, which re-exports them. They
are shared across analyses -- an effect size renders the same way in a t-test
paragraph and an ANOVA one -- so they sit beside the generators rather than
inside any single family's module.
"""
from __future__ import annotations

import re

from .numbers import format_p

_R_PLAIN_IDENT_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9._]*|\.(?:[A-Za-z._][A-Za-z0-9._]*)?)$")
_R_RESERVED_WORDS = frozenset({
    "if", "else", "repeat", "while", "function", "for", "in", "next", "break",
    "TRUE", "FALSE", "NULL", "Inf", "NaN", "NA",
    "NA_integer_", "NA_real_", "NA_complex_", "NA_character_",
})


def r_ident(name: str) -> str:
    """Format a column name as a valid R identifier.

    Plain ASCII identifiers stay bare so existing R snippets are unchanged;
    names with spaces, punctuation, leading digits, non-ASCII letters or
    reserved words are wrapped in backticks so R's parser accepts them.
    """
    s = str(name)
    if _R_PLAIN_IDENT_RE.match(s) and s not in _R_RESERVED_WORDS:
        return s
    escaped = s.replace("\\", "\\\\").replace("`", "\\`")
    return f"`{escaped}`"


def _p_str(p: float) -> str:
    return format_p(p)


def _es_str(es: dict) -> str:
    """Format effect size dict as inline text."""
    name = es.get("name", "").replace("_", " ")
    val = es.get("value", 0)
    mag = es.get("magnitude", "")
    ci_lo = es.get("ci_low")
    ci_hi = es.get("ci_high")
    s = f"{name} = {val:.3f}"
    if ci_lo is not None and ci_hi is not None:
        s += f" (95% CI: {ci_lo:.3f}–{ci_hi:.3f})"
    if mag:
        s += f" [{mag}]"
    return s


def _df_str(df) -> str:
    """Whole df prints bare; a Welch–Satterthwaite df keeps 2 decimals."""
    if not isinstance(df, (int, float)):
        return str(df)
    f = float(df)
    if f != f:  # NaN
        return ""
    return str(int(f)) if float(f).is_integer() else f"{f:.2f}"


__all__ = ["_df_str", "_es_str", "_p_str", "r_ident"]
