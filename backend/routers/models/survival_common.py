"""Helpers shared by the Kaplan-Meier, Cox and RCS endpoints."""
from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import HTTPException


from services import store
from services.survival_validation import validate_survival_inputs


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_float(v) -> Optional[float]:
    """Return float or None for inf/nan values that aren't JSON-serializable."""
    try:
        f = float(v)
        if np.isfinite(f):
            return f
        return None
    except (TypeError, ValueError):
        return None


def _round_sig(v, digits: int = 4) -> float:
    """Round to `digits` significant figures, so 0.00679 does not become 0.01."""
    f = float(v)
    if f == 0 or not np.isfinite(f):
        return f
    return round(f, digits - 1 - int(np.floor(np.log10(abs(f)))))


def _clean(arr):
    return [_safe_float(v) for v in arr]


def _declared_categorical(session_id: str, cols: List[str]) -> frozenset:
    """Columns the user declared categorical: kind override or value labels."""
    meta = store.get_metadata(session_id) or {}
    kinds = store.get_kind_overrides(session_id) or {}
    return frozenset(
        c for c in cols
        if kinds.get(c) == "categorical" or bool((meta.get(c, {}) or {}).get("value_labels"))
    )


def _get_df(session_id: str) -> pd.DataFrame:
    df = store.get_filtered(session_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return df.reset_index(drop=True)


def _drop_invalid_survival_rows(df: pd.DataFrame, duration_col: str, event_col: str):
    res = validate_survival_inputs(df, duration_col, event_col, mode="drop_with_warning")
    return res.df, res.warnings, res.n_excluded


def _add_survival_warnings(result: dict, warnings: list[str], n_invalid: int) -> dict:
    if warnings:
        result["warnings"] = [*result.get("warnings", []), *warnings]
    if n_invalid:
        result["n_invalid_survival"] = int(n_invalid)
    return result


def _compute_vif(X: pd.DataFrame) -> dict:
    """Delegates to the one correct implementation.

    This file used to carry its own copy, which dropped the intercept before
    calling statsmodels and therefore reported inflated VIFs — four routers
    each held the same copy of the same mistake, while /api/diagnostics
    computed it correctly, so the same quantity had two answers depending on
    which screen you were on.
    """
    from services.regression import compute_vif

    return compute_vif(X)
