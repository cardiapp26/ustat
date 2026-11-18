"""Cox hazard-ratio tables: uni / multivariable and model-specification forests."""
from __future__ import annotations

import asyncio
from typing import List, Optional, Tuple
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger

from lifelines import CoxPHFitter

from services import store
from services.stat_utils import sorted_groups

from .survival_common import (
    _add_survival_warnings,
    _drop_invalid_survival_rows,
    _get_df,
    _safe_float,
)

router = APIRouter()


# ── Unadjusted vs Adjusted Cox forest (paired univariable + multivariable) ─────

class CoxUniMultiRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    predictors: List[str]
    # Optional per-predictor reference level (value code as string) for
    # categorical predictors. Default = lowest value code.
    references: Optional[dict] = None
    # Optional subset of `predictors` fitted together as the "parsimonious"
    # multivariable model (publication Table 3 middle column). When omitted,
    # only the univariable and fully-adjusted columns are produced.
    parsimonious: Optional[List[str]] = None


def _encode_cox_predictor(series: pd.Series, name: str, force_categorical: bool = False,
                          reference: Optional[str] = None) -> Tuple[pd.DataFrame, list]:
    """Encode one predictor for Cox: numeric → single column; categorical →
    indicator columns vs the first (reference) level. Returns (design, terms)
    where each term carries display metadata for the forest row.

    force_categorical: treat as multi-level categorical even if the dtype is
    numeric (set when the column has value labels or a categorical kind
    override, e.g. LDL groups coded 1/2/3). Binary numeric columns (≤2 levels,
    e.g. sex/diabetes) stay a single HR term regardless.
    """
    numeric = pd.api.types.is_numeric_dtype(series)
    if not numeric:
        coerced = pd.to_numeric(series, errors="coerce")
        if not force_categorical and coerced.notna().mean() >= 0.8 and coerced.dropna().nunique() > 2:
            series = coerced
            numeric = True

    treat_cat = (not numeric) or (force_categorical and series.dropna().nunique() > 2)

    if numeric and not treat_cat:
        col = pd.to_numeric(series, errors="coerce").astype(float)
        design = pd.DataFrame({name: col})
        return design, [{
            "term": name, "predictor": name, "kind": "numeric",
            "category": None, "reference": None,
        }]

    def _lvl(v) -> str:
        # Normalise integer-valued codes so "1.0" matches value-label key "1".
        try:
            f = float(v)
            if f.is_integer():
                return str(int(f))
        except (TypeError, ValueError):
            pass
        return str(v)

    levels = [_lvl(v) for v in sorted_groups(series)]
    if len(levels) < 2:
        return pd.DataFrame(index=series.index), []
    ref = _lvl(reference) if reference is not None and _lvl(reference) in levels else levels[0]
    contrasts = [lvl for lvl in levels if lvl != ref]
    s = series.map(_lvl)
    design = pd.DataFrame(index=series.index)
    terms = []
    for lvl in contrasts:
        term = f"{name}={lvl}"
        # A missing value is no level at all, not the reference level.
        design[term] = (s == lvl).astype(float).where(series.notna())
        terms.append({
            "term": term, "predictor": name, "kind": "category",
            "category": lvl, "reference": ref,
        })
    return design, terms


def _cox_term_stats(cph: "CoxPHFitter", term: str) -> Optional[dict]:
    try:
        row = cph.summary.loc[term]
    except (KeyError, Exception):
        return None
    return {
        "hr": _safe_float(row["exp(coef)"]),
        "hr_ci_low": _safe_float(row["exp(coef) lower 95%"]),
        "hr_ci_high": _safe_float(row["exp(coef) upper 95%"]),
        "p": _safe_float(row["p"]),
    }


@router.post("/survival/cox_uni_multi")
async def cox_uni_multi(req: CoxUniMultiRequest):
    """Paired unadjusted (univariable) vs adjusted (multivariable) Cox HRs —
    one row per model term, for the publication 'Figure 4' forest plot."""
    df_full = _get_df(req.session_id).copy()
    df_full[req.duration_col] = pd.to_numeric(df_full[req.duration_col], errors="coerce")
    df_full[req.event_col] = pd.to_numeric(df_full[req.event_col], errors="coerce")

    df_full, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df_full, req.duration_col, req.event_col)
    ev = sorted(df_full[req.event_col].dropna().unique())
    if set(ev) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"Event column must be binary 0/1. Found: {ev[:10]}")

    # Columns with value labels or a categorical kind override are treated as
    # multi-level categoricals (e.g. LDL groups 1/2/3 → contrast rows), even
    # when stored as integer codes. Binary columns stay a single HR term.
    meta = store.get_metadata(req.session_id) or {}
    kinds = store.get_kind_overrides(req.session_id) or {}

    # Encode every predictor once; reuse the design for both passes.
    encoded: dict[str, pd.DataFrame] = {}
    all_terms: list[dict] = []
    for p in req.predictors:
        if p not in df_full.columns:
            raise HTTPException(status_code=422, detail=f"Predictor '{p}' not in dataset.")
        force_cat = bool((meta.get(p, {}) or {}).get("value_labels")) or kinds.get(p) == "categorical"
        ref = (req.references or {}).get(p)
        design, terms = _encode_cox_predictor(df_full[p], p, force_categorical=force_cat, reference=ref)
        if not terms:
            continue
        encoded[p] = design
        all_terms.extend(terms)

    if not all_terms:
        raise HTTPException(status_code=400, detail="No usable predictors after encoding.")

    base = df_full[[req.duration_col, req.event_col]]

    # ── Univariable pass: one Cox per predictor ──
    uni_stats: dict[str, dict] = {}
    for p, design in encoded.items():
        fit_df = pd.concat([base, design], axis=1).dropna()
        if len(fit_df) < 10:
            continue
        cph = CoxPHFitter()
        try:
            await asyncio.to_thread(cph.fit, fit_df, duration_col=req.duration_col, event_col=req.event_col)
        except Exception:
            logger.exception("Univariable Cox failed for %s", p)
            continue
        for t in [t for t in all_terms if t["predictor"] == p]:
            st = _cox_term_stats(cph, t["term"])
            if st:
                uni_stats[t["term"]] = st

    # ── Multivariable pass: all predictors together ──
    full_design = pd.concat([encoded[p] for p in encoded], axis=1)
    fit_full = pd.concat([base, full_design], axis=1).dropna()
    adj_stats: dict[str, dict] = {}
    n_used = 0
    n_events = 0
    if len(fit_full) >= 10:
        cph_full = CoxPHFitter()
        try:
            await asyncio.to_thread(cph_full.fit, fit_full, duration_col=req.duration_col, event_col=req.event_col)
            n_used = len(fit_full)
            n_events = int(fit_full[req.event_col].sum())
            for t in all_terms:
                st = _cox_term_stats(cph_full, t["term"])
                if st:
                    adj_stats[t["term"]] = st
        except Exception:
            logger.exception("Multivariable Cox failed")

    # ── Parsimonious pass: a user-chosen subset fitted together ──
    # Only the selected predictors enter this model; every other predictor's
    # parsimonious cell stays empty (null) so the table renders a blank, not a
    # borrowed estimate. Mirrors the fully-adjusted pass on a smaller design.
    pars_set = [p for p in (req.parsimonious or []) if p in encoded]
    pars_stats: dict[str, dict] = {}
    n_pars = 0
    n_events_pars = 0
    if pars_set:
        pars_design = pd.concat([encoded[p] for p in pars_set], axis=1)
        fit_pars = pd.concat([base, pars_design], axis=1).dropna()
        if len(fit_pars) >= 10:
            cph_pars = CoxPHFitter()
            try:
                await asyncio.to_thread(cph_pars.fit, fit_pars, duration_col=req.duration_col, event_col=req.event_col)
                n_pars = len(fit_pars)
                n_events_pars = int(fit_pars[req.event_col].sum())
                for t in all_terms:
                    if t["predictor"] in pars_set:
                        st = _cox_term_stats(cph_pars, t["term"])
                        if st:
                            pars_stats[t["term"]] = st
            except Exception:
                logger.exception("Parsimonious Cox failed")

    rows = []
    for t in all_terms:
        rows.append({
            **t,
            "unadjusted": uni_stats.get(t["term"]),
            "parsimonious": pars_stats.get(t["term"]),
            "adjusted": adj_stats.get(t["term"]),
        })

    return _add_survival_warnings({
        "duration_col": req.duration_col,
        "event_col": req.event_col,
        "n": n_used,
        "n_events": n_events,
        "n_pars": n_pars,
        "n_events_pars": n_events_pars,
        "rows": rows,
    }, survival_warnings, n_invalid_survival)


# ── Multiple model-specification forest (one exposure across adjustment sets) ───

class _ModelSpec(BaseModel):
    label: str
    covariates: List[str] = []


class CoxModelSpecsRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    exposure: str                          # the predictor of interest (HR tracked)
    exposure_reference: Optional[str] = None
    specs: List[_ModelSpec]                # named adjustment sets
    include_unadjusted: bool = True


@router.post("/survival/cox_model_specs")
async def cox_model_specs(req: CoxModelSpecsRequest):
    """One exposure's adjusted HR across several model specifications.

    Backs the 'sensitivity analyses' forest: the same exposure (e.g. LDL<100)
    fitted under different adjustment sets (parsimonious / alternative / full),
    each row = the exposure's HR (95% CI, p) in that model.
    """
    df_full = _get_df(req.session_id).copy()
    df_full[req.duration_col] = pd.to_numeric(df_full[req.duration_col], errors="coerce")
    df_full[req.event_col] = pd.to_numeric(df_full[req.event_col], errors="coerce")

    df_full, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df_full, req.duration_col, req.event_col)
    ev = sorted(df_full[req.event_col].dropna().unique())
    if set(ev) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"Event column must be binary 0/1. Found: {ev[:10]}")
    if req.exposure not in df_full.columns:
        raise HTTPException(status_code=422, detail=f"Exposure '{req.exposure}' not in dataset.")

    meta = store.get_metadata(req.session_id) or {}
    kinds = store.get_kind_overrides(req.session_id) or {}

    def _force_cat(col: str) -> bool:
        return bool((meta.get(col, {}) or {}).get("value_labels")) or kinds.get(col) == "categorical"

    exp_design, exp_terms = _encode_cox_predictor(
        df_full[req.exposure], req.exposure,
        force_categorical=_force_cat(req.exposure), reference=req.exposure_reference)
    if not exp_terms:
        raise HTTPException(status_code=400, detail=f"Exposure '{req.exposure}' could not be encoded (needs ≥2 levels).")

    base = df_full[[req.duration_col, req.event_col]]

    specs = list(req.specs)
    if req.include_unadjusted:
        specs = [_ModelSpec(label="Unadjusted", covariates=[])] + specs

    out_specs = []
    for spec in specs:
        cov_designs = []
        for c in spec.covariates:
            if c == req.exposure or c not in df_full.columns:
                continue
            d, _ = _encode_cox_predictor(df_full[c], c, force_categorical=_force_cat(c))
            if d.shape[1]:
                cov_designs.append(d)
        design = pd.concat([exp_design, *cov_designs], axis=1)
        fit_df = pd.concat([base, design], axis=1).dropna()
        spec_terms = []
        n_used = 0
        n_events = 0
        if len(fit_df) >= 10:
            cph = CoxPHFitter()
            try:
                await asyncio.to_thread(cph.fit, fit_df, duration_col=req.duration_col, event_col=req.event_col)
                n_used = len(fit_df)
                n_events = int(fit_df[req.event_col].sum())
                for t in exp_terms:
                    st = _cox_term_stats(cph, t["term"])
                    spec_terms.append({**t, **(st or {"hr": None, "hr_ci_low": None, "hr_ci_high": None, "p": None})})
            except Exception:
                logger.exception("Cox model-spec fit failed for %s", spec.label)
        out_specs.append({
            "label": spec.label,
            "covariates": list(spec.covariates),
            "n": n_used,
            "n_events": n_events,
            "terms": spec_terms,
        })

    return _add_survival_warnings({
        "duration_col": req.duration_col,
        "event_col": req.event_col,
        "exposure": req.exposure,
        "exposure_terms": exp_terms,
        "specs": out_specs,
    }, survival_warnings, n_invalid_survival)
