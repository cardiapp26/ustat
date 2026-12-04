"""Cox proportional hazards: main model, time-horizon windows and time-varying covariates."""
from __future__ import annotations

import asyncio
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger
from scipy.stats import chi2

from lifelines import CoxPHFitter

from services import store
from services.impute import apply_imputation
from services.assumptions import (
    check_cox_assumptions_from_ph_test,
    add_assumption_warnings_to_result,
)
from services.cox_encoding import encode_design
from services.missing_data import (
    mice_multiple,
    pool_rubin_terms,
    missing_pattern_summary,
    add_missing_data_diagnostics,
)

from .survival_common import (
    _add_survival_warnings,
    _compute_vif,
    _drop_invalid_survival_rows,
    _get_df,
    _safe_float,
)

router = APIRouter()


# ── Cox Proportional Hazards ───────────────────────────────────────────────────

class CoxRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    predictors: List[str]
    imputation: Optional[str] = "listwise"
    interactions: Optional[List[List[str]]] = None


def _cox_fit_frame(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    predictors: List[str],
    interactions: Optional[List[List[str]]],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Complete-case Cox frame: (duration + event + design, design, interaction columns)."""
    design = encode_design(df, predictors)
    enc = design.frame.copy()
    interaction_cols: List[str] = []
    for pair in interactions or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise HTTPException(status_code=422, detail=f"Each interaction must be a [colA, colB] pair. Got: {pair}")
        a_members = design.columns_of(pair[0])
        b_members = design.columns_of(pair[1])
        if not a_members or not b_members:
            raise HTTPException(status_code=422, detail=f"Interaction '{pair[0]} × {pair[1]}': one or both columns are not in the predictor list.")
        for a in a_members:
            for b in b_members:
                new_col = f"{a}:{b}"
                enc[new_col] = enc[a] * enc[b]
                interaction_cols.append(new_col)
    fit_df = pd.concat([df[[duration_col, event_col]], enc], axis=1).dropna()
    return fit_df, enc.loc[fit_df.index], interaction_cols


async def _fit_cox_per_imputation(imputed_dfs: list, req: "CoxRequest") -> Tuple[List[dict], Optional[tuple]]:
    """Fit the request's Cox model on every imputed dataset.

    Returns ({term: (log HR, SE)} per dataset that fitted, validation result
    of the first dataset). Each dataset goes through the same encoding as the
    reported model, so text predictors and interactions are pooled as well.
    """
    per_imputation: List[dict] = []
    first_validation: Optional[tuple] = None
    for df_imp in imputed_dfs:
        validation = _drop_invalid_survival_rows(df_imp, req.duration_col, req.event_col)
        if first_validation is None:
            first_validation = validation
        try:
            imp_fit, _, _ = _cox_fit_frame(validation[0], req.duration_col, req.event_col, req.predictors, req.interactions)
            cph_imp = CoxPHFitter()
            await asyncio.to_thread(cph_imp.fit, imp_fit, duration_col=req.duration_col, event_col=req.event_col)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Cox fit failed for one imputed dataset")
            continue
        per_imputation.append({
            str(name): (float(cph_imp.params_[name]), float(cph_imp.standard_errors_[name]))
            for name in cph_imp.params_.index
        })
    return per_imputation, first_validation


def _cox_summary_rows(cph: CoxPHFitter, vifs: dict) -> List[dict]:
    rows = []
    for _, row in cph.summary.reset_index().iterrows():
        name = str(row["covariate"])
        rows.append({
            "variable": name,
            "log_hr": _safe_float(row["coef"]),
            "hr": _safe_float(row["exp(coef)"]),
            "se": _safe_float(row["se(coef)"]),
            "z": _safe_float(row["z"]),
            "p": _safe_float(row["p"]),
            "hr_ci_low": _safe_float(row["exp(coef) lower 95%"]),
            "hr_ci_high": _safe_float(row["exp(coef) upper 95%"]),
            "vif": vifs.get(name),
        })
    return rows


def _pooled_cox_row(name: str, pooled: dict, vifs: dict) -> dict:
    """One coefficient row from Rubin-pooled log HR; same keys as the unpooled rows."""
    return {
        "variable": name,
        "log_hr": _safe_float(pooled["coef"]),
        "hr": _safe_float(np.exp(pooled["coef"])),
        "se": _safe_float(pooled["se"]),
        "z": _safe_float(pooled["t"]),
        "p": _safe_float(pooled["p"]),
        "hr_ci_low": _safe_float(np.exp(pooled["ci_low"])),
        "hr_ci_high": _safe_float(np.exp(pooled["ci_high"])),
        "vif": vifs.get(name),
        "df": pooled["df"],
        "fmi": pooled["fmi"],
    }


def _ph_global_test(cph: CoxPHFitter, scaled_resids: pd.DataFrame) -> Tuple[Optional[float], Optional[int], Optional[float]]:
    """Grambsch-Therneau global test of proportional hazards: (chi2, df, p).

    The joint quadratic form over all coefficients, on the rank time scale
    the per-term tests use. Adding the per-term chi-squares instead is right
    only for uncorrelated terms.
    """
    from lifelines.statistics import TimeTransformers

    events = cph.event_observed.astype(bool)
    n_deaths = float(events.sum())
    times = TimeTransformers().get("rank")(cph.durations, cph.event_observed, cph.weights)[events.values]
    centred = np.asarray(times - times.mean(), dtype=float)
    spread = float((centred ** 2).sum())
    n_terms = scaled_resids.shape[1]
    if n_deaths == 0 or spread == 0 or n_terms == 0:
        return None, None, None
    score = (centred[:, None] * scaled_resids.values).sum(axis=0)
    stat = float(score @ np.linalg.solve(cph.variance_matrix_.values, score) / (n_deaths * spread))
    return stat, n_terms, float(chi2.sf(stat, n_terms))


@router.post("/survival/cox")
async def cox_regression(req: CoxRequest):
    df_full = _get_df(req.session_id)
    n_total = len(df_full)

    cox_cols = [req.duration_col, req.event_col] + req.predictors
    missing_cols = [c for c in cox_cols if c not in df_full.columns]
    if missing_cols:
        raise HTTPException(status_code=422, detail=f"Columns not found: {missing_cols}")

    df_full = df_full.copy()
    df_full[req.duration_col] = pd.to_numeric(df_full[req.duration_col], errors="coerce")
    df_full[req.event_col] = pd.to_numeric(df_full[req.event_col], errors="coerce")
    imputation_method = req.imputation or "listwise"
    pooled_terms: Optional[dict] = None
    n_imputations_fitted = 0

    if imputation_method == "mice":
        imputed_dfs = mice_multiple(df_full, cox_cols, n_imputations=5).imputed_datasets
        per_imputation, first_validation = await _fit_cox_per_imputation(imputed_dfs, req)
        if not per_imputation:
            raise HTTPException(
                status_code=400,
                detail="The Cox model could not be fitted on any imputed dataset; see the server log for the cause.",
            )
        pooled_terms = pool_rubin_terms(per_imputation)
        n_imputations_fitted = len(per_imputation)
        df, survival_warnings, n_invalid_survival = first_validation
    else:
        df = apply_imputation(df_full, cox_cols, imputation_method)
        df, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df, req.duration_col, req.event_col)
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="No valid rows after coercing duration/event columns to numeric.")

    event_vals = sorted(df[req.event_col].dropna().unique())
    if set(event_vals) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"Event column must be binary 0/1. Found: {event_vals[:10]}")

    fit_df, enc, interaction_cols = _cox_fit_frame(df, req.duration_col, req.event_col, req.predictors, req.interactions)
    # Rows lost to a missing category or a failed numeric coercion are
    # excluded rows too; counting only the earlier drops under-reported them.
    n_excluded = n_total - len(fit_df)
    if len(fit_df) < 10:
        raise HTTPException(status_code=400, detail=f"Not enough complete rows after encoding (need ≥ 10, got {len(fit_df)}).")

    cph = CoxPHFitter()
    try:
        await asyncio.to_thread(cph.fit, fit_df, duration_col=req.duration_col, event_col=req.event_col)
    except Exception as exc:
        logger.exception("Cox fitting failed")
        raise HTTPException(status_code=400, detail=f"Cox fitting error: {exc}")

    vifs = _compute_vif(enc)
    if pooled_terms is not None:
        coefs = [_pooled_cox_row(str(name), pooled_terms[str(name)], vifs) for name in cph.params_.index if str(name) in pooled_terms]
    else:
        coefs = _cox_summary_rows(cph, vifs)

    ph_test = None
    try:
        from lifelines.statistics import proportional_hazard_test
        scaled_resids = cph.compute_residuals(fit_df, kind="scaled_schoenfeld")
        ph_res = proportional_hazard_test(cph, fit_df, time_transform="rank", precomputed_residuals=scaled_resids)
        ph_summary = ph_res.summary.reset_index() if hasattr(ph_res.summary, "reset_index") else ph_res.summary
        per_term = []
        for _, row in ph_summary.iterrows():
            per_term.append({
                "variable": str(row.get("index", row.get("covariate", ""))),
                "test_stat": _safe_float(row.get("test_statistic")),
                "p": _safe_float(row.get("p")),
            })
        global_chi, global_df, global_p = _ph_global_test(cph, scaled_resids)
        ph_test = {"global": {"chi2": global_chi, "df": global_df, "p": global_p}, "per_term": per_term}
    except Exception as exc:
        logger.exception("Proportional hazards test failed")
        ph_test = {"error": str(exc)}

    result = {
        "model": "Cox Proportional Hazards",
        # "n" is the number of rows analysed, as in every other endpoint. It
        # used to hold the event count, which read as the sample size.
        "n": int(len(fit_df)),
        "n_events": int(cph.event_observed.sum()),
        "n_analyzed": int(len(fit_df)),
        "n_total": n_total,
        "n_excluded": n_excluded,
        "imputation": req.imputation,
        "log_likelihood": _safe_float(cph.log_likelihood_),
        "concordance": _safe_float(cph.concordance_index_),
        "coefficients": coefs,
        "interactions_used": interaction_cols,
        "ph_test": ph_test,
    }

    if pooled_terms is not None:
        result["pooled_from_imputations"] = True
        result["imputation"] = "mice (pooled)"
        result["n_imputations"] = n_imputations_fitted
        # Only the coefficient table is pooled; the rest describes one dataset.
        result["pooling_note"] = (
            f"Hazard ratios, standard errors, confidence intervals and p-values are pooled over "
            f"{n_imputations_fitted} imputed datasets with Rubin's rules. Concordance, log-likelihood "
            f"and the proportional-hazards test come from the first imputed dataset."
        )

    cox_assumption_report = check_cox_assumptions_from_ph_test(ph_test)
    result = add_assumption_warnings_to_result(result, cox_assumption_report)

    missing_info = missing_pattern_summary(df_full, cox_cols)
    result = add_missing_data_diagnostics(result, missing_info)

    return _add_survival_warnings(result, survival_warnings, n_invalid_survival)


# ── Cox time-horizon sensitivity (forest) ──────────────────────────────────────
# Runs the SAME Cox model at several administrative-censoring horizons
# (e.g. 1-year, 2-year, full follow-up) so the user can see how the hazard
# ratio for one predictor moves with the time window. Output is directly
# consumable by the Forest Builder.

class CoxHorizonsRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    predictor: str                              # variable whose HR is tracked
    covariates: Optional[List[str]] = None      # optional adjustment set
    horizons: List[float]                       # cut-points in the time unit (e.g. [365, 730])
    horizon_labels: Optional[List[str]] = None  # display labels, 1:1 with horizons
    include_full: bool = True                   # append an un-censored "Full follow-up" row
    full_label: str = "Full follow-up"
    imputation: Optional[str] = "listwise"


@router.post("/survival/cox_horizons")
async def cox_horizons(req: CoxHorizonsRequest):
    df_full = _get_df(req.session_id)
    n_total = len(df_full)

    # Validate columns up-front.
    cov = req.covariates or []
    needed = [req.duration_col, req.event_col, req.predictor] + cov
    missing = [c for c in needed if c not in df_full.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Columns not found: {missing}")
    if not req.horizons:
        raise HTTPException(status_code=422, detail="Provide at least one horizon cut-point.")
    if req.horizon_labels is not None and len(req.horizon_labels) != len(req.horizons):
        raise HTTPException(status_code=422, detail="horizon_labels must match horizons length.")

    # Coerce + impute the full predictor set once; per-horizon we only
    # recompute event/time, never re-impute, so every window uses the
    # identical analysis sample.
    df_full = df_full.copy()
    df_full[req.duration_col] = pd.to_numeric(df_full[req.duration_col], errors="coerce")
    df_full[req.event_col] = pd.to_numeric(df_full[req.event_col], errors="coerce")
    work_cols = [req.duration_col, req.event_col, req.predictor] + cov
    df = apply_imputation(df_full, work_cols, req.imputation or "listwise")
    df, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df, req.duration_col, req.event_col)
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="No valid rows after coercing/imputing.")

    event_vals = sorted(df[req.event_col].dropna().unique())
    if set(event_vals) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"Event column must be binary 0/1. Found: {event_vals[:10]}")

    # Encode predictors once — the encoded design is reused across windows.
    # Rows with a missing category or an unparseable number leave the sample
    # here, once, so every window is fitted on the same subjects.
    design = encode_design(df, [req.predictor] + cov)
    enc = design.frame.dropna()
    df = df.loc[enc.index]
    # Which encoded columns belong to the tracked predictor? (a binary/
    # numeric predictor → one column; a multi-level categorical → several).
    pred_terms = design.columns_of(req.predictor)
    if not pred_terms:
        raise HTTPException(status_code=400, detail=f"Predictor '{req.predictor}' produced no usable terms after encoding.")

    base_time = df[req.duration_col].astype(float)
    base_event = df[req.event_col].astype(float)

    # Build the window list: each requested horizon, then optionally full.
    windows: List[Tuple[str, Optional[float]]] = []
    labels = req.horizon_labels or [f"≤ {h:g}" for h in req.horizons]
    for lab, h in zip(labels, req.horizons):
        windows.append((lab, float(h)))
    if req.include_full:
        windows.append((req.full_label, None))

    horizon_results: List[dict] = []
    forest_rows: List[dict] = []

    for label, tau in windows:
        if tau is None:
            t_h = base_time
            e_h = base_event
        else:
            # Administrative censoring at tau: anyone whose event/censor is
            # after tau is censored AT tau; events at/before tau are kept.
            t_h = base_time.clip(upper=tau)
            e_h = base_event.where(base_time <= tau, other=0.0)

        fit_df = pd.concat(
            [t_h.rename(req.duration_col), e_h.rename(req.event_col), enc],
            axis=1,
        ).dropna()
        n_events = int(fit_df[req.event_col].sum())
        n_win = int(len(fit_df))

        # Need enough events to fit; skip windows that are too sparse but
        # report why so the forest doesn't silently drop rows.
        if n_win < 10 or n_events < 3:
            horizon_results.append({
                "label": label, "tau": tau, "n": n_win, "n_events": n_events,
                "terms": [], "skipped": "too few events at this horizon",
            })
            continue

        cph = CoxPHFitter()
        try:
            await asyncio.to_thread(cph.fit, fit_df, duration_col=req.duration_col, event_col=req.event_col)
        except Exception as exc:
            logger.exception("Cox horizon fit failed at tau=%s", tau)
            horizon_results.append({
                "label": label, "tau": tau, "n": n_win, "n_events": n_events,
                "terms": [], "skipped": f"fit error: {exc}",
            })
            continue

        summary = cph.summary
        terms = []
        for term in pred_terms:
            if term not in summary.index:
                continue
            row = summary.loc[term]
            terms.append({
                "variable": term,
                "hr": _safe_float(row["exp(coef)"]),
                "hr_ci_low": _safe_float(row["exp(coef) lower 95%"]),
                "hr_ci_high": _safe_float(row["exp(coef) upper 95%"]),
                "p": _safe_float(row["p"]),
            })

        horizon_results.append({
            "label": label, "tau": tau, "n": n_win, "n_events": n_events, "terms": terms,
        })

        # Forest convenience rows — one per predictor term. When there's a
        # single tracked term (the common binary case) the label is just
        # the horizon; with multi-level predictors we disambiguate.
        for t in terms:
            row_label = label if len(pred_terms) == 1 else f"{label} · {t['variable']}"
            forest_rows.append({
                "label": row_label,
                "est": t["hr"],
                "ci_low": t["hr_ci_low"],
                "ci_high": t["hr_ci_high"],
                "p": t["p"],
                "extra": f"({horizon_results[-1]['n_events']} events)",
            })

    if not forest_rows:
        raise HTTPException(status_code=400, detail="No horizon produced an estimable HR (too few events in every window).")

    cov_txt = (" + ".join(cov)) if cov else "none (unadjusted)"
    horizons_txt = ", ".join(f"{lab} (tau={tau})" for lab, tau in windows)
    interpretation = (
        f"Cox PH hazard ratio for '{req.predictor}' across {len(windows)} time horizons "
        f"[{horizons_txt}], adjustment: {cov_txt}. Each window applies administrative "
        f"censoring at its cut-point; the full-follow-up row uses all events. Widening "
        f"confidence intervals at short horizons reflect fewer accrued events."
    )

    r_code = (
        "library(survival)\n"
        "horizons <- c(" + ", ".join(f"{h:g}" for h in req.horizons) + ")\n"
        "rows <- lapply(horizons, function(tau) {\n"
        f"  d <- dat; d$ev <- ifelse(d${req.duration_col} <= tau & d${req.event_col}==1, 1, 0)\n"
        f"  d$t <- pmin(d${req.duration_col}, tau)\n"
        f"  fit <- coxph(Surv(t, ev) ~ {req.predictor}"
        + ("".join(f' + {c}' for c in cov)) + ", data = d)\n"
        "  s <- summary(fit); c(HR=s$conf.int[1,1], lo=s$conf.int[1,3], hi=s$conf.int[1,4])\n"
        "})\n"
        f"# Full follow-up: coxph(Surv({req.duration_col}, {req.event_col}) ~ {req.predictor}"
        + ("".join(f' + {c}' for c in cov)) + ", data = dat)\n"
    )

    return _add_survival_warnings({
        "model": "Cox PH — time-horizon sensitivity",
        "predictor": req.predictor,
        "covariates": cov,
        "n_total": n_total,
        "n_analyzed": int(len(df)),
        "n_excluded": int(n_total - len(df)),
        "horizons": horizon_results,
        "forest_rows": forest_rows,
        "interpretation": interpretation,
        "r_code": r_code,
    }, survival_warnings, n_invalid_survival)


# ── Cox with time-varying covariates ───────────────────────────────────────────

class CoxTVRequest(BaseModel):
    session_id: str
    id_col: str
    start_col: str
    stop_col: str
    event_col: str
    predictors: List[str]
    imputation: Optional[str] = "listwise"


@router.post("/survival/cox_tv")
async def cox_time_varying(req: CoxTVRequest):
    from lifelines import CoxTimeVaryingFitter

    if store.get_weight(req.session_id) is not None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Weight Cases (frequency row replication) cannot be applied to "
                "time-varying Cox models because repeating rows creates overlapping "
                "(start, stop) intervals within the same subject. Clear Weight Cases first."
            ),
        )
    df_full = _get_df(req.session_id)
    n_total = len(df_full)
    cols = [req.id_col, req.start_col, req.stop_col, req.event_col] + req.predictors
    missing = [c for c in cols if c not in df_full.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Columns not found: {missing}")
    df = apply_imputation(df_full, cols, req.imputation or "listwise")

    for c in [req.start_col, req.stop_col]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[req.event_col] = pd.to_numeric(df[req.event_col], errors="coerce")
    df = df.dropna(subset=[req.start_col, req.stop_col, req.event_col, req.id_col])
    if len(df) < 10:
        raise HTTPException(status_code=400, detail="Need ≥10 valid (subject, interval) rows.")
    if (df[req.stop_col] <= df[req.start_col]).any():
        raise HTTPException(status_code=422, detail="Found rows with stop ≤ start; each interval must have stop > start.")
    if set(df[req.event_col].unique()) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail="Event column must be 0/1.")
    n_excluded = n_total - len(df)

    enc = encode_design(df, req.predictors).frame.dropna()
    df = df.loc[enc.index]
    n_excluded = n_total - len(df)
    if enc.shape[1] == 0:
        raise HTTPException(status_code=422, detail="No usable predictor columns after encoding.")
    fit_df = pd.concat([df[[req.id_col, req.start_col, req.stop_col, req.event_col]], enc], axis=1)

    ctv = CoxTimeVaryingFitter()
    try:
        await asyncio.to_thread(ctv.fit, fit_df, id_col=req.id_col, start_col=req.start_col, stop_col=req.stop_col, event_col=req.event_col)
    except Exception as exc:
        logger.exception("Cox-TV fitting failed")
        raise HTTPException(status_code=400, detail=f"Cox-TV fitting failed: {exc}")

    summary = ctv.summary.reset_index()
    vifs = _compute_vif(enc)
    coefs = []
    for _, row in summary.iterrows():
        name = str(row["covariate"])
        coefs.append({
            "variable": name,
            "log_hr": _safe_float(row["coef"]),
            "hr": _safe_float(row["exp(coef)"]),
            "se": _safe_float(row["se(coef)"]),
            "z": _safe_float(row["z"]),
            "p": _safe_float(row["p"]),
            "hr_ci_low": _safe_float(row["exp(coef) lower 95%"]),
            "hr_ci_high": _safe_float(row["exp(coef) upper 95%"]),
            "vif": vifs.get(name),
        })

    n_subjects = int(df[req.id_col].nunique())
    n_events = int(df[req.event_col].sum())
    return {
        "model": "Cox Proportional Hazards (time-varying covariates)",
        "n_intervals": int(len(df)),
        "n_subjects": n_subjects,
        "n_events": n_events,
        "n_total": int(n_total),
        "n_excluded": int(n_excluded),
        "imputation": req.imputation or "listwise",
        "log_likelihood": _safe_float(ctv.log_likelihood_),
        "concordance": _safe_float(getattr(ctv, "concordance_index_", None)),
        "coefficients": coefs,
        "result_text": (
            f"Cox regression with time-varying covariates on {n_subjects} subjects "
            f"({len(df)} interval rows, {n_events} events; {n_excluded} excluded). "
            f"Predictors: {', '.join(req.predictors)}."
        ),
    }
