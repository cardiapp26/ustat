"""Restricted cubic spline dose-response (Cox and GLM outcomes)."""
from __future__ import annotations

import asyncio
from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger
from scipy.stats import chi2

from lifelines import CoxPHFitter

from services.cox_encoding import encode_design
from services.rcs_basis import (
    KNOT_PERCENTILES as _KNOT_PERCENTILES,
    knot_count_error as _knot_count_error,
    rcs_basis as _rcs_basis,
    resolve_knots as _resolve_knots,
)
from services.rcs_absolute_risk import absolute_risk as _absolute_risk
from services.rcs_curve import distribution as _x_distribution
from services.rcs_curve import find_nadir as _find_nadir
from services.rcs_curve import relative_curve as _relative_curve
from services.rcs_inference import (
    RCSOutcome,
    aic_from_loglik,
    joint_wald,
    knot_aic_comparison,
)
from services.rcs_glm import COUNT_MODEL_TYPES, GLM_MODEL_TYPES, fit_glm, nested_test

from .survival_common import (
    _clean,
    _declared_categorical,
    _get_df,
    _safe_float,
)

router = APIRouter()


# ── Restricted Cubic Splines (RCS) ───────────────────────────────────────────

class RCSRequest(BaseModel):
    session_id: str
    predictor: str
    outcome: Optional[str] = None
    covariates: List[str] = []
    n_knots: int = 4
    ref_value: Optional[float] = None
    model_type: str = "logistic"
    imputation: str = "listwise"
    duration_col: Optional[str] = None
    event_col: Optional[str] = None
    knot_positions: Optional[List[float]] = None
    interaction_covariates: Optional[List[str]] = None
    # Cox only: time t0 for the absolute-risk curve, in duration units.
    # None = median observed follow-up time.
    risk_horizon: Optional[float] = None
    # Reference when ref_value is blank: "median" of the predictor, or
    # "nadir" = the value with the lowest predicted risk / mean.
    ref_strategy: str = "median"
    # Poisson / quasi-Poisson only: person-time or other exposure. Enters as
    # offset log(exposure), so the curve compares event rates.
    exposure_col: Optional[str] = None


_RCS_MODEL_TYPES = ("cox",) + GLM_MODEL_TYPES


@router.post("/rcs")
async def rcs_regression(req: RCSRequest):
    if req.n_knots not in _KNOT_PERCENTILES:
        raise HTTPException(status_code=422, detail=_knot_count_error(req.n_knots))

    model_type = (req.model_type or "logistic").lower()
    if model_type not in _RCS_MODEL_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model_type: {req.model_type}. Use one of {', '.join(_RCS_MODEL_TYPES)}.",
        )
    ref_strategy = (req.ref_strategy or "median").lower()
    if ref_strategy not in ("median", "nadir"):
        raise HTTPException(status_code=422, detail=f"ref_strategy must be 'median' or 'nadir'. Got: {req.ref_strategy}")

    is_cox = model_type == "cox"
    is_count = model_type in COUNT_MODEL_TYPES
    if req.exposure_col and not is_count:
        raise HTTPException(status_code=422, detail="exposure_col applies only to Poisson and quasi-Poisson models.")

    # A covariate that repeats the predictor or an outcome column would select
    # the same column twice; pandas then returns a frame where a Series is
    # expected and the request crashed with a 500. Drop such entries.
    outcome_cols = {req.outcome, req.duration_col, req.event_col, req.exposure_col} - {None}
    if req.predictor in outcome_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Predictor '{req.predictor}' is also the outcome / duration / event / exposure column; pick a different predictor.",
        )
    model_cols = outcome_cols | {req.predictor}
    covariates = [c for c in dict.fromkeys(req.covariates or []) if c not in model_cols]

    if is_cox:
        if not req.duration_col or not req.event_col:
            raise HTTPException(status_code=422, detail="duration_col and event_col are required when model_type='cox'.")
        cols_needed = list(dict.fromkeys([req.predictor, req.duration_col, req.event_col])) + covariates
    else:
        if not req.outcome:
            raise HTTPException(status_code=422, detail=f"outcome is required when model_type is '{model_type}'.")
        if req.exposure_col == req.outcome:
            raise HTTPException(status_code=422, detail="exposure_col must differ from the outcome column.")
        base_cols = [req.predictor, req.outcome] + ([req.exposure_col] if req.exposure_col else [])
        cols_needed = list(dict.fromkeys(base_cols)) + covariates

    df_full = _get_df(req.session_id)
    missing_cols = [c for c in cols_needed if c not in df_full.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Columns not found in session: {missing_cols}")

    df = df_full[cols_needed].copy()
    n_total = len(df)

    required_numeric = [req.predictor]
    if is_cox:
        required_numeric += [req.duration_col, req.event_col]
    else:
        required_numeric += [req.outcome]
        if req.exposure_col:
            required_numeric.append(req.exposure_col)
    for c in required_numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    cov_df = None
    cov_design = None
    if covariates:
        cov_design = encode_design(df, covariates, _declared_categorical(req.session_id, covariates))
        cov_df = cov_design.frame
        df = pd.concat([df.drop(columns=covariates), cov_df], axis=1)
    df = df.dropna()
    n = len(df)
    if n < 10:
        raise HTTPException(status_code=400, detail=f"Not enough complete rows (need ≥ 10). Got {n} after dropping rows with missing predictor / outcome / covariates.")

    x_raw = df[req.predictor].values.astype(float)

    n_unique_x = len(np.unique(x_raw))
    if n_unique_x < req.n_knots + 2:
        raise HTTPException(status_code=422, detail=f"Predictor '{req.predictor}' has only {n_unique_x} unique values — need ≥ {req.n_knots + 2} for {req.n_knots}-knot spline.")

    if is_cox:
        duration = df[req.duration_col].values.astype(float)
        event = df[req.event_col].values.astype(float)
        if np.any(duration < 0):
            raise HTTPException(status_code=422, detail=f"duration_col '{req.duration_col}' must be ≥ 0.")
        unique_e = sorted(set(event.tolist()))
        if set(unique_e) - {0.0, 1.0}:
            raise HTTPException(status_code=422, detail=f"event_col '{req.event_col}' must be binary 0/1.")
        if req.risk_horizon is not None and not (0 < req.risk_horizon <= float(np.max(duration))):
            raise HTTPException(
                status_code=422,
                detail=f"risk_horizon must be > 0 and ≤ the longest follow-up ({float(np.max(duration)):.4g}). Got: {req.risk_horizon}",
            )
    else:
        y = df[req.outcome].values.astype(float)
        if model_type == "logistic":
            unique_y = sorted(set(y.tolist()))
            if set(unique_y) - {0.0, 1.0}:
                raise HTTPException(status_code=422, detail="Logistic RCS requires binary 0/1 outcome.")
        elif is_count and (np.any(y < 0) or not np.allclose(y, np.round(y))):
            raise HTTPException(
                status_code=422,
                detail=f"{'Quasi-Poisson' if model_type == 'quasipoisson' else 'Poisson'} RCS requires a count outcome (whole numbers ≥ 0).",
            )
        glm_offset = None
        if req.exposure_col:
            exposure = df[req.exposure_col].values.astype(float)
            if np.any(exposure <= 0):
                raise HTTPException(status_code=422, detail=f"exposure_col '{req.exposure_col}' must be > 0 in every row.")
            glm_offset = np.log(exposure)

    try:
        knots = _resolve_knots(x_raw, req.n_knots, req.knot_positions, req.predictor)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    spline_cols = _rcs_basis(x_raw, knots)

    if cov_df is not None and cov_df.shape[1] > 0:
        cov_names = list(cov_df.columns)
        cov_mat = df[cov_names].values.astype(float)
    else:
        cov_names = []
        cov_mat = None

    interaction_cov_names: list[str] = []
    interaction_extra_names: list[str] = []
    interaction_extra: list[np.ndarray] = []
    interaction_extra_meta: list[tuple[str, int]] = []
    if req.interaction_covariates:
        def _resolve_cov(name: str) -> list[str]:
            return cov_design.columns_of(name) if cov_design is not None else []

        spline_design = np.column_stack([x_raw, spline_cols])
        spline_part_names = ["lin"] + [f"sp{i+1}" for i in range(spline_cols.shape[1])]
        for cov in req.interaction_covariates:
            members = _resolve_cov(cov)
            if not members:
                raise HTTPException(status_code=422, detail=f"interaction_covariates entry '{cov}' is not in the selected covariates list.")
            interaction_cov_names.append(cov)
            for m in members:
                cov_vec = df[m].values.astype(float)
                for i in range(spline_design.shape[1]):
                    interaction_extra.append(spline_design[:, i] * cov_vec)
                    interaction_extra_names.append(f"{m}:{req.predictor}_{spline_part_names[i]}")
                    interaction_extra_meta.append((m, i))

    if interaction_extra:
        interaction_mat = np.column_stack(interaction_extra)
    else:
        interaction_mat = None

    try:
        if is_cox:
            feat_cols = ["_x_lin"] + [f"_spl_{i}" for i in range(spline_cols.shape[1])]
            fit_df = pd.DataFrame(
                np.column_stack([x_raw, spline_cols]),
                columns=feat_cols,
                index=df.index,
            )
            for c in cov_names:
                fit_df[c] = df[c].values
            for i, ix_name in enumerate(interaction_extra_names):
                fit_df[ix_name] = interaction_extra[i]
            fit_df["_dur_"] = duration
            fit_df["_evt_"] = event
            cph = CoxPHFitter()
            await asyncio.to_thread(cph.fit, fit_df, duration_col="_dur_", event_col="_evt_")
            design_cols = feat_cols + cov_names + interaction_extra_names
            params = cph.params_.reindex(design_cols).values
            cov_params = cph.variance_matrix_.reindex(index=design_cols, columns=design_cols).values
            aic_val = None
            try:
                aic_val = float(getattr(cph, "AIC_partial_", np.nan))
                if np.isnan(aic_val):
                    aic_val = None
            except Exception:
                aic_val = None
            log_lik = float(cph.log_likelihood_)
            concordance = float(cph.concordance_index_)
            n_events = int(np.sum(event))
        else:
            X_parts = [np.ones(n), x_raw, spline_cols]
            if cov_mat is not None:
                X_parts.append(cov_mat)
            if interaction_mat is not None:
                X_parts.append(interaction_mat)
            X = np.column_stack(X_parts)
            glm_fit = await asyncio.to_thread(fit_glm, model_type, y, X, glm_offset)
            params = glm_fit.params
            cov_params = glm_fit.cov_params
            log_lik = glm_fit.log_lik
            aic_val = aic_from_loglik(log_lik, glm_fit.n_coef, model_type) if log_lik is not None else None
            if aic_val is not None and not np.isfinite(aic_val):
                aic_val = None
            concordance = None
            n_events = int(y.sum()) if model_type == "logistic" else None
    except Exception as exc:
        logger.exception("RCS Model fitting failed")
        raise HTTPException(status_code=400, detail=f"Model fitting error: {exc}")

    interaction_result = None
    if interaction_extra_names:
        try:
            if is_cox:
                reduced_df = fit_df.drop(columns=interaction_extra_names)
                cph_red = CoxPHFitter()
                await asyncio.to_thread(cph_red.fit, reduced_df, duration_col="_dur_", event_col="_evt_")
                ll_red = float(cph_red.log_likelihood_)
                ll_full = float(log_lik)
                lr_stat = 2.0 * (ll_full - ll_red)
                df_lr = len(interaction_extra_names)
                interaction_result = {
                    "covariates": interaction_cov_names,
                    "test": "chi2",
                    "lr_stat": round(lr_stat, 4),
                    "df": df_lr,
                    "p": round(float(chi2.sf(lr_stat, df=df_lr)), 6),
                    "log_lik_full": round(ll_full, 4),
                    "log_lik_reduced": round(ll_red, 4),
                }
            else:
                # LR chi-square, or F for quasi-Poisson (R anova.glm).
                X_red_parts = [np.ones(n), x_raw, spline_cols]
                if cov_mat is not None:
                    X_red_parts.append(cov_mat)
                X_red = np.column_stack(X_red_parts)
                glm_red = await asyncio.to_thread(fit_glm, model_type, y, X_red, glm_offset)
                interaction_result = {"covariates": interaction_cov_names, **nested_test(model_type, glm_fit, glm_red)}
        except Exception as exc:
            logger.exception("RCS Interaction LR test failed")
            interaction_result = {"covariates": interaction_cov_names, "error": str(exc)}

    x_lo, x_hi = float(np.percentile(x_raw, 1)), float(np.percentile(x_raw, 99))
    x_syn = np.linspace(x_lo, x_hi, 200)

    cov_means_by_name: dict[str, float] = {}
    if cov_names:
        cov_means = cov_mat.mean(axis=0)
        for cn, mean_val in zip(cov_names, cov_means):
            cov_means_by_name[cn] = float(mean_val)

    def design_rows(xs: np.ndarray) -> np.ndarray:
        """Model rows at predictor values `xs`, covariates at their mean."""
        xs = np.asarray(xs, dtype=float)
        m = len(xs)
        spline_part = np.column_stack([xs, _rcs_basis(xs, knots)])
        parts = ([] if is_cox else [np.ones(m)]) + [spline_part]
        if cov_mat is not None:
            parts.append(np.tile(cov_means, (m, 1)))
        if interaction_extra_meta:
            parts.append(np.column_stack([
                spline_part[:, spi] * cov_means_by_name.get(member, 0.0)
                for (member, spi) in interaction_extra_meta
            ]))
        return np.column_stack(parts)

    X_syn = design_rows(x_syn)
    params_arr = np.asarray(params, dtype=float)
    nadir = _find_nadir(lambda xs: design_rows(xs) @ params_arr, x_syn)

    if req.ref_value is not None:
        ref_used = "value"
        ref_val = float(np.clip(req.ref_value, x_lo, x_hi))
    elif ref_strategy == "nadir" and not nadir.at_boundary:
        ref_used = "nadir"
        ref_val = nadir.x
    else:
        ref_used = "median"
        ref_val = float(np.clip(np.median(x_raw), x_lo, x_hi))

    log_link = model_type != "linear"
    curve = _relative_curve(X_syn, design_rows(np.array([ref_val]))[0], params, cov_params, log_link)
    or_vals, ci_low, ci_high = curve.estimate, curve.ci_low, curve.ci_high

    effect_type = {"cox": "HR", "logistic": "OR", "linear": "mean_diff"}.get(model_type, "IRR")

    absolute_risk_block = None
    if is_cox:
        absolute_risk_block = _absolute_risk_curve(
            fit_df[design_cols].values.astype(float), duration, event,
            params, cov_params, X_syn, x_syn, req.risk_horizon,
        )

    cov_summary = []
    if cov_names:
        # Design order: [intercept (GLM only), x, cubic columns, covariates].
        n_pre_cov = (0 if is_cox else 1) + (1 + spline_cols.shape[1])
        for offset, name in enumerate(cov_names):
            i = n_pre_cov + offset
            beta = float(params[i]) if i < len(params) else None
            se = float(np.sqrt(max(cov_params[i, i], 0.0))) if i < len(params) else None
            cov_summary.append({
                "name": name,
                "coef": round(beta, 6) if beta is not None else None,
                "effect": round(float(np.exp(beta)), 4) if log_link and beta is not None else (round(beta, 4) if beta is not None else None),
                "se": round(se, 6) if se is not None else None,
            })

    # Harrell's two tests for a spline term (rms::anova): overall association
    # (every column of the term, df = k - 1) and non-linearity (cubic columns
    # only, df = k - 2). Interaction columns involving the predictor join both
    # blocks, the non-linear block taking those built on a cubic column;
    # otherwise each test only describes the covariate's reference level.
    lin_idx = 0 if is_cox else 1
    n_sp = spline_cols.shape[1]
    ix_start = lin_idx + 1 + n_sp + len(cov_names)
    ix_idx = [ix_start + j for j in range(len(interaction_extra_meta))]
    ix_nl_idx = [ix_start + j for j, (_, spi) in enumerate(interaction_extra_meta) if spi > 0]
    resid_df = None if is_cox else glm_fit.test_df_resid
    overall_test = joint_wald(params, cov_params, list(range(lin_idx, lin_idx + 1 + n_sp)) + ix_idx, resid_df)
    nonlin_test = joint_wald(params, cov_params, list(range(lin_idx + 1, lin_idx + 1 + n_sp)) + ix_nl_idx, resid_df)
    nonlin_wald = nonlin_test["wald"] if nonlin_test else None
    nonlin_df = nonlin_test["df"] if nonlin_test else None
    nonlin_p = nonlin_test["p"] if nonlin_test else None

    knot_comparison: list[dict] = []
    if req.knot_positions is None:
        outcome_data = (
            RCSOutcome("cox", duration=duration, event=event)
            if is_cox else RCSOutcome(model_type, y=y, offset=glm_offset)
        )
        knot_comparison = await knot_aic_comparison(x_raw, cov_mat, outcome_data, req.n_knots)

    crude_block = None
    if cov_names or interaction_extra_names:
        try:
            if is_cox:
                feat_cols_c = ["_x_lin"] + [f"_spl_{i}" for i in range(spline_cols.shape[1])]
                fit_df_c = pd.DataFrame(
                    np.column_stack([x_raw, spline_cols]),
                    columns=feat_cols_c,
                    index=df.index,
                )
                fit_df_c["_dur_"] = duration
                fit_df_c["_evt_"] = event
                cph_c = CoxPHFitter()
                await asyncio.to_thread(cph_c.fit, fit_df_c, duration_col="_dur_", event_col="_evt_")
                design_cols_c = feat_cols_c
                params_c = cph_c.params_.reindex(design_cols_c).values
                cov_params_c = cph_c.variance_matrix_.reindex(index=design_cols_c, columns=design_cols_c).values
            else:
                X_parts_c = [np.ones(n), x_raw, spline_cols]
                X_c = np.column_stack(X_parts_c)
                glm_c = await asyncio.to_thread(fit_glm, model_type, y, X_c, glm_offset)
                params_c = glm_c.params
                cov_params_c = glm_c.cov_params

            def crude_rows(xs: np.ndarray) -> np.ndarray:
                spline_part = np.column_stack([xs, _rcs_basis(xs, knots)])
                return spline_part if is_cox else np.column_stack([np.ones(len(xs)), spline_part])

            crude_curve = _relative_curve(
                crude_rows(x_syn), crude_rows(np.array([ref_val]))[0], params_c, cov_params_c, log_link,
            )
            or_vals_c, ci_low_c, ci_high_c = crude_curve.estimate, crude_curve.ci_low, crude_curve.ci_high

            resid_df_c = None if is_cox else glm_c.test_df_resid
            crude_overall = joint_wald(params_c, cov_params_c, range(lin_idx, lin_idx + 1 + n_sp), resid_df_c)
            crude_nl = joint_wald(params_c, cov_params_c, range(lin_idx + 1, lin_idx + 1 + n_sp), resid_df_c)

            crude_block = {
                "x_values": _clean(x_syn),
                "or_values": _clean(or_vals_c),
                "ci_low": _clean(ci_low_c),
                "ci_high": _clean(ci_high_c),
                "nonlinearity_p": crude_nl["p"] if crude_nl else None,
                "overall_p": crude_overall["p"] if crude_overall else None,
            }
        except Exception:
            logger.exception("Crude RCS fit failed")
            crude_block = None

    return {
        "predictor": req.predictor,
        "outcome": req.outcome,
        "duration_col": req.duration_col,
        "event_col": req.event_col,
        "exposure_col": req.exposure_col if is_count else None,
        "model_type": model_type,
        "effect_type": effect_type,
        "n": n,
        "n_total": n_total,
        "n_excluded": n_total - n,
        "n_events": n_events,
        "n_knots": req.n_knots,
        "knots": [float(kn) for kn in knots],
        "knot_positions_custom": req.knot_positions is not None,
        "ref_value": ref_val,
        "ref_strategy_used": ref_used,
        # Set when a nadir reference was asked for but the curve has no
        # interior minimum, so the median was used instead.
        "ref_fallback": ref_strategy == "nadir" and req.ref_value is None and nadir.at_boundary,
        "nadir": {"x": nadir.x, "at_boundary": nadir.at_boundary},
        "x_distribution": _x_distribution(x_raw, x_lo, x_hi),
        "aic": _safe_float(aic_val),
        "log_likelihood": _safe_float(log_lik),
        "concordance": _safe_float(concordance),
        # Count models: Pearson chi-square / residual df. Well above 1 under
        # Poisson means overdispersion, and the Poisson bands are too narrow.
        "dispersion": _safe_float(glm_fit.dispersion) if is_count else None,
        "total_count": int(y.sum()) if is_count else None,
        "covariates_requested": list(req.covariates or []),
        "covariates_used": cov_names,
        "covariates_summary": cov_summary,
        "interaction": interaction_result,
        "interaction_terms": interaction_extra_names,
        "nonlinearity_wald": nonlin_wald,
        "nonlinearity_df": nonlin_df,
        "nonlinearity_p": nonlin_p,
        "overall_wald": overall_test["wald"] if overall_test else None,
        "overall_df": overall_test["df"] if overall_test else None,
        "overall_p": overall_test["p"] if overall_test else None,
        # "F" for the linear model (as rms::anova on ols), "chi2" otherwise.
        "test_statistic": (overall_test or nonlin_test or {}).get("test"),
        "overall_f": overall_test.get("f") if overall_test else None,
        "nonlinearity_f": nonlin_test.get("f") if nonlin_test else None,
        "tests_include_interaction": bool(interaction_extra_meta),
        "knot_comparison": knot_comparison,
        "x_values": _clean(x_syn),
        "or_values": _clean(or_vals),
        "ci_low": _clean(ci_low),
        "ci_high": _clean(ci_high),
        "x_data": _clean(x_raw[:500]),
        "crude": crude_block,
        "absolute_risk": absolute_risk_block,
    }


def _absolute_risk_curve(
    design: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
    params: np.ndarray,
    cov_params: np.ndarray,
    x_rows: np.ndarray,
    x_values: np.ndarray,
    horizon: Optional[float],
) -> Optional[dict]:
    """Cumulative incidence at `horizon` along the spline grid (Austin 2025).

    Covariates sit at their means, as in the hazard-ratio curve. Returns None
    when the computation fails, so the hazard-ratio result still reaches the
    user.
    """
    t0 = float(horizon) if horizon is not None else float(np.median(duration))
    try:
        ar = _absolute_risk(design, duration, event, params, cov_params, x_rows, t0)
    except Exception:
        logger.exception("RCS absolute-risk curve failed")
        return None
    return {
        "horizon": round(t0, 6),
        "horizon_is_default": horizon is None,
        "n_at_risk": int(np.sum(duration >= t0)),
        "n_events_by_horizon": int(np.sum((event == 1) & (duration <= t0))),
        "x_values": _clean(x_values),
        "risk": _clean(ar.risk),
        "ci_low": _clean(ar.ci_low),
        "ci_high": _clean(ar.ci_high),
    }
