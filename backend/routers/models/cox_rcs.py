"""Multivariable Cox model with restricted cubic spline terms."""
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

from services.impute import apply_imputation
from services.cox_encoding import encode_design
from services.rcs_basis import (
    KNOT_PERCENTILES as _KNOT_PERCENTILES,
    knot_count_error as _knot_count_error,
    rcs_basis as _rcs_basis,
    resolve_knots as _resolve_knots,
)
from services.rcs_curve import relative_curve as _relative_curve
from services.rcs_inference import (
    joint_wald,
)

from .survival_common import (
    _add_survival_warnings,
    _clean,
    _declared_categorical,
    _drop_invalid_survival_rows,
    _get_df,
    _round_sig,
)

router = APIRouter()


# ── Multivariable Cox-RCS Endpoint ─────────────────────────────────────────────

class SplineTerm(BaseModel):
    column: str
    n_knots: int = 4
    knot_positions: Optional[List[float]] = None
    ref_value: Optional[float] = None


class CoxRCSRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    spline_terms: List[SplineTerm]
    covariates: List[str] = []
    include_interaction: bool = False
    imputation: Optional[str] = "listwise"
    grid_size: int = 50


@router.post("/survival/cox_rcs")
async def cox_rcs(req: CoxRCSRequest):
    if not (1 <= len(req.spline_terms) <= 2):
        raise HTTPException(status_code=422, detail="spline_terms must contain 1 or 2 entries.")

    for term in req.spline_terms:
        if term.n_knots not in _KNOT_PERCENTILES:
            raise HTTPException(status_code=422, detail=f"'{term.column}': {_knot_count_error(term.n_knots)}")

    if req.include_interaction and len(req.spline_terms) != 2:
        raise HTTPException(status_code=422, detail="include_interaction requires exactly 2 spline_terms.")

    df_full = _get_df(req.session_id)
    spline_cols = [t.column for t in req.spline_terms]
    cols_needed = list(dict.fromkeys(spline_cols + [req.duration_col, req.event_col] + req.covariates))
    missing_cols = [c for c in cols_needed if c not in df_full.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Columns not found in session: {missing_cols}")

    df = df_full[cols_needed].copy()
    # Only the spline terms and the survival columns have to be numeric. The
    # covariates are dummy-coded further down, so coercing them here turned
    # every categorical value into NaN, dropped every row with it, and the
    # analysis then failed as "not enough complete rows" — pointing the user
    # at their data for what was this line's doing.
    numeric_cols = list(dict.fromkeys(spline_cols + [req.duration_col, req.event_col]))
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if req.imputation and req.imputation != "listwise":
        df = apply_imputation(df, cols_needed, req.imputation)
    else:
        df = df.dropna()
    df, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df, req.duration_col, req.event_col)
    n = len(df)
    if n < 15:
        raise HTTPException(status_code=400, detail="Not enough complete rows (need ≥ 15).")

    duration = df[req.duration_col].values.astype(float)
    event = df[req.event_col].values.astype(float)
    if set(sorted(set(event.tolist()))) - {0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"event_col '{req.event_col}' must be binary 0/1.")
    if event.sum() < 5:
        raise HTTPException(status_code=400, detail="Need ≥ 5 events to fit a Cox model.")

    term_info = []
    for ti, term in enumerate(req.spline_terms):
        x_raw = df[term.column].values.astype(float)
        n_unique = len(np.unique(x_raw))
        if n_unique < term.n_knots + 2:
            raise HTTPException(status_code=422, detail=f"Spline term '{term.column}' has only {n_unique} unique values — need ≥ {term.n_knots + 2} for {term.n_knots}-knot spline.")
        try:
            knots = _resolve_knots(x_raw, term.n_knots, term.knot_positions, term.column)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        sp = _rcs_basis(x_raw, knots)
        lin_col = f"t{ti}_{term.column}_lin"
        sp_cols = [f"t{ti}_{term.column}_sp{i}" for i in range(sp.shape[1])]
        full_cols = [lin_col] + sp_cols
        term_info.append({
            "column": term.column,
            "knots": knots,
            "x_raw": x_raw,
            "design": np.column_stack([x_raw, sp]),
            "col_names": full_cols,
            "ref_value": term.ref_value if term.ref_value is not None else float(np.median(x_raw)),
        })

    feat_arrays = []
    feat_names: List[str] = []
    for ti in term_info:
        feat_arrays.append(ti["design"])
        feat_names.extend(ti["col_names"])

    cov_df = pd.DataFrame(index=df.index)
    if req.covariates:
        cov_df = encode_design(df, req.covariates, _declared_categorical(req.session_id, req.covariates)).frame.dropna()
        df_aligned = df.loc[cov_df.index]
        duration = df_aligned[req.duration_col].values.astype(float)
        event = df_aligned[req.event_col].values.astype(float)
        for ti, term in enumerate(req.spline_terms):
            x_raw = df_aligned[term.column].values.astype(float)
            sp = _rcs_basis(x_raw, term_info[ti]["knots"])
            term_info[ti]["design"] = np.column_stack([x_raw, sp])
            term_info[ti]["x_raw"] = x_raw
        feat_arrays = [ti["design"] for ti in term_info]
        n = len(df_aligned)
        if n < 15:
            raise HTTPException(status_code=400, detail="Not enough complete rows after covariate handling (need ≥ 15).")

    main_design = np.column_stack(feat_arrays) if feat_arrays else np.empty((n, 0))

    interaction_design = None
    interaction_names: List[str] = []
    # (column index in term 0's design, column index in term 1's design);
    # index 0 is the linear column, > 0 a cubic one.
    interaction_parts: List[Tuple[int, int]] = []
    if req.include_interaction:
        a = term_info[0]["design"]
        b = term_info[1]["design"]
        a_names = term_info[0]["col_names"]
        b_names = term_info[1]["col_names"]
        ix_cols = []
        for i in range(a.shape[1]):
            for j in range(b.shape[1]):
                ix_cols.append(a[:, i] * b[:, j])
                interaction_names.append(f"ix_{a_names[i]}_x_{b_names[j]}")
                interaction_parts.append((i, j))
        interaction_design = np.column_stack(ix_cols)

    full_design_arrays = [main_design]
    full_names = list(feat_names)
    if interaction_design is not None:
        full_design_arrays.append(interaction_design)
        full_names = full_names + interaction_names
    cov_names = list(cov_df.columns)
    if cov_names:
        full_design_arrays.append(cov_df.values.astype(float))
        full_names = full_names + cov_names

    full_design = np.column_stack(full_design_arrays) if full_design_arrays else np.empty((n, 0))

    full_df = pd.DataFrame(full_design, columns=full_names, index=range(n))
    full_df["_dur_"] = duration
    full_df["_evt_"] = event

    try:
        cph_full = CoxPHFitter()
        await asyncio.to_thread(cph_full.fit, full_df, duration_col="_dur_", event_col="_evt_")
    except Exception as exc:
        logger.exception("Cox-RCS fitting failed")
        raise HTTPException(status_code=400, detail=f"Cox-RCS fitting error: {exc}")

    params_full = cph_full.params_.reindex(full_names).values
    cov_full = cph_full.variance_matrix_.reindex(index=full_names, columns=full_names).values
    se_full = cph_full.standard_errors_.reindex(full_names).values
    p_full = None
    try:
        p_full = cph_full.summary["p"].reindex(full_names).values
    except Exception:
        logger.exception("Cox-RCS p-value extraction failed")
    ci_low_full = cph_full.confidence_intervals_.iloc[:, 0].reindex(full_names).values
    ci_high_full = cph_full.confidence_intervals_.iloc[:, 1].reindex(full_names).values
    log_lik_full = float(cph_full.log_likelihood_)

    coefs = []
    for i, name in enumerate(full_names):
        coef = float(params_full[i])
        se = float(se_full[i])
        z = coef / se if se > 0 else None
        p = float(p_full[i]) if (p_full is not None and not np.isnan(p_full[i])) else None
        coefs.append({
            "name": name,
            "coef": coef,
            "hr": float(np.exp(coef)),
            "se": se,
            "z": z,
            "p": p,
            "ci_low": float(np.exp(ci_low_full[i])),
            "ci_high": float(np.exp(ci_high_full[i])),
        })

    # Per-term Harrell tests (rms::anova): overall association and
    # non-linearity, each including the tensor-interaction columns that
    # involve the term (non-linear: those built on one of its cubic columns).
    nonlinearity = {}
    overall_association = {}
    ix_index = [full_names.index(nm) for nm in interaction_names]
    for ti, term in enumerate(req.spline_terms):
        names = term_info[ti]["col_names"]
        own_ix = [ix_index[j] for j in range(len(interaction_parts))]
        own_ix_nl = [ix_index[j] for j, parts in enumerate(interaction_parts) if parts[ti] > 0]
        nl = joint_wald(params_full, cov_full, [full_names.index(nm) for nm in names[1:]] + own_ix_nl)
        ov = joint_wald(params_full, cov_full, [full_names.index(nm) for nm in names] + own_ix)
        empty = {"wald": None, "df": None, "p": None}
        nonlinearity[term.column] = nl or empty
        overall_association[term.column] = ov or empty

    interaction_result = None
    if req.include_interaction and interaction_design is not None:
        reduced_names = [n for n in full_names if n not in interaction_names]
        reduced_df = full_df[reduced_names + ["_dur_", "_evt_"]].copy()
        try:
            cph_red = CoxPHFitter()
            await asyncio.to_thread(cph_red.fit, reduced_df, duration_col="_dur_", event_col="_evt_")
            ll_red = float(cph_red.log_likelihood_)
            lr_stat = 2.0 * (log_lik_full - ll_red)
            df_lr = len(interaction_names)
            p_lr = float(chi2.sf(lr_stat, df=df_lr))
            interaction_result = {
                "lr_stat": lr_stat,
                "df": df_lr,
                "p": p_lr,
                "log_lik_full": log_lik_full,
                "log_lik_reduced": ll_red,
            }
        except Exception as exc:
            logger.exception("Cox-RCS interaction LR test failed")
            interaction_result = {"error": f"interaction LR fit failed: {exc}"}

    curves_1d = []
    cov_means = cov_df.values.astype(float).mean(axis=0) if cov_names else np.array([])

    for ti, term in enumerate(req.spline_terms):
        x_raw = term_info[ti]["x_raw"]
        x_lo, x_hi = float(np.percentile(x_raw, 1)), float(np.percentile(x_raw, 99))
        x_syn = np.linspace(x_lo, x_hi, 200)
        own_ref = term_info[ti]["ref_value"]
        # Evaluate the grid plus the exact reference as a final row, so the
        # curve is relative to the reference itself, not the nearest grid point.
        x_eval = np.append(x_syn, own_ref)
        m = len(x_eval)
        sp_syn = _rcs_basis(x_eval, term_info[ti]["knots"])
        this_design = np.column_stack([x_eval, sp_syn])
        other_idx = 1 - ti if len(term_info) == 2 else None
        other_design = None
        if other_idx is not None:
            other_term = term_info[other_idx]
            ref_x = other_term["ref_value"]
            ref_sp = _rcs_basis(np.array([ref_x]), other_term["knots"]).flatten()
            other_vec = np.concatenate([[ref_x], ref_sp])
            other_design = np.tile(other_vec, (m, 1))

        if ti == 0:
            main_syn = this_design if other_design is None else np.column_stack([this_design, other_design])
        else:
            main_syn = other_design if other_design is None else np.column_stack([other_design, this_design]) if other_idx == 0 else None
            if main_syn is None:
                main_syn = np.column_stack([other_design, this_design])

        if req.include_interaction and interaction_design is not None:
            a_syn = main_syn[:, :term_info[0]["design"].shape[1]]
            b_syn = main_syn[:, term_info[0]["design"].shape[1]:term_info[0]["design"].shape[1] + term_info[1]["design"].shape[1]]
            ix_syn = np.column_stack([a_syn[:, i] * b_syn[:, j]
                                       for i in range(a_syn.shape[1])
                                       for j in range(b_syn.shape[1])])
            main_syn = np.column_stack([main_syn, ix_syn])

        if cov_names:
            main_syn = np.column_stack([main_syn, np.tile(cov_means, (m, 1))])

        rel = _relative_curve(main_syn[:-1], main_syn[-1], params_full, cov_full, log_link=True)
        hr, ci_low, ci_high = rel.estimate, rel.ci_low, rel.ci_high

        curves_1d.append({
            "column": term.column,
            "x": _clean(x_syn),
            "hr": _clean(hr),
            "lower": _clean(ci_low),
            "upper": _clean(ci_high),
            "knots": [_round_sig(k) for k in term_info[ti]["knots"]],
            "ref": round(float(own_ref), 4),
        })

    surface_2d = None
    if req.include_interaction and interaction_design is not None and len(term_info) == 2:
        g = max(10, min(int(req.grid_size or 50), 100))
        xa = term_info[0]["x_raw"]
        xb = term_info[1]["x_raw"]
        a_lo, a_hi = float(np.percentile(xa, 1)), float(np.percentile(xa, 99))
        b_lo, b_hi = float(np.percentile(xb, 1)), float(np.percentile(xb, 99))
        a_grid = np.linspace(a_lo, a_hi, g)
        b_grid = np.linspace(b_lo, b_hi, g)
        A, B = np.meshgrid(a_grid, b_grid)
        a_flat = A.flatten()
        b_flat = B.flatten()
        a_basis = np.column_stack([a_flat, _rcs_basis(a_flat, term_info[0]["knots"])])
        b_basis = np.column_stack([b_flat, _rcs_basis(b_flat, term_info[1]["knots"])])
        ix_flat = np.column_stack([a_basis[:, i] * b_basis[:, j]
                                    for i in range(a_basis.shape[1])
                                    for j in range(b_basis.shape[1])])
        cov_block = np.tile(cov_means, (a_flat.size, 1)) if cov_names else np.empty((a_flat.size, 0))
        design = np.column_stack([a_basis, b_basis, ix_flat, cov_block])
        lp = design @ params_full
        ref_a = term_info[0]["ref_value"]
        ref_b = term_info[1]["ref_value"]
        ra_basis = np.column_stack([[ref_a], _rcs_basis(np.array([ref_a]), term_info[0]["knots"])])
        rb_basis = np.column_stack([[ref_b], _rcs_basis(np.array([ref_b]), term_info[1]["knots"])])
        rix = np.column_stack([ra_basis[:, i] * rb_basis[:, j]
                                for i in range(ra_basis.shape[1])
                                for j in range(rb_basis.shape[1])])
        rcov = np.tile(cov_means, (1, 1)) if cov_names else np.empty((1, 0))
        ref_design = np.column_stack([ra_basis, rb_basis, rix, rcov])
        lp_ref = float((ref_design @ params_full)[0])
        hr_flat = np.exp(lp - lp_ref)
        hr_grid = hr_flat.reshape(B.shape)

        def _gclean(mat):
            out = []
            for row in mat:
                rrow = []
                for v in row:
                    fv = float(v)
                    rrow.append(None if (np.isnan(fv) or np.isinf(fv)) else round(fv, 4))
                out.append(rrow)
            return out

        surface_2d = {
            "x_col": term_info[0]["column"],
            "y_col": term_info[1]["column"],
            "x": [round(float(v), 4) for v in a_grid],
            "y": [round(float(v), 4) for v in b_grid],
            "hr": _gclean(hr_grid),
            "ref": {term_info[0]["column"]: round(float(ref_a), 4),
                      term_info[1]["column"]: round(float(ref_b), 4)},
        }

    aic_partial = None
    try:
        aic_partial = float(getattr(cph_full, "AIC_partial_", np.nan))
        if np.isnan(aic_partial):
            aic_partial = None
    except Exception:
        logger.exception("Cox-RCS partial AIC extraction failed")

    return _add_survival_warnings({
        "n": int(n),
        "n_events": int(event.sum()),
        "concordance": float(cph_full.concordance_index_),
        "log_likelihood": log_lik_full,
        "aic": aic_partial,
        "spline_terms": [
            {
                "column": t.column,
                "n_knots": t.n_knots,
                "knots": [_round_sig(k) for k in term_info[i]["knots"]],
                "knot_positions_custom": t.knot_positions is not None,
                "ref": round(float(term_info[i]["ref_value"]), 4),
            }
            for i, t in enumerate(req.spline_terms)
        ],
        "covariates": req.covariates,
        "include_interaction": req.include_interaction,
        "coefficients": coefs,
        "nonlinearity": nonlinearity,
        "overall_association": overall_association,
        "interaction": interaction_result,
        "curves_1d": curves_1d,
        "surface_2d": surface_2d,
    }, survival_warnings, n_invalid_survival)
