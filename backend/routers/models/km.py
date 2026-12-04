"""Kaplan-Meier curves, log-rank tests and median follow-up."""
from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from services.impute import apply_imputation
from services.km_median_ci import km_median_ci

from .survival_common import (
    _add_survival_warnings,
    _drop_invalid_survival_rows,
    _get_df,
    _safe_float,
)

router = APIRouter()


_MIN_AT_RISK = 10  # below this, a landmark estimate is flagged unreliable


def _surv_at(kmf: KaplanMeierFitter, t: float,
             durations: Optional[pd.Series] = None) -> dict:
    """Survival estimate (+ 95% CI) at an exact time point.

    Used for landmark statements like 'estimated 5-year survival was 77%'.
    The CI is read from lifelines' confidence_interval_survival_function_,
    stepped to the last event time at or before t. When ``durations`` is
    given, also reports n-at-risk and a ``reliable`` flag — False when t
    exceeds the longest follow-up or fewer than _MIN_AT_RISK remain, which
    is the guard against over-reading the tail (e.g. a '5-year' estimate
    when only 3 patients are still at risk).
    """
    out: dict = {"time": _safe_float(t), "survival": None, "ci_low": None,
                 "ci_high": None, "n_at_risk": None, "reliable": None}
    try:
        out["survival"] = _safe_float(float(kmf.survival_function_at_times(t).iloc[0]))
    except Exception:
        return out
    try:
        ci = kmf.confidence_interval_survival_function_
        sub = ci[ci.index <= t]
        row = sub.iloc[-1] if len(sub) else ci.iloc[0]
        out["ci_low"] = _safe_float(float(row.iloc[0]))
        out["ci_high"] = _safe_float(float(row.iloc[1]))
    except Exception:
        pass
    if durations is not None:
        d = durations.dropna().astype(float)
        n_risk = int((d >= float(t)).sum())
        tmax = float(d.max()) if len(d) else 0.0
        out["n_at_risk"] = n_risk
        out["reliable"] = bool(t <= tmax and n_risk >= _MIN_AT_RISK)
    return out


def _median_follow_up(time: pd.Series, event: pd.Series) -> Optional[dict]:
    """Median follow-up via reverse Kaplan–Meier (flip the event indicator).

    The naive median of observed times underestimates potential follow-up
    because deaths truncate it. Reverse KM treats censoring as the 'event'
    and estimates the censoring (= follow-up) distribution.

    The quantile is read off by **linear interpolation** of the curve
    crossing — matching R's ``quantile.survfit`` (the convention used in
    most clinical papers) rather than lifelines' step ``.percentile``
    (smallest t with S(t) ≤ p), which runs a few days higher. Returns
    median + IQR in the duration unit.
    """
    t = pd.to_numeric(time, errors="coerce")
    e = pd.to_numeric(event, errors="coerce")
    m = t.notna() & e.notna()
    t = t[m].astype(float)
    e = e[m].astype(int)
    if len(t) < 2 or e.nunique() < 1:
        return None
    try:
        kmf = KaplanMeierFitter().fit(t, event_observed=(1 - e))
    except Exception:
        logger.exception("Reverse-KM median follow-up failed")
        return None

    try:
        S = kmf.survival_function_.values.ravel().astype(float)
        T = kmf.survival_function_.index.values.astype(float)
        return {"median": _safe_float(_km_step_quantile(T, S, 0.50)),
                "q1": _safe_float(_km_step_quantile(T, S, 0.75)),   # 25th pct of follow-up
                "q3": _safe_float(_km_step_quantile(T, S, 0.25))}   # 75th pct of follow-up
    except Exception:
        logger.exception("Reverse-KM quantile failed")
        return None


def _km_step_quantile(times: np.ndarray, surv: np.ndarray, p: float) -> Optional[float]:
    """Time at which a KM step curve reaches survival `p` (R quantile.survfit).

    The first time with S(t) <= p; when the curve sits exactly on p over an
    interval, the midpoint of that interval. None when the curve never comes
    down to p ("not reached"), which linear interpolation used to hide by
    clamping to the nearest end of the curve.
    """
    tol = 1e-9
    at_or_below = np.flatnonzero(surv <= p + tol)
    if at_or_below.size == 0:
        return None
    first = int(at_or_below[0])
    if abs(surv[first] - p) > tol:
        return float(times[first])
    below = np.flatnonzero(surv < p - tol)
    if below.size == 0:
        return float(times[first])
    return float((times[first] + times[int(below[0])]) / 2.0)


def _sorted_groups(series: pd.Series) -> list:
    """Stable group order for KM curves / at-risk rows / legend.

    Sort by the underlying value code (1, 2, 3 …) numerically when every group
    is numeric-coercible, else lexicographically. Without this, groups follow
    their order of appearance in the data, so the curves/legend/at-risk rows
    come out scrambled relative to the value labels (1=<100, 2=100–130, 3=>130).
    """
    vals = list(pd.Series(series).dropna().unique())
    try:
        return sorted(vals, key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(vals, key=str)


def _km_fit_groups(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    group_col: Optional[str],
    survival_times: Optional[List[float]] = None,
    risk_times: Optional[List[float]] = None,
    include_censors: bool = False,
) -> list:
    groups = _sorted_groups(df[group_col]) if group_col else [None]
    results = []
    for grp in groups:
        subset = df[df[group_col] == grp] if group_col else df
        kmf = KaplanMeierFitter()
        try:
            kmf.fit(
                subset[duration_col].astype(float),
                subset[event_col].astype(int),
                label=str(grp) if grp is not None else "All",
            )
        except Exception as exc:
            logger.exception("KM fitting failed")
            raise HTTPException(status_code=400, detail=f"KM fitting error: {exc}")
        sf = kmf.survival_function_.reset_index()
        sf.columns = ["time", "survival"]
        curve = [
            {"time": _safe_float(row["time"]), "survival": _safe_float(row["survival"])}
            for _, row in sf.iterrows()
        ]
        med_low, med_high = km_median_ci(kmf)
        row_out = {
            "group": str(grp) if grp is not None else "All",
            "n": int(len(subset)),
            "events": int(subset[event_col].sum()),
            "median_survival": _safe_float(kmf.median_survival_time_),
            "median_survival_ci_low": _safe_float(med_low),
            "median_survival_ci_high": _safe_float(med_high),
            "curve": curve,
        }
        if survival_times:
            _dur = subset[duration_col].astype(float)
            row_out["survival_at"] = [_surv_at(kmf, float(t), _dur) for t in survival_times]
        if risk_times:
            # Standard number-at-risk: subjects with follow-up ≥ t (at risk
            # at the start of the interval beginning at t).
            dur = subset[duration_col].astype(float)
            row_out["at_risk"] = [int((dur >= float(t)).sum()) for t in risk_times]
        if include_censors:
            # Censoring tick marks: time + the step survival value there, so
            # the frontend can drop a '+' on the curve at each censoring.
            cens_t = subset.loc[subset[event_col].astype(int) == 0, duration_col].astype(float)
            cens_t = sorted(set(round(float(t), 4) for t in cens_t.dropna()))
            if cens_t:
                try:
                    ys = kmf.survival_function_at_times(cens_t)
                    row_out["censors"] = [
                        {"time": _safe_float(t), "survival": _safe_float(float(ys.iloc[k]))}
                        for k, t in enumerate(cens_t)
                    ]
                except Exception:
                    logger.exception("Censor-point survival lookup failed")
        results.append(row_out)
    return results


def _km_pairwise(df: pd.DataFrame, duration_col: str, event_col: str,
                 group_col: str, correction: str = "none") -> Optional[dict]:
    """All pairwise log-rank comparisons, optionally multiplicity-adjusted.

    Lets the user state which specific group pair drives an overall
    difference (e.g. '<100 vs 100–130, p=0.003').
    """
    from itertools import combinations
    groups = _sorted_groups(df[group_col])
    if len(groups) < 3:
        return None  # pairwise only meaningful with ≥3 groups
    comparisons = []
    pvals: list[float] = []
    for a, b in combinations(groups, 2):
        ga = df[df[group_col] == a]
        gb = df[df[group_col] == b]
        try:
            lr = logrank_test(
                ga[duration_col], gb[duration_col],
                event_observed_A=ga[event_col].astype(int),
                event_observed_B=gb[event_col].astype(int),
            )
            p = float(lr.p_value)
        except Exception:
            logger.exception("Pairwise log-rank failed for %s vs %s", a, b)
            p = float("nan")
        comparisons.append({"group_a": str(a), "group_b": str(b), "p": _safe_float(p)})
        pvals.append(p)
    if correction and correction != "none" and any(np.isfinite(pvals)):
        try:
            from statsmodels.stats.multitest import multipletests
            method = {"bonferroni": "bonferroni", "holm": "holm", "bh": "fdr_bh"}.get(correction, "bonferroni")
            finite_idx = [i for i, p in enumerate(pvals) if np.isfinite(p)]
            _, padj, _, _ = multipletests([pvals[i] for i in finite_idx], method=method)
            for j, i in enumerate(finite_idx):
                comparisons[i]["p_adj"] = _safe_float(padj[j])
        except Exception:
            logger.exception("Pairwise multiplicity correction failed")
    return {"correction": correction, "comparisons": comparisons}


def _km_logrank(df: pd.DataFrame, duration_col: str, event_col: str, group_col: str) -> Optional[dict]:
    groups = _sorted_groups(df[group_col])
    if len(groups) < 2:
        return None
    try:
        if len(groups) == 2:
            g0 = df[df[group_col] == groups[0]]
            g1 = df[df[group_col] == groups[1]]
            lr = logrank_test(
                g0[duration_col], g1[duration_col],
                event_observed_A=g0[event_col].astype(int),
                event_observed_B=g1[event_col].astype(int),
            )
            # χ² and df travel with p: journals cite "log-rank χ²(1) = 0.70,
            # p = 0.40", and p alone cannot be checked for consistency.
            return {
                "test": "Log-rank",
                "chi2": _safe_float(lr.test_statistic),
                "df": 1,
                "p": _safe_float(lr.p_value),
            }
        else:
            lr = multivariate_logrank_test(df[duration_col], df[group_col], df[event_col].astype(int))
            return {
                "test": "Log-rank (multivariate)",
                "chi2": _safe_float(lr.test_statistic),
                "df": len(groups) - 1,
                "p": _safe_float(lr.p_value),
            }
    except Exception:
        logger.exception("KM logrank test failed")
        return None


# ── Kaplan-Meier ───────────────────────────────────────────────────────────────

class KMRequest(BaseModel):
    session_id: str
    duration_col: str
    event_col: str
    group_col: Optional[str] = None
    stratify_col: Optional[str] = None
    imputation: Optional[str] = "listwise"
    # Landmark survival probabilities at these time points (Duration unit),
    # e.g. [1825] for 5-year survival on a days-coded column.
    survival_times: Optional[List[float]] = None
    # Pairwise log-rank comparisons (≥3 groups) + multiplicity correction.
    pairwise: bool = False
    pairwise_correction: str = "none"  # none | bonferroni | holm | bh
    # Number-at-risk table: subjects still at risk per group at these times
    # (typically the x-axis ticks), for the journal-style risk table.
    risk_times: Optional[List[float]] = None
    # Censoring tick marks per group (time + survival value at that time).
    include_censors: bool = False


@router.post("/survival/km")
def kaplan_meier(req: KMRequest):
    df_full = _get_df(req.session_id)
    n_total = len(df_full)

    missing_req = [c for c in (req.duration_col, req.event_col) if c not in df_full.columns]
    if missing_req:
        raise HTTPException(status_code=400, detail=f"Columns not found: {missing_req}")

    df_full = df_full.copy()
    df_full[req.duration_col] = pd.to_numeric(df_full[req.duration_col], errors="coerce")
    df_full[req.event_col] = pd.to_numeric(df_full[req.event_col], errors="coerce")

    split_cols = [c for c in dict.fromkeys([req.group_col, req.stratify_col]) if c]
    missing_split = [c for c in split_cols if c not in df_full.columns]
    if missing_split:
        raise HTTPException(status_code=422, detail=f"Columns not found: {missing_split}")

    km_cols = [req.duration_col, req.event_col]
    df = apply_imputation(df_full, km_cols, req.imputation)
    df, survival_warnings, n_invalid_survival = _drop_invalid_survival_rows(df, req.duration_col, req.event_col)
    # A row with no group belongs to no curve. Left in, lifelines counted the
    # missing values as one more group, so the log-rank p came from the wrong
    # degrees of freedom while the response still reported groups - 1.
    if split_cols:
        df = df.dropna(subset=split_cols)
    n_excluded = n_total - len(df)

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="No valid rows after coercing duration/event columns to numeric. Check that both columns contain numbers.")

    event_vals = sorted(df[req.event_col].dropna().unique())
    if set(event_vals) - {0, 1, 0.0, 1.0}:
        raise HTTPException(status_code=422, detail=f"Event column must be binary 0/1 (0=censored, 1=event). Found: {event_vals[:10]}")

    if req.stratify_col:
        strata_vals = sorted(df[req.stratify_col].dropna().unique(), key=lambda x: (isinstance(x, str), x))
        strata_out = []
        for sv in strata_vals:
            sub = df[df[req.stratify_col] == sv].copy()
            if len(sub) == 0:
                continue
            grp_results = _km_fit_groups(sub, req.duration_col, req.event_col, req.group_col, req.survival_times, req.risk_times, req.include_censors)
            lr = _km_logrank(sub, req.duration_col, req.event_col, req.group_col) if req.group_col else None
            strata_out.append({"label": str(sv), "n": int(len(sub)), "groups": grp_results, "logrank": lr})
        return _add_survival_warnings({
            "model": "Kaplan-Meier",
            "strata": strata_out,
            "stratify_col": req.stratify_col,
            "n_total": n_total,
            "n_excluded": n_excluded,
            "imputation": req.imputation,
        }, survival_warnings, n_invalid_survival)

    results = _km_fit_groups(df, req.duration_col, req.event_col, req.group_col, req.survival_times, req.risk_times, req.include_censors)
    logrank = _km_logrank(df, req.duration_col, req.event_col, req.group_col) if req.group_col else None
    pairwise = (
        _km_pairwise(df, req.duration_col, req.event_col, req.group_col, req.pairwise_correction)
        if (req.pairwise and req.group_col) else None
    )

    return _add_survival_warnings({
        "model": "Kaplan-Meier",
        "groups": results,
        "logrank": logrank,
        "pairwise": pairwise,
        "survival_times": req.survival_times or [],
        "risk_times": req.risk_times or [],
        "median_follow_up": _median_follow_up(df[req.duration_col], df[req.event_col]),
        "n_total": n_total,
        "n_excluded": n_excluded,
        "imputation": req.imputation,
    }, survival_warnings, n_invalid_survival)
