"""Generate the 100 x 30 dataset used by the full regimen (REGIMEN.md).

One synthetic cohort carrying a suitable variable for every section of the
app. Shapes the wide file cannot hold (long, recurrent, multistate, external
cohort, merge partner) are derived from it by `fixtures.py`, so this single
CSV stays the only source.

Run from the repo root:
    backend/.venv/bin/python qa/full_regimen_100x30/generate_dataset.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261118
N = 100
ADMIN_CENSOR_MONTHS = 36.0
VISIT_MONTHS = 3.0
OUT = Path(__file__).with_name("dataset.csv")

COLUMNS = [
    "pid", "site", "age", "sex", "arm", "bmi", "stage", "smoke", "diabetes",
    "sbp_base", "sbp_m3", "sbp_m6", "ldl", "hdl", "crp", "egfr",
    "biomarker", "biomarker2", "instrument", "mediator",
    "qol", "admissions", "grade", "event_binary", "rater1",
    "time", "status", "cmp_status", "ic_l", "ic_r",
]

MISSING_SHARE = {"ldl": 0.08, "hdl": 0.06, "crp": 0.10, "smoke": 0.05, "sbp_m6": 0.07, "biomarker2": 0.05}


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _baseline(rng: np.random.Generator) -> pd.DataFrame:
    age = rng.normal(62, 10, N).clip(35, 88).round(1)
    bmi = rng.normal(27.5, 4.2, N).clip(17, 42).round(1)
    diabetes = rng.binomial(1, _expit(-1.6 + 0.09 * (bmi - 27.5) + 0.02 * (age - 62)))
    return pd.DataFrame({
        "pid": np.arange(1, N + 1),
        "site": rng.choice(["s1", "s2", "s3", "s4", "s5"], N),
        "age": age,
        "sex": rng.choice(["F", "M"], N, p=[0.45, 0.55]),
        "bmi": bmi,
        "stage": rng.choice(["I", "II", "III"], N, p=[0.4, 0.35, 0.25]),
        "smoke": rng.choice(["never", "former", "current"], N, p=[0.45, 0.33, 0.22]),
        "diabetes": diabetes,
    })


def _treatment(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Confounded assignment (PSM / IPTW) driven partly by an instrument (IV)."""
    instrument = rng.normal(0, 1, N).round(3)
    stage_num = df["stage"].map({"I": 0, "II": 1, "III": 2}).to_numpy()
    p_treat = _expit(-0.2 + 0.9 * instrument - 0.03 * (df["age"] - 62) + 0.5 * df["diabetes"] + 0.3 * stage_num)
    treat = rng.binomial(1, p_treat)
    mediator = (55 + 18 * treat - 0.2 * (df["age"] - 62) + rng.normal(0, 10, N)).clip(5, 100).round(1)
    return df.assign(arm=np.where(treat == 1, "treat", "control"), instrument=instrument, mediator=mediator)


def _labs(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    treat = (df["arm"] == "treat").to_numpy().astype(float)
    male = (df["sex"] == "M").to_numpy().astype(float)
    sbp_base = (128 + 0.5 * (df["age"] - 62) + rng.normal(0, 11, N)).round(1)
    return df.assign(
        sbp_base=sbp_base,
        sbp_m3=(sbp_base - 3 - 5 * treat + rng.normal(0, 6, N)).round(1),
        sbp_m6=(sbp_base - 4 - 9 * treat + rng.normal(0, 7, N)).round(1),
        ldl=(3.4 + 0.03 * (df["bmi"] - 27.5) + rng.normal(0, 0.7, N)).clip(1.2, 6.5).round(2),
        hdl=(1.35 - 0.2 * male - 0.02 * (df["bmi"] - 27.5) + rng.normal(0, 0.25, N)).clip(0.5, 2.6).round(2),
        crp=np.exp(0.6 + 0.05 * (df["bmi"] - 27.5) + rng.normal(0, 0.9, N)).round(2),
        egfr=(92 - 0.9 * (df["age"] - 62) - 6 * df["diabetes"] + rng.normal(0, 12, N)).clip(18, 125).round(1),
    )


def _outcomes(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    treat = (df["arm"] == "treat").to_numpy().astype(float)
    stage_num = df["stage"].map({"I": 0, "II": 1, "III": 2}).to_numpy()
    # Shared risk score; the U-shaped BMI term gives the RCS panels a curve to find.
    risk = (
        0.035 * (df["age"] - 62) + 0.55 * stage_num + 0.5 * df["diabetes"]
        + 0.012 * (df["bmi"] - 27.5) ** 2 - 0.6 * treat + 0.15 * np.log(df["crp"])
    ).to_numpy()
    event_binary = rng.binomial(1, _expit(-1.3 + 1.1 * risk))
    severity = 0.9 * risk + rng.logistic(0, 1, N)
    return df.assign(
        biomarker=(10 + 2.6 * risk + rng.normal(0, 2.4, N)).round(2),
        biomarker2=(5 + 1.0 * risk + rng.normal(0, 2.6, N)).round(2),
        event_binary=event_binary,
        qol=(72 - 6 * risk + 0.25 * (df["mediator"] - 60) + rng.normal(0, 8, N)).clip(10, 100).round(1),
        grade=pd.cut(severity, [-np.inf, 0.2, 1.6, np.inf], labels=["mild", "moderate", "severe"]).astype(str),
        rater1=np.where(rng.random(N) < 0.85, event_binary, 1 - event_binary),
        _risk=risk,
    )


def _survival(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    risk = df["_risk"].to_numpy()
    t_event = rng.weibull(1.3, N) * 30 * np.exp(-0.55 * risk)
    t_compete = rng.exponential(110, N)
    t_censor = np.minimum(rng.uniform(8, 60, N), ADMIN_CENSOR_MONTHS)
    time = np.minimum.reduce([t_event, t_compete, t_censor])
    cmp_status = np.where(time == t_event, 1, np.where(time == t_compete, 2, 0))
    time = np.maximum(time, 0.1).round(2)
    # Over-dispersed admission count with `time` as the exposure.
    nb_mean = (time / 12.0) * np.exp(-0.2 + 0.45 * risk)
    admissions = rng.poisson(rng.gamma(1.5, nb_mean / 1.5))
    # Interval censoring: events are only seen at scheduled visits.
    left = np.floor(time / VISIT_MONTHS) * VISIT_MONTHS
    return df.assign(
        time=time, status=(cmp_status == 1).astype(int), cmp_status=cmp_status, admissions=admissions,
        ic_l=np.where(cmp_status == 1, left, time).round(2),
        ic_r=np.where(cmp_status == 1, left + VISIT_MONTHS, np.nan),
    )


def _add_missing(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """MCAR holes plus one MAR pattern (qol missing more often in older patients)."""
    out = df.copy()
    for col, share in MISSING_SHARE.items():
        out.loc[rng.random(N) < share, col] = np.nan
    out.loc[rng.random(N) < _expit(-2.6 + 0.07 * (out["age"] - 62)), "qol"] = np.nan
    return out


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = _baseline(rng)
    df = _treatment(df, rng)
    df = _labs(df, rng)
    df = _outcomes(df, rng)
    df = _survival(df, rng)
    df = _add_missing(df, rng)
    return df[COLUMNS]


if __name__ == "__main__":
    data = build()
    if data.shape != (N, 30) or len(COLUMNS) != 30:
        raise SystemExit(f"unexpected shape {data.shape}")
    data.to_csv(OUT, index=False)
    print(f"wrote {OUT} {data.shape}")
