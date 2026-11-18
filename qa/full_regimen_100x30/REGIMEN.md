# uSTAT full regimen (100 x 30)

One dataset, one command, every section of the app. The regimen answers three
questions each time it runs:

1. **Not working:** which calls crash, are refused, or answer with an empty or wrong result?
2. **Absent:** which backend features have no screen, which screens call nothing, which routes and panels have no test?
3. **Renders:** does every tab and sub-tab open without the error boundary?

Questions 1 and 2 are automated (`run_regimen.py`). Question 3 is the browser
checklist in section 4.

## 1. Files

| File | Role |
|---|---|
| `generate_dataset.py` | Builds `dataset.csv` (fixed seed, 100 rows, 30 columns) |
| `dataset.csv` | The only data source |
| `fixtures.py` | Derives the shapes a wide file cannot hold: long, recurrent, multistate, external cohort, merge partner, scored copy, meta-analysis rows |
| `harness.py` | Case model, executor, verdict rules |
| `cases_data.py` | Data grid, Compute, clinical scores, Merge, Missing, Meta, Power, Output, System |
| `cases_tests.py` | Summary, Table 1, Tests, Correlation, ROC |
| `cases_models.py` | Regression, RCS, Threshold, Progressive adjustment, Subgroups, ML, Time series, Validation, PSM, IPTW, Causal, DCA |
| `cases_survival.py` | Kaplan-Meier, Cox family, life table, advanced survival |
| `cases_visual.py` | Charts, composites, forest builder, rendering |
| `flows.py` | Round trips where one call feeds the next (save then load, fit then save probabilities, preview then transfer) |
| `gap_audit.py` | Static audit: routes vs screens vs tests |
| `run_regimen.py` | Runs everything, writes `results.json` and `RESULTS.md` |
| `FINDINGS.md` | Hand-written reading of the latest run |

## 2. Run

```bash
backend/.venv/bin/python qa/full_regimen_100x30/generate_dataset.py
```

```bash
backend/.venv/bin/python qa/full_regimen_100x30/run_regimen.py
```

One section only (prints to the terminal, does not rewrite the reports):

```bash
backend/.venv/bin/python qa/full_regimen_100x30/run_regimen.py models survival
```

The app runs in-process through FastAPI's TestClient, so no server has to be
up. The main file goes through the real upload endpoint; derived frames are
registered directly in the session store.

## 3. Dataset

| Column | Type | Purpose |
|---|---|---|
| pid | id | must never be offered as a default predictor |
| site | categorical (5) | cluster for LMM, GEE, frailty; study unit for meta-analysis |
| age, bmi | continuous | bmi has a U-shaped relation with outcome (RCS, threshold) |
| sex | binary text (F/M) | |
| arm | binary text (control/treat), 50/50 | confounded treatment (age, diabetes, stage, instrument) |
| stage | ordinal (I/II/III) | |
| smoke | categorical (3), 6 missing | missing-category handling |
| diabetes | 0/1 | |
| sbp_base, sbp_m3, sbp_m6 | continuous, repeated; sbp_m6 4 missing | paired and repeated tests, reliability items |
| ldl, hdl, crp | continuous; 8, 2, 7 missing; crp right-skewed | nonparametric tests, Gamma GLM, imputation |
| egfr | continuous | falls with age (correlation) |
| biomarker, biomarker2 | continuous; biomarker2 4 missing | ROC, DeLong, method comparison |
| instrument | continuous | drives arm only (IV) |
| mediator | continuous | arm raises it, it raises qol (mediation) |
| qol | continuous outcome, 7 missing (MAR on age) | linear models, MNAR sensitivity |
| admissions | over-dispersed count | Poisson, NB, ZIP, ZINB with `time` as exposure |
| grade | ordinal (mild/moderate/severe) | ordinal and multinomial models |
| event_binary | 0/1, rate 0.35 | logistic family, DCA, validation |
| rater1 | 0/1 | agreement with event_binary (kappa, McNemar) |
| time, status | months, 60 events, censoring at 36 | survival |
| cmp_status | 0/1/2 (27 censored, 60 events, 13 competing) | Fine-Gray, multistate |
| ic_l, ic_r | interval censoring, ic_r blank = right-censored (40) | interval-censored model |

Dropped from the 100 x 40 walkthrough file to reach 30 columns: `htn`, `hb`,
`dose`, `cost`, `followup_years`, `rater2`, `item1` to `item4`. Their jobs
moved: exposure is `time`, Gamma runs on `crp`, reliability and factor
analysis use the SBP measurements, trend tests use `stage`.

## 4. Verdicts

| Verdict | Meaning | Action |
|---|---|---|
| PASS | expected status and the answer passes its checks | none |
| WARN | 200, but empty, carries an `error` field, or misses an expected value such as n | read the detail |
| REJECTED | 4xx where a result was expected | product gap or wrong payload; decide which |
| CRASH | 5xx or unhandled exception | always a defect |

A case may expect a refusal (`expect=(422,)`); then the refusal is the PASS.
Those cases guard rules that must hold: LMM with one row per group, PSM without
a chosen treated level, IPTW with a non 0/1 outcome, an unsupported formula function.

## 5. Coverage by section

Calls per section in the current run (400 total, 278 of 279 routes):

| Header tab | Sub-sections exercised | Calls |
|---|---|---|
| Data | upload, ingest report, grid sort and filter, kind override, decimals, dictionary, value labels, cell edit, undo and redo, audit, select cases, weight cases, split levels, reorder, rename, delete row, blank session | 29 |
| Summary | descriptive, frequency, missing, column summary, badges, sparklines, raw, weighted, normality | 12 |
| Table | grouped, ungrouped, three groups, docx, publication format and export | 7 |
| Tests | hypothesis (17), repeated (7), categorical (11), reliability, non-inferiority (3), gatekeeping (2), epidemiology (3), factor (2), Bayesian (6) | 52 |
| Correlation | matrix (3 methods), pair, partial, ordinal association, kappa, Fleiss, ICC, Bland-Altman, concordance, Deming, Passing-Bablok | 16 |
| ROC | single, manual cutoff, stratified, compare, multi compare, combined | 6 |
| Models | regression (39), RCS (8), threshold (3), progressive adjustment (3), subgroups (3), ML (5), time series (4), validation (7), survival (16), survival advanced (15) | 103 |
| PSM, IPTW | greedy, optimal with Rosenbaum, survival outcome, refusals; ATE, ATT, survival, continuous, refusal | 9 |
| Causal+ | IV, mediation, RDD, DiD, target trial, DAG, SEM, E-value | 8 |
| DCA | model, probability column, bootstrap, survival, external validation | 5 |
| Meta | OR, RR with REML and Hartung-Knapp, generic effects, bias, subgroup, regression | 6 |
| Missing | pattern, MCAR, strategy comparison, MNAR, MICE preview, apply and transfer, external imputation | 13 |
| Visual | 31 chart calls, subgroup bar, score figure, KM composite, forest builder | 37 |
| Compute | formula, 9 transforms, recode, rename, replace, find and replace, paste, dedupe, parse dates, outliers, 19 clinical scores, merge | 56 |
| Power (home screen) | 8 tests, 3 solve-for modes | 10 |
| Output, System | data export (csv, xlsx, sav, tsv), session and project round trips, docx, scripts, syntax, health, engines, code runner, legal pages | 31 |

Not called, on purpose: `POST /api/agent/run` (needs a configured LLM backend).

## 6. Browser checklist (question 3)

Automated calls do not cover the frontend's reading of each response, so open
the app and tick these. Load `dataset.csv` first.

- [ ] Header tabs open: Data, Summary, Table, Tests, Correlation, ROC, Models, PSM, IPTW, Causal+, DCA, Meta, Missing, Visual, Compute.
- [ ] Tests sub-tabs: Hypothesis, Normality, Repeated Measures, Categorical, Reliability, Non-Inferiority, Gatekeeping, Epidemiology, Factor Analysis, Bayesian Statistics.
- [ ] Summary sub-tabs: Descriptive, Weighted (survey).
- [ ] Correlation sub-tabs: Pairwise, Partial, Matrix (Heatmap and Scatter), ICC, Cohen's kappa.
- [ ] ROC modes: Single curve, Multi-curve.
- [ ] Models sub-tabs: Regression, Survival Advanced (11 methods), Restricted Cubic Spline (5 model types), Threshold, Progressive Adjustment, Subgroups, Machine Learning, Time Series, Validation (4 modes).
- [ ] Causal+ sub-tabs: IV, Mediation, Target Trial, DiD, RDD, DAG, SEM, Unmeasured Confounding.
- [ ] DCA modes: Binary Outcome, Survival / Risk Score, Ext-Val + DCA.
- [ ] Missing sub-tabs: Overview, Data Cleaning, Reference Imputation, MNAR Sensitivity.
- [ ] Visual sub-tabs: Models & Diagnostics (Polynomial, LMM, GLM, Diagnostic Plots), Added Predictive Value, Charts, Subgroup Bar Chart, Score Figure, KM Composite, Forest plot.
- [ ] Compute sub-tabs: New Columns (Formula, Transform, Recode, Clinical), Join a File.
- [ ] Home screen: Power Analysis, Recent work.
- [ ] No "This panel hit an error" anywhere; browser console shows no errors.
- [ ] For each sub-tab, run the matching case from section 5 with the same variables and compare n and direction with `results.json`.

## 7. Adding a case

Add one line to the matching `cases_*.py`:

```python
post("REG-36", "Models", "regression", "/api/models/gamma",
     {"session_id": "@main", "outcome": "crp", "predictors": ["age"]}, need=("aic",))
```

`need` lists keys that must exist and be finite; `check` takes a function for
anything else; `expect` lists the statuses that count as correct. Use
`"@scratch"` for anything that changes data.
