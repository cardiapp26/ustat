# Findings, full regimen (2026-11-18)

Data: `dataset.csv` (100 x 30). Method: 400 calls through the in-process app
(`run_regimen.py`), a static audit of routes against screens and tests
(`gap_audit.py`), and a browser pass that opened every header tab and sub-tab.
A1 was fixed the same day (see below); nothing else in the app was changed.

Totals at first run: 397 PASS, 3 REJECTED, 0 WARN, 0 CRASH; after the A1 fix: 398 PASS, 2 REJECTED. 278 of 279 backend routes exercised.
Browser pass: 15 header tabs and 59 sub-tabs or modes opened (all except Visual, Forest plot), no error boundary, no console errors.

What the browser pass did not do: it opened each screen but ran an analysis in
only one of them (Correlation matrix). Whether each panel reads its response
correctly is still the checklist in `REGIMEN.md` section 6.

## A. Not working

### A1. Scatter matrix stays empty when a selected column has a missing value (defect, user-facing, FIXED)

- Where: Correlation, Matrix, display "Scatter".
- Seen: with `age`, `crp`, `bmi` selected the panel says "Matrix computed. Scatter view active." and draws nothing. The request `GET /api/stats/{sid}/raw?columns=age,crp,bmi` returns 400 "The test produced a non-finite statistic (NaN or Inf)...". With only complete columns (`age`) it returns 200.
- Cause: `backend/routers/stats/descriptive.py`, `get_raw_columns`: `df[col].where(df[col].notna(), other=None)` leaves NaN in a float column, and the JSON guard turns NaN into a 400. The frontend swallows the failure (`CorrelationPanel.tsx`, `fetchRaw`: `.catch(() => {})`), so the user gets no message.
- Reach: any numeric column with at least one blank; 8 of the 30 columns here.
- No backend test mentioned this route.
- Case: SUM-08.
- Fix: `get_raw_columns` now sends blanks and infinities as null (`backend/tests/test_fix_raw_columns_missing.py`), and the panel shows "Scatter data could not be loaded: ..." instead of the idle text when the fetch fails (test in `CorrelationPanel.test.tsx`). Checked in the browser: `age`, `crp`, `bmi` draw a 3 x 3 matrix, `crp` carrying 7 nulls.

### A2. Nomogram refuses any categorical predictor with a misleading message (defect, not user-facing today)

- `POST /api/nomogram/build` with predictors `age, stage, diabetes, arm, bmi` returns 400 "Insufficient valid data: 0 rows". The same call with numeric predictors only passes (REG-16b), and the Cox form passes (REG-16c).
- Cause: `backend/routers/nomogram.py` coerces every predictor with `pd.to_numeric(errors="coerce")`, so a text column becomes all NaN and every row is dropped. No dummy coding, and the message blames the data.
- Also in the same file: the Cox form finds its time column by name (`time` or `<event>_time`) instead of taking it as a parameter.
- No screen calls this endpoint (see B1), so users cannot hit it yet.
- Case: REG-16.

### A3. Stata export is not offered (absent format, not a defect)

- `GET /api/sessions/{sid}/export?fmt=dta` returns 422; formats are csv, tsv, xlsx, sav. Listed here only because the case exists; drop OUT-04b if Stata is out of scope.

### A4. Small things noticed while fixing my own payloads

| Where | Seen |
|---|---|
| `POST /api/charts/facet`, kind boxplot | A non-numeric `x` is reported as "No rows remain after dropping missing values in 'stage'", naming the facet column, which has no missing values. The real cause is that boxplot facets need a numeric `x`. |
| Compute, formula | `LN(crp)` is refused ("Function 'LN' is not supported") while the Transform tab calls the same operation `ln`. `LOG(crp)` works. |
| `App.tsx` | `activeTab === "power"` renders PowerPanel, but no header tab has id `power`. Power analysis is reachable only from the home screen, so that branch is dead unless a saved Power analysis is restored. |
| Session filter vs recode | Two condition vocabularies: Select Cases uses `{column, operator: "gte", value}`, Recode uses `{col, op: ">=", val}`, target-trial eligibility uses `{column, op: "gte", value}`. |

## B. Absent

### B1. Backend features with no screen

Each of these has a working endpoint (PASS in this run) and, for most, a client
function in `frontend/src/api.ts`, but no component calls it. Several are
advertised in the manual, the help modal or the command palette.

| Feature | Endpoint | Advertised in | Note |
|---|---|---|---|
| Stepwise selection | `/api/models/stepwise` | MANUAL.md ("Models, Regression"), HelpModal, command palette | palette entry opens Models, where no stepwise option exists |
| GEE | `/api/models/gee` | MANUAL.md, HelpModal, command palette | same |
| Cox time-varying | `/api/models/survival/cox_tv` | HelpModal, command palette | not among the 11 survival methods |
| Life table | `/api/models/survival/life_table` | earlier test plan | no client function either |
| Equivalence (TOST) | `/api/stats/tost` | | not in the Hypothesis test list |
| Fleiss' kappa | `/api/stats/fleiss_kappa` | MANUAL.md ("Tests, Reliability"), command palette | Reliability shows Cronbach only; Correlation shows Cohen only |
| Deming, Passing-Bablok, concordance | `/api/agreement/deming`, `/passing_bablok`, `/concordance` | MANUAL.md ("Agreement, via search") | no Agreement screen |
| Bland-Altman (standalone) | `/api/agreement/bland_altman` | MANUAL.md | a Bland-Altman plot does appear inside the ICC result; the standalone endpoint is unused |
| Nomogram | `/api/nomogram/build` | | see A2 |
| Joint model | `/api/survival_advanced/joint_model` | README | not among the survival methods |
| Summary measures (AUC, peak, slope per subject) | `/api/summary_measures/compute` | | no client function |
| Model comparison, nested LR test | `/api/model_compare/compare_models`, `/nested_lr_test` | | |
| Calibration plot (standalone), Hosmer-Lemeshow (standalone) | `/api/decision_curve/calibration`, `/hosmer_lemeshow` | | HL is shown inside the logistic result |
| Cox, logistic, linear full diagnostics | `/api/model_diagnostics/cox_diagnostics`, `/logistic_diagnostics`, `/api/diagnostics/linear_full` | command palette ("Schoenfeld residuals") | the Cox screen shows the PH test from the Cox response; residual diagnostics have no screen |
| ML feature importance (standalone) | `/api/ml/feature_importance` | | |
| Missing pattern (standalone) | `/api/missing_data/pattern` | | |
| External imputation, apply step | `/api/missing_data/external_impute_apply` | | screen uses preview then transfer |
| MICE apply | `/api/survival_advanced/mice` | | screen uses preview then transfer |
| Scatter matrix and figure rendering on the server | `/api/charts/splom`, `/api/charts/render` | | screen builds the matrix client-side from `/raw` (A1) |
| Forest chart endpoint | `/api/charts/forest` | | Forest builder draws client-side |
| Table 1 docx, figure caption, method appendix | `/api/pub_export/table_docx`, `/figure_caption`, `/method_appendix` | | |
| Audit trail, ingest report | `/api/sessions/{sid}/audit`, `/api/upload/{sid}/ingest_report` | | client functions exist, unused |

Duplicated endpoints, one of each pair unused: `/api/missing_data/mnar_sensitivity`
(screen uses `/api/models/mnar_sensitivity`); `/api/model_diagnostics/causal_sensitivity`
and `/api/survival_advanced/causal_sensitivity` (screen uses `/api/models/causal_sensitivity`);
`/api/model_diagnostics/missing_data_sensitivity`.

The full generated lists are in `RESULTS.md` under "backend routes with no
frontend reference" (8 routes) and "client functions in api.ts that no screen
calls" (31 functions). `getDescriptive`, `getCorrelation` and `loadSession` in
that list are superseded helpers, not missing features.

### B2. Screens that call nothing

None. Every `/api/...` reference in non-test frontend source matches a backend route.

### B3. Routes no backend test mentions (46)

Full list in `RESULTS.md`. Grouped:

| Area | Routes |
|---|---|
| Clinical calculators | 13 of 19: bmi, bsa, map, egfr, qtc, tc_hdl_ratio, chadsva, chadsvasc, hasbled, grace, maggic, timi_nstemi, timi_stemi |
| Compute | add_row, delete_columns, drop_missing, duplicate_column, paste, paste_cells, paste_column, column_values |
| Epidemiology | rate_ratio, direct_standardisation, indirect_standardisation (all three) |
| Sensitivity | both mnar_sensitivity routes, missing_data_sensitivity |
| Validation | nri_idi, survival external_validation, integrated_extval_dca |
| Survival advanced | joint_model, ml_survival_benchmark |
| Stats | sparklines, roc_multi_compare (raw is covered since the A1 fix) |
| Charts | splom |
| Export | export/xlsx, table_docx, pub_tables/export, figure_caption |
| Other | sessions/blank, code/run, code/status, legal pages |

The check is textual (does any file under `backend/tests` contain the route's
path), so a route tested only through a service function is listed too. This
regimen now calls all of them except `agent/run`.

### B4. Panels with no test file

None. All 44 `*Panel.tsx` components have a matching `.test.tsx`.

### B5. Not covered by this regimen

- `POST /api/agent/run`: needs an LLM backend.
- `POST /api/code/run`: answers 503 unless `ENABLE_CODE_RUNNER=1`; the regimen accepts that as correct.
- Numerical correctness: only n and structure are checked here. Reference comparisons live in `qa/models_audit_30x50` and `qa/statistical_audit_200x20`.
- In-browser engines (Pyodide, webR) and the desktop build.

## C. Suggested order

1. A1: done.
2. B1, advertised but absent: Stepwise, GEE, Cox time-varying, Fleiss' kappa, agreement methods. Either add the screen or remove the palette, help and manual entries.
3. A2: dummy-code categorical predictors in the nomogram or refuse them by name.
4. B3: add tests for epidemiology and the 13 clinical calculators first; they are pure formulas and cheap to pin.
5. Delete the duplicated sensitivity routes after confirming nothing external calls them.
