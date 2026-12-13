<div align="center">

<img src="frontend/public/logo.png" alt="uSTAT logo" width="120" />

# uSTAT — Statistical Analysis Platform

**Free clinical biostatistics platform (SPSS / R / Stata alternative) — web, in-browser (webR / Pyodide), and desktop.**

[![Live](https://img.shields.io/badge/live-ustat.drtr.uk-4f46e5?style=flat-square)](https://ustat.drtr.uk)
[![Latest release](https://img.shields.io/github/v/release/cardiapp26/ustat?style=flat-square&color=4f46e5)](https://github.com/cardiapp26/ustat/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21610852.svg)](https://doi.org/10.5281/zenodo.21610852)
[![CI](https://github.com/cardiapp26/ustat/actions/workflows/ci.yml/badge.svg)](https://github.com/cardiapp26/ustat/actions/workflows/ci.yml)
[![Security scan](https://img.shields.io/badge/CI-bandit%20%2B%20pip--audit%20%2B%20semgrep-22c55e?style=flat-square)](.github/workflows/security-scan.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0ea5e9?style=flat-square)](LICENSE)
[![No medical device](https://img.shields.io/badge/not-a%20medical%20device-dc2626?style=flat-square)](frontend/public/terms.html)

</div>

uSTAT is a free, open-source clinical biostatistics platform built for clinicians,
biostatisticians, and medical researchers. Upload a `CSV`, `Excel`, `SPSS (.sav)`,
`SAS (.sas7bdat)`, `Stata (.dta)`, or `.ustat` project file and run **100+ analyses** —
from baseline Table 1 and hypothesis testing to advanced survival modeling,
restricted cubic splines, causal inference, missing-data sensitivity, external
validation, meta-analysis, and decision curve analysis — with zero coding required.

Every analysis maps to peer-reviewed open-source libraries (`scipy`, `statsmodels`,
`lifelines`, `scikit-learn`, `semopy`, and R packages via webR) — no black-box
estimators. By default, computation runs server-side in RAM (never written to disk,
discarded after 30 minutes of inactivity). You can also run supported analyses
**locally in your browser** (R via webR or Python via Pyodide) or install the
**offline desktop app** for macOS, Windows, and Linux. Every output records which
runtime and engine produced it and can be exported as a reproducible Python or R
replay script.

> ⚠️ **Not a medical device.** uSTAT has **not yet been validated through
> peer-reviewed publications**. Independent validation against SPSS, R, and
> Stata is ongoing. Verify any clinically or scientifically important result
> against an established statistics package before reporting.

---

## Table of contents

- [Screenshots](#screenshots)
- [Ways to run (Web, Desktop & Local Engines)](#ways-to-run-web-desktop--local-engines)
- [Features](#features)
- [Quick start](#quick-start-end-user)
- [Statistical pipeline (worked example)](#statistical-pipeline-worked-example)
- [Local development](#local-development)
- [Self-hosting](#self-hosting)
- [Architecture](#architecture)
- [Statistical methods & references](#statistical-methods--references)
- [Security & privacy](#security--privacy)
- [Code-execution sandbox](#code-execution-sandbox)
- [Contributing](#contributing)
- [Citation](#citation)
- [License & attribution](#license--attribution)

---

## Screenshots

*All screenshots below are generated from a 100% synthetic clinical cohort dataset.*

### Baseline Table 1 — automatic per-group normality, test selection & SMD

![Table 1 baseline characteristics with per-group normality badges, p-values, and standardized mean differences](docs/screenshots/03-table1.png)

### Multivariable Cox Restricted Cubic Splines (RCS) — nonlinear dose-response

![Multivariable Cox-RCS dose-response curve showing adjusted vs crude hazard ratios, 95% CI ribbon, knot AIC comparison, and distribution overlay](docs/screenshots/05-rcs-curve.png)

### Propensity Score Matching (PSM) — Love plot & covariate balance

![Propensity Score Matching Love plot comparing standardized mean differences before and after matching across seven clinical covariates](docs/screenshots/07-psm-balance.png)

### ROC Curve & Diagnostic Accuracy — Youden cutoff, CI & automated prose

![ROC curve analysis with step plot, AUC and 95% CI box, optimal Youden cutoff annotation, publication-ready results paragraph, and diagnostic metrics](docs/screenshots/06-roc-curve.png)

### Multivariable Regression & Model Diagnostics

![Multivariable logistic regression showing contextual guidance cards, provenance line, model fit indices, Hosmer-Lemeshow calibration, and classification summary](docs/screenshots/04-logistic-regression.png)

<details>
<summary><strong>More screenshots: Welcome screen &amp; Spreadsheet Data Editor</strong></summary>

#### Welcome screen — Python / R (webR) engine selector, upload & Power Analysis

![uSTAT welcome screen with Python and R (webR) engine selector, file upload dropzone, and Power Analysis launcher](docs/screenshots/01-welcome.png)

#### Data editor — auto-typed columns, range summaries, outlier flags & Data Dictionary

![uSTAT spreadsheet data grid showing typed column badges, value ranges, outlier warning indicator, and cleaning toolbar](docs/screenshots/02-data-grid.png)

</details>

---

## Ways to run (Web, Desktop & Local Engines)

- **Live web app:** **<https://ustat.drtr.uk>** — open in Chrome, Firefox, Safari, or Edge; no account required. When installed as a PWA in Chrome/Edge, `.sav`, `.xlsx`, `.xls`, and `.csv` files can be opened directly from Finder / Explorer *Open With*.
- **Desktop app (fully offline):** Installers for **macOS** (Apple Silicon `aarch64.dmg` and Intel `x64.dmg`), **Windows** (`x64-setup.exe` / `.msi`), and **Linux** (`.deb` / `.rpm`) are published on **[GitHub Releases](https://github.com/cardiapp26/ustat/releases/latest)**. The desktop app bundles the full statistics backend locally on your computer with signed automatic updates — no data ever leaves your machine.
- **In-browser engines (webR & Pyodide):** Choose R-based or Python-based local computation on the welcome screen for supported analyses; every result stamps its runtime and engine version.
- **Guides:** See **[USAGE.md](USAGE.md)** for a step-by-step walkthrough and **[MANUAL.md](MANUAL.md)** for the complete tab-by-tab reference (also structured for AI assistants).

Operated by **Dr. Yusuf Hoşoğlu** (Editor) & **Dr. Ayşe Hoşoğlu** (Associate Editor).
General contact: [adycovs@gmail.com](mailto:adycovs@gmail.com)
Vulnerability disclosure: [adycovs@gmail.com](mailto:adycovs@gmail.com?subject=%5BuSTAT-security%5D) (prefix subject with `[uSTAT-security]`) · RFC 9116 contact at `/.well-known/security.txt`.

---

## Features

| Area                          | What you can do |
|-------------------------------|-----------------|
| **Data I/O & projects**       | CSV, Excel (`.xlsx` / `.xls`), SPSS (`.sav` import & export), SAS (`.sas7bdat`), Stata (`.dta`), `.ustat` project files (data + settings + stamped results + replay scripts), legacy JSON sessions |
| **Cleaning & dictionary**     | Data Dictionary (variable/value labels, declared missing codes e.g. `99`/`999`, explicit ordinal category order), join/merge datasets, rename, recode, deduplicate, fill blanks (mean / median / MICE / case number), filter & Select Cases, Weight Cases, Split File, Ctrl+V paste from Excel/CSV |
| **Descriptive & normality**   | Mean / SD / median / IQR / geometric mean, weighted (survey) descriptives, dedicated **Normality** suite (Shapiro-Wilk, Anderson-Darling, Lilliefors KS, D'Agostino-Pearson K², Jarque-Bera, skewness/kurtosis SE, R-style Q-Q plots, joint verdict), Raincloud / violin / box / histogram plots |
| **Hypothesis tests**          | Student / Welch t-test, one- & two-way ANOVA (model-based EMMs, simple effects, Tukey / Games-Howell / Dunnett), ANCOVA, repeated-measures & mixed ANOVA, Mann-Whitney, Wilcoxon, Kruskal-Wallis, Friedman, Jonckheere-Terpstra, multistage gatekeeping (truncated Hochberg/Holm), non-inferiority & TOST equivalence |
| **Categorical & agreement**   | Pearson χ², Fisher's exact, Fisher-Freeman-Halton (r × c), McNemar, Cochran's Q, Mantel-Haenszel, Cochran-Armitage trend, Bland-Altman, Deming, Passing-Bablok, Lin's CCC, Cronbach's α, McDonald's ω, ICC, Cohen's κ, Fleiss' κ |
| **Correlation & structure**   | Pearson, Spearman, Kendall, **partial correlation**, correlation matrix & heatmap, **Exploratory Factor Analysis & PCA** (KMO, Bartlett, Varimax / Promax), **Bayesian statistics** (JZS Bayes factors for t-test, correlation, regression) |
| **Regression**                | Linear (with HC3 robust SE), logistic + **Firth penalized logistic**, OR tables, multinomial, ordinal (with Brant test), Poisson / quasi-Poisson / NB, Gamma, GEE, LMM, **Restricted Cubic Splines** (linear / logistic / Poisson / Cox + interactions + nadir & absolute risk), **Threshold (two-piecewise)** regression, **Progressive adjustment**, **Subgroup analysis** (P for interaction) |
| **Survival (advanced)**       | Kaplan-Meier + log-rank (stratified & scan), Cox PH (linear, RCS, time-varying, time-horizon HR), Fine-Gray competing risks, RMST, Landmark + dynamic prediction, Recurrent events (LWYY), Interval-censored, Shared frailty, Multistate illness-death, Joint longitudinal-survival (two-stage) |
| **Validation & prediction**   | Internal bootstrap optimism & external validation (C-index, calibration slope/intercept, IPCW Integrated Brier Score, time-dependent AUC, transportability diagnostics), ROC + pairwise DeLong + combined models, NRI / IDI, calibration + Hosmer-Lemeshow, **Decision Curve Analysis** (binary & survival modes, standardized net benefit, interventions avoided) |
| **Causal inference**          | **PSM** (greedy/optimal, logit caliper, Crump trimming, Austin 2011 Love plot, Rosenbaum bounds), **IPTW** (ATE / ATT / overlap + weighted GLM/Cox), **Causal+** (IV / 2SLS, mediation, SEM / path analysis, target trial, DiD, RDD, DAG), E-value & quantitative bias analysis |
| **Missing data**              | Missingness pattern heatmap, Little's MCAR test, MICE multiple imputation with Rubin's rules pooling, delta-adjustment MNAR sensitivity analysis |
| **Tables, figures & replay**  | Publication-ready Table 1 (per-group normality, SMD, AMA format, Word / Excel export), **journal-ready figure exporter** (89 / 120 / 183 mm column widths, embedded print DPI up to 600 DPI, `theme_pubr`, publication palettes, greyscale bar hatching), Forest Plot builder, stale-result guards, Methods appendix DOCX, runnable Python & R replay scripts |
| **Power & meta-analysis**     | Power & sample size with attrition adjustment (t-test, ANOVA, proportions, correlation, χ², logistic, Cox / log-rank), full meta-analysis (fixed & random effects with DL / Paule-Mandel / REML τ², Hartung-Knapp CI, prediction interval, subgroup, meta-regression, Egger / Begg / funnel / trim-and-fill) |
| **Time series & ML**          | ARIMA / SARIMA (auto-AIC & manual), STL / classical decomposition, ADF + KPSS stationarity with ACF/PACF; Random Forest & Gradient Boosting with out-of-fold CV & permutation importance *(marked exploratory / under development)* |
| **Clinical calculators**      | CHA₂DS₂-VASc, HAS-BLED, GRACE, TIMI, H2FPEF, MAGGIC, eGFR (CKD-EPI 2021), QTc, FIB-4, lipid/cardiometabolic (non-HDL, Castelli I, AIP, CMI) & inflammation indices (LMR, CAR, CALLY, HALP, MHR, Naples) |
| **Code sandbox**              | Optional server-side Python runner with `df` pre-injected (off by default) |

---

## Quick start (end user)

1. Open **<https://ustat.drtr.uk>** (or install the [desktop app](https://github.com/cardiapp26/ustat/releases/latest) to work completely offline).
2. Drop a file on the **Statistical Analysis** tile (or click **Browse file**). uSTAT auto-detects variable types (numeric / categorical / date) and reports any import coercions.
3. Use the **top navigation bar** — or press `⌘K` / type in the top search box — to jump to any analysis (**Table**, **Tests**, **Correlation**, **ROC**, **Models**, **PSM**, **IPTW**, **Causal+**, **DCA**, **Meta**, **Missing**, **Visual**, **Compute**, **Power**).
4. Pick your variables in the left control panel and run. Every output includes effect sizes, 95% CIs, assumption diagnostics, runtime provenance, and a plain-English summary.
5. Export journal-sized figures (up to 600 DPI PNG / TIFF / SVG), copy or download AMA-formatted Word / Excel tables, export cleaned `.sav` datasets, save a reproducible `.ustat` project file, or download the runnable Python / R replay script.

In the default web mode, your data stays in server RAM only, is never written to disk, and is automatically discarded 30 minutes after your last activity (see [backend/SECURITY.md](backend/SECURITY.md)).

---

## Statistical pipeline (worked example)

**Question:** how does serum LDL relate to all-cause mortality, after adjusting for age and other covariates?

| Step | UI path | Backend route | What it does |
|------|---------|----------------|--------------|
| 1a. Univariate Cox-RCS, Harrell knots | Models → Restricted Cubic Spline → Outcome **Cox** | `POST /api/models/rcs` | Cox PH on `rcs(LDL, 4)` only. Knots at the 5/35/65/95 percentiles (Harrell standard). Returns HR curve + 95% CI + nonlinearity p. |
| 1b. Univariate Cox-RCS, clinical knots | Same panel, **Knot positions = Custom (70, 100, 130, 160)** | `POST /api/models/rcs` | Sensitivity analysis with clinically meaningful cut-points. |
| 2. Multivariable Cox-RCS | Models → Restricted Cubic Spline → **Cox-RCS (multivariable)** → LDL + AGE + covariates | `POST /api/models/survival/cox_rcs` | `Surv(time, event) ~ rcs(LDL,4) + rcs(AGE,4) + SEX + DM + HT + SMOKER`. Per-term Wald nonlinearity test. |
| 3. Interaction (primary hypothesis) | Same panel, toggle **Include RCS × RCS interaction** | `POST /api/models/survival/cox_rcs` | Tensor-product interaction columns + LR test of full vs main-effects model + 2D HR contour plot of `LDL × AGE`. |

Each step also exists as a code-runner template (Step 1 / Step 1b / Step 2 / Step 3) if you prefer to drive the analysis with `lifelines` directly — see [Code-execution sandbox](#code-execution-sandbox).

---

## Local development

### Prerequisites

- Python 3.10+ (3.11 in production Docker image)
- Node 20+
- ~3 GB free disk for the Python scientific stack

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The API is now on `http://localhost:8000`. Sanity check:

```bash
curl http://localhost:8000/api/health
# {"status":"ok","active_sessions":0,"memory":{...}}
```

### Frontend

```bash
cd frontend
npm install --legacy-peer-deps
npm run dev
```

Vite serves the UI on `http://localhost:5173` and proxies `/api/*` to the
backend automatically (`frontend/vite.config.ts`).

### Run both in two terminals

```bash
# terminal 1
cd backend && source .venv/bin/activate && uvicorn main:app --reload --port 8000
# terminal 2
cd frontend && npm run dev
```

### Verification commands (same as CI)

```bash
# backend
cd backend && python -m pytest -q

# frontend (use tsc -b, not tsc --noEmit)
cd frontend && npx tsc -b && npx eslint . --quiet && npm test && npm run build
```

### Enable the optional code sandbox (off by default)

```bash
ENABLE_CODE_RUNNER=1 uvicorn main:app --reload --port 8000
```

The frontend `Code` tab will then appear; before that, it is gated by `/api/code/status`.

---

## Self-hosting

uSTAT is designed to be easy to self-host with Docker.

### Recommended: Coolify (Self-hosted PaaS)

The live instance is deployed on **Coolify**.

**Recommended Coolify settings:**

- **Project Type**: Docker Compose (recommended) or plain Dockerfile
- **Compose File**: Use the `docker-compose.yml` in the repo root
- **Health Check**: `/api/health`
- **Port**: `8000` (Coolify's proxy handles external TLS)

**Important Environment Variables** (Coolify → Environment Variables):

```env
CORS_ALLOWED_ORIGINS=https://your-domain.com,http://localhost:5173
SECURITY_CONTACT_EMAIL=security@your-domain.com
ENABLE_CODE_RUNNER=0
CSP_ENFORCE=1
```

**Resource Recommendations:**
- CPU: 1–2 cores
- Memory: 512 MB – 1 GB (increase if enabling the code runner sandbox heavily)

A `.env.example` file is included in the repository to help with variable names.

### Quick local / manual Docker

```bash
docker build -t ustat .
docker run -p 8000:8000 \
  -e CORS_ALLOWED_ORIGINS="http://localhost:5173" \
  -e ENABLE_CODE_RUNNER=0 \
  ustat
```

### Environment Variables

See [`backend/SECURITY.md`](backend/SECURITY.md) for the full list of available variables (including sandbox limits and rate limiting).

| Variable                  | Default              | Recommendation for production |
|---------------------------|----------------------|-------------------------------|
| `ENABLE_CODE_RUNNER`      | `0`                  | `0` (keep disabled unless needed) |
| `CSP_ENFORCE`             | `0`                  | `1` |
| `CORS_ALLOWED_ORIGINS`    | (dev + prod domain)  | Set to your actual domains |
| `SECURITY_CONTACT_EMAIL`  | `adycovs@gmail.com`  | Your security email |

```bash
# Example hardened production values
ENABLE_CODE_RUNNER=0
CSP_ENFORCE=1
CODE_RUNNER_PER_MIN=2
CODE_RUNNER_MAX_CONCURRENT=1
```

---

## Architecture

uSTAT uses a modular **services-first** backend with optional in-browser compute engines and a Tauri v2 desktop wrapper:

```
┌────────────────────────────────────────────────────────────────────┐
│ Client: Browser (React 19 + Plotly.js + Zustand) or Tauri Desktop  │
│   – UI state, interactive charts, journal exporter, .ustat files   │
│   – optional local engines: ustat_engine (Pyodide) &               │
│     ustat_engine_r (webR), with per-result provenance & fallback   │
└──────────────────────────────────────────────┬─────────────────────┘
                                               │ HTTPS (or localhost in desktop app)
┌──────────────────────────────────────────────▼─────────────────────┐
│ FastAPI (thin routers)                                             │
│   /api/stats/*, /api/models/*, /api/survival_advanced/*,           │
│   /api/causal/*, /api/meta/*, /api/decision_curve, /api/project/*  │
├────────────────────────────────────────────────────────────────────┤
│ Pure services & parity-checked engine layers (20+ focused modules) │
│   ustat_engine/ · ustat_engine_r/ · services/decision_curve.py,    │
│   external_validation.py, multistate.py, frailty.py, psm.py,       │
│   causal_sensitivity.py, missing_data_sensitivity.py …             │
│   + store.py (in-RAM 30 min TTL sessions)                          │
├────────────────────────────────────────────────────────────────────┤
│ Peer-reviewed statistical libraries (no custom black boxes)        │
│   scipy · statsmodels · lifelines · scikit-learn · semopy · R      │
└────────────────────────────────────────────────────────────────────┘
```

Key invariants:

- **No hand-rolled statistics.** Every inferential method maps cleanly onto a peer-reviewed library (`scipy`, `statsmodels`, `lifelines`, `scikit-learn`, `semopy`, or R via webR). Both local browser engines (`backend/ustat_engine/` and `backend/ustat_engine_r/`) fingerprint their own sources with SHA-256 to guarantee parity with the server.
- **No persistence by default.** In web mode, uploaded data lives only in server RAM and is discarded after `SESSION_TTL_SECONDS` (default 1800). Nothing is written to disk. (An optional `SESSION_DISK_CACHE=1` operator flag can snapshot sessions to a host volume for self-hosters — off by default.)
- **No accounts.** Sessions are an opaque UUID handed back to the browser; the backend never knows who you are.

---

## Statistical methods & references

Every test maps to a specific upstream function. The full table lives in the
in-app **About → Statistical Tests & Methods** modal. Highlights:

| Method | Implementation |
|---|---|
| Independent / paired t-test (Student & Welch) | `scipy.stats.ttest_ind` / `ttest_rel` |
| ANOVA / Two-way ANOVA (EMMs, Dunnett) / ANCOVA / LMM | `statsmodels.formula.api.ols` + `anova_lm`, `mixedlm` |
| Mann-Whitney / Wilcoxon / Kruskal-Wallis / Friedman | `scipy.stats.mannwhitneyu` / `wilcoxon` / `kruskal` / `friedmanchisquare` |
| Normality suite (Shapiro-Wilk, AD, Lilliefors, K², JB) | `scipy.stats.shapiro` / `normaltest` / `jarque_bera` + nortest-matched AD & Lilliefors |
| Pearson χ² / Fisher's exact / Fisher-Freeman-Halton | `scipy.stats.chi2_contingency` / `fisher_exact` + FFH |
| Pearson / Spearman / Kendall / Partial correlation | `scipy.stats.pearsonr` / `spearmanr` / `kendalltau` + residualised OLS |
| Linear regression (HC3) / Logistic / Firth penalized logistic | `statsmodels.OLS` (`cov_type="HC3"`), `statsmodels.formula.api.logit`, Firth (1993) |
| Threshold (two-piecewise), Progressive adjustment, Subgroups | Profile likelihood + complete-case nested fits + interaction LR/Wald tests |
| Restricted cubic splines (Harrell) | `services/rcs_basis.py` (Harrell 2015 §2.4.4) |
| Kaplan-Meier, log-rank, Cox PH, time-varying Cox, LWYY | `lifelines.KaplanMeierFitter`, `logrank_test`, `CoxPHFitter`, `CoxTimeVaryingFitter` |
| Fine-Gray / RMST / Multistate / Shared frailty / Joint models | `lifelines.AalenJohansenFitter` + Geskus IPCW Cox + `services/multistate.py`, `frailty.py`, `joint_model.py` |
| External validation (C-index, calibration, IPCW IBS, tdAUC) | `services/external_validation.py` |
| Decision Curve Analysis (binary + survival) | `services/decision_curve.py` (Vickers & Elkin 2006) |
| PSM + IPTW + Rosenbaum bounds + E-value + QBA | `scikit-learn` + `services/psm.py`, `services/causal_sensitivity.py` |
| IV / 2SLS, Mediation, SEM / Path analysis, DiD, RDD | `statsmodels` + `semopy` |
| MICE + Little's MCAR + MNAR delta-adjustment sensitivity | `scikit-learn.IterativeImputer` + `services/missing_data_sensitivity.py` |
| Meta-analysis (DL / PM / REML τ², Hartung-Knapp, bias) | Inverse-variance + REML + `statsmodels.WLS` + Egger / Begg / trim-and-fill |
| Exploratory Factor Analysis / PCA & Bayesian JZS | KMO / Bartlett / Varimax / Promax; Cauchy JZS & Savage-Dickey / BIC |

Methodological references applied:

- Austin PC (2011). *Multivariate Behavioral Research* — PSM balance, logit-PS caliper, pooled-SD denominator.
- Crump RK et al. (2009). *Biometrika* — common-support trimming.
- Rosenbaum PR (2002). *Observational Studies* — bounds on hidden bias.
- VanderWeele TJ, Ding P (2017). *Ann Intern Med* — E-value for unmeasured confounding.
- Harrell FE (2015). *Regression Modeling Strategies* — RCS knot placement, Cox-RCS, nonlinearity tests.
- Vickers AJ, Elkin EB (2006). *Med Decis Making* — decision curve analysis.
- DeLong ER et al. (1988). *Biometrics* — paired ROC comparison.
- Firth D (1993). *Biometrika* — bias reduction of maximum likelihood estimates.
- Schoenfeld DA (1981) — Cox model sample size.
- Hosmer DW, Lemeshow S — logistic calibration test.
- Benjamini Y, Hochberg Y (1995) — FDR control.

---

## Security & privacy

A summary; the canonical documents are:

- [`/privacy.html`](frontend/public/privacy.html) — Privacy Policy (data flow, retention, what we do NOT do)
- [`/terms.html`](frontend/public/terms.html) — Terms of Use (no medical device, no warranty, citation)
- [`/security.html`](frontend/public/security.html) — Security Overview (architecture, hardening, automated scans)
- [`backend/SECURITY.md`](backend/SECURITY.md) — sandbox threat model + env knobs
- [`/.well-known/security.txt`](backend/main.py) — RFC 9116 disclosure contact

Highlights:

- HSTS 1-year preload, CSP (report-only until tuned), X-Frame-Options DENY,
  X-Content-Type-Options nosniff, Permissions-Policy denying camera / mic /
  geolocation / payment / USB / motion sensors, COOP same-origin.
- Continuous scans on every push & weekly:
  [`.github/workflows/security-scan.yml`](.github/workflows/security-scan.yml)
  runs `bandit`, `pip-audit`, `npm audit`, `semgrep` (OWASP Top 10), and
  `gitleaks`.
- No persistent storage, no accounts, no third-party analytics or trackers.

If you discover a vulnerability, email
[adycovs@gmail.com](mailto:adycovs@gmail.com?subject=%5BuSTAT-security%5D)
with the `[uSTAT-security]` subject prefix. We acknowledge within 5 business
days.

---

## Code-execution sandbox

uSTAT optionally exposes a sandboxed Python runner — a "Code" tab that
accepts arbitrary Python and runs it against your session DataFrame
(injected as `df`). Off by default in production.

| Knob                            | Default | Description                              |
|---------------------------------|---------|------------------------------------------|
| `ENABLE_CODE_RUNNER`            | `0`     | Set to `1` to expose the endpoint        |
| `SANDBOX_MEM_BYTES`             | 512 MB  | Address-space rlimit per run             |
| `SANDBOX_CPU_SEC`               | 30 s    | CPU rlimit (max 60 s)                    |
| `CODE_RUNNER_PER_MIN`           | 6       | Runs / minute / session                  |
| `CODE_RUNNER_PER_HOUR`          | 30      | Runs / hour / session                    |
| `CODE_RUNNER_IP_PER_MIN`        | 10      | Runs / minute / IP                       |
| `CODE_RUNNER_IP_PER_HOUR`       | 60      | Runs / hour / IP                         |
| `CODE_RUNNER_GLOBAL_PER_MIN`    | 30      | Runs / minute server-wide                |
| `CODE_RUNNER_MAX_CONCURRENT`    | 2       | Concurrent in-flight runs                |

Defense-in-depth: subprocess with `python -I -u`, `resource.setrlimit` for
CPU / memory / fds / nproc / fsize, `sys.meta_path` import allowlist
(numpy / pandas / scipy / statsmodels / lifelines / sklearn / matplotlib /
seaborn + safe stdlib) with an explicit deny-list for `socket`, `urllib*`,
`http*`, `subprocess`, `ctypes`, `os`, `shutil`, `pickle`, `importlib`, …
On Linux the wrapper additionally runs the child under
`unshare --user --net` when available, stripping the network namespace.

Read the full threat model in [`backend/SECURITY.md`](backend/SECURITY.md)
before enabling in production.

---

## Contributing

Pull requests welcome. Before opening one:

1. Run the local checks that CI runs (`pytest` in `backend/`; `npx tsc -b`, `npx eslint . --quiet`, `npm test`, and `npm run build` in `frontend/`).
2. Update [`backend/SECURITY.md`](backend/SECURITY.md) if you touch the
   sandbox, auth, or rate-limit layers.
3. Add or update a test if you change a statistical method.
4. If you add a new statistical method, also add a row to the Tests & Methods
   table in [`AboutModal.tsx`](frontend/src/components/AboutModal.tsx) and a
   line to the methods table in this README.

---

## Citation

If you publish results obtained with uSTAT, please cite the tool:

> Hoşoğlu Y, Hoşoğlu A. *uSTAT — browser-based statistical analysis platform.*
> Version 3.8.0. Zenodo; 2026. doi:10.5281/zenodo.21610852

BibTeX:

```bibtex
@software{ustat,
  author    = {Hoşoğlu, Yusuf and Hoşoğlu, Ayşe},
  title     = {uSTAT — browser-based statistical analysis platform},
  version   = {3.8.0},
  doi       = {10.5281/zenodo.21610852},
  url       = {https://ustat.drtr.uk},
  publisher = {Zenodo},
  year      = {2026}
}
```

`10.5281/zenodo.21610852` is the concept DOI — it always resolves to the most
recent release. To cite the exact version you ran, use that release's own DOI
(v3.3.0 is `10.5281/zenodo.21610853`), which is listed on the Zenodo record.

---

## License & attribution

MIT License — © 2026 Dr. Yusuf Hoşoğlu. See [LICENSE](LICENSE).

Statistical computation builds on `scipy`, `statsmodels`, `lifelines`,
`scikit-learn`, `semopy`, `pandas`, `numpy`, `patsy`, `pyreadstat`, and R via
`webR` (each under its own license — see the respective project pages).
