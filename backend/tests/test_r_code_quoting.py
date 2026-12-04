"""Regression tests for R identifier backtick quoting in generated r_code snippets."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from services import store
from ustat_engine.text.common import r_ident

client = TestClient(app)
HAS_RSCRIPT = shutil.which("Rscript") is not None
R_BUNDLE = pathlib.Path(__file__).resolve().parents[2] / "frontend/public/webr/bundle/ustat_engine_r.R"


def test_r_ident_preserves_plain_and_quotes_special():
    assert r_ident("age") == "age"
    assert r_ident("sbp_1") == "sbp_1"
    assert r_ident(".x") == ".x"
    assert r_ident("Sistolik KB (mmHg)") == "`Sistolik KB (mmHg)`"
    assert r_ident("Tedavi-Kolu") == "`Tedavi-Kolu`"
    assert r_ident("24h_CRP/Alb") == "`24h_CRP/Alb`"
    assert r_ident("Yaş (yıl)") == "`Yaş (yıl)`"
    assert r_ident("TRUE") == "`TRUE`"
    assert r_ident("if") == "`if`"
    assert r_ident("a`b\\c") == "`a\\`b\\\\c`"


@pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not installed")
def test_turkish_and_special_column_r_code_parses_in_r(tmp_path):
    rng = np.random.default_rng(11)
    n = 80
    df = pd.DataFrame({
        "Yaş (yıl)": rng.normal(60, 10, n),
        "Sistolik KB (mmHg)": rng.normal(132, 16, n),
        "Diyastolik KB": rng.normal(82, 10, n),
        "Tedavi-Kolu": rng.binomial(1, 0.5, n),
        "Grup (3)": rng.choice(["A", "B", "C"], n),
        "Cinsiyet (%)": rng.choice(["F", "M"], n),
        "Sonlanım [0/1]": rng.binomial(1, 0.45, n),
        "Takip Süresi": rng.uniform(5, 48, n),
        "Ölüm Olayı": rng.binomial(1, 0.5, n),
        "Durum (0/1/2)": rng.choice([0, 1, 2], n),
    })
    sid = "test-r-code-quoting"
    store.save(sid, df, track_undo=False)
    try:
        calls = [
            ("/api/stats/ttest", {"session_id": sid, "column": "Sistolik KB (mmHg)", "group_column": "Tedavi-Kolu"}),
            ("/api/stats/ttest", {"session_id": sid, "column": "Sistolik KB (mmHg)", "mu": 130.0}),
            ("/api/stats/anova", {"session_id": sid, "column": "Sistolik KB (mmHg)", "group_column": "Grup (3)"}),
            ("/api/stats/mannwhitney", {"session_id": sid, "column": "Sistolik KB (mmHg)", "group_column": "Tedavi-Kolu"}),
            ("/api/stats/kruskal", {"session_id": sid, "column": "Sistolik KB (mmHg)", "group_column": "Grup (3)"}),
            ("/api/stats/chisquare", {"session_id": sid, "row_column": "Grup (3)", "col_column": "Sonlanım [0/1]"}),
            ("/api/stats/fisher", {"session_id": sid, "row_column": "Tedavi-Kolu", "col_column": "Sonlanım [0/1]"}),
            ("/api/advanced_anova/ancova", {"session_id": sid, "outcome": "Sistolik KB (mmHg)", "group_col": "Grup (3)", "covariates": ["Yaş (yıl)"]}),
            ("/api/advanced_anova/two_way_anova", {"session_id": sid, "outcome": "Sistolik KB (mmHg)", "factor1": "Grup (3)", "factor2": "Cinsiyet (%)"}),
            ("/api/advanced_anova/mancova", {"session_id": sid, "outcomes": ["Sistolik KB (mmHg)", "Diyastolik KB"], "group_col": "Grup (3)", "covariates": ["Yaş (yıl)"]}),
            ("/api/model_diagnostics/logistic_diagnostics", {"session_id": sid, "outcome": "Sonlanım [0/1]", "predictors": ["Yaş (yıl)", "Sistolik KB (mmHg)"]}),
            ("/api/model_diagnostics/cox_diagnostics", {"session_id": sid, "duration_col": "Takip Süresi", "event_col": "Ölüm Olayı", "predictors": ["Yaş (yıl)", "Tedavi-Kolu"]}),
            ("/api/model_diagnostics/model_validation", {"session_id": sid, "outcome": "Sonlanım [0/1]", "predictors": ["Yaş (yıl)", "Sistolik KB (mmHg)"], "n_boot": 50}),
            ("/api/model_diagnostics/model_validation", {"session_id": sid, "duration_col": "Takip Süresi", "event_col": "Ölüm Olayı", "predictors": ["Yaş (yıl)", "Tedavi-Kolu"], "model_type": "cox", "n_boot": 50}),
        ]
        snippets = {}
        for idx, (url, body) in enumerate(calls):
            r = client.post(url, json=body)
            assert r.status_code == 200, f"{url}: {r.text}"
            rc = r.json().get("r_code")
            assert rc, f"{url} returned no r_code"
            snippets[f"{idx}_{url}"] = rc

        # Also check ustat_engine_r bundle's own stats.ttest and survival.gray r_code
        frame_env = client.get(f"/api/sessions/{sid}/frame").json()
        frame_path = tmp_path / "frame.json"
        snips_path = tmp_path / "snips.json"
        script_path = tmp_path / "check.R"
        frame_path.write_text(json.dumps(frame_env))
        snips_path.write_text(json.dumps(snippets))
        script_path.write_text(f"""
source({json.dumps(str(R_BUNDLE))})
env <- jsonlite::fromJSON({json.dumps(str(frame_path))}, simplifyVector = FALSE)
fr <- ustat_frame_from_envelope(env)
snips <- jsonlite::fromJSON({json.dumps(str(snips_path))}, simplifyVector = FALSE)
t_res <- jsonlite::fromJSON(ustat_run_json(
  "stats.ttest",
  jsonlite::toJSON(list(column = "Sistolik KB (mmHg)", group_column = "Tedavi-Kolu"), auto_unbox = TRUE),
  fr
))
g_res <- jsonlite::fromJSON(ustat_run_json(
  "survival.gray",
  jsonlite::toJSON(list(duration_col = "Takip Süresi", event_col = "Durum (0/1/2)", group_col = "Tedavi-Kolu", event_of_interest = 1), auto_unbox = TRUE),
  fr
))
stopifnot(isTRUE(t_res$ok), isTRUE(g_res$ok))
snips$r_engine_ttest <- t_res$result$r_code
snips$r_engine_gray <- g_res$result$r_code
for (nm in names(snips)) {{
  parse(text = snips[[nm]])
}}
cat("PARSED_OK:", length(snips), "\\n")
""")
        proc = subprocess.run(["Rscript", str(script_path)], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"R parse failed:\n{proc.stderr}\n{proc.stdout}"
        assert f"PARSED_OK: {len(snippets) + 2}" in proc.stdout
    finally:
        store.delete(sid)
