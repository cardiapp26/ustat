"""Regression tests for R & Python t-test engine boundary errors (F-04)."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pandas as pd
import pytest

from ustat_engine.errors import EngineError
from ustat_engine.stats.ttest import run_ttest

R_ENGINE_DIR = pathlib.Path(__file__).resolve().parent.parent / "ustat_engine_r"


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
def test_r_ttest_constant_and_small_groups_report_4xx_not_500():
    r_code = f"""
    dir <- "{R_ENGINE_DIR.as_posix()}"
    for (f in c("errors.R", "jsonsafe.R", "frame.R", "stats.R", "text.R", "registry.R")) {{
      source(file.path(dir, "runtime", f))
    }}
    source(file.path(dir, "analyses", "ttest.R"))

    cases <- list(
      const_ind = ustat_run_json("stats.ttest", '{{"column":"y","group_column":"g"}}',
                                 data.frame(y=c(5,5,5,5,5,5), g=c("A","A","A","B","B","B"))),
      const_diff = ustat_run_json("stats.ttest", '{{"column":"y","group_column":"g"}}',
                                  data.frame(y=c(5,5,5,8,8,8), g=c("A","A","A","B","B","B"))),
      n1_welch = ustat_run_json("stats.ttest", '{{"column":"y","group_column":"g","method":"welch"}}',
                                data.frame(y=c(1,2,3,4), g=c("A","B","B","B"))),
      const_one = ustat_run_json("stats.ttest", '{{"column":"y","mu":5}}',
                                 data.frame(y=c(5,5,5,5))),
      same_col = ustat_run_json("stats.ttest", '{{"column":"g","group_column":"g"}}',
                                data.frame(g=c(0,0,0,1,1,1)))
    )
    writeLines(jsonlite::toJSON(cases, auto_unbox = TRUE))
    """
    proc = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, check=True)
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, payload_str in raw.items():
        parsed = json.loads(payload_str)
        assert parsed["ok"] is False, f"{name} unexpectedly succeeded: {parsed}"
        assert parsed["error"]["status_hint"] in (400, 422), (
            f"{name} returned status_hint={parsed['error']['status_hint']} (expected 400/422): {parsed}"
        )


def test_python_ttest_rejects_same_column_and_group_column():
    df = pd.DataFrame({"g": [0, 0, 0, 1, 1, 1]})
    with pytest.raises(EngineError) as exc_info:
        run_ttest(df, {"column": "g", "group_column": "g"})
    assert exc_info.value.status_hint == 422
