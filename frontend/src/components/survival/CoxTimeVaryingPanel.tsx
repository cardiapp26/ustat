/**
 * Cox regression with time-varying covariates, on counting-process data:
 * one row per subject per interval (start, stop], with the covariate values
 * that held during that interval.
 */
import { useMemo, useState } from "react";
import { analysisCols, isNumericKind, type Session } from "../../store";
import { runCoxTV } from "../../api";
import { Tip, InfoBanner } from "../Tip";
import { MissingGuard, type ImputationStrategy } from "../MissingGuard";
import StaleResultNotice from "../StaleResultNotice";
import StaleGuard from "../StaleGuard";
import CopyTextButton from "../CopyTextButton";
import { fmtP } from "../../lib/format";
import { describeStale } from "../../lib/resultStamp";
import { usePersistedPanelState } from "../../hooks/usePersistedPanelState";
import { useStampedResult } from "../../hooks/useStampedResult";
import { requestErrorMessage } from "../models/requestError";

const PANEL = "survival_cox_tv";
const HIGH_VIF = 5;

interface CoxTvCoefficient {
  variable: string;
  log_hr: number;
  hr: number;
  se: number;
  z: number;
  p: number;
  hr_ci_low: number;
  hr_ci_high: number;
  vif?: number | null;
}

export interface CoxTvResult {
  model: string;
  n_intervals: number;
  n_subjects: number;
  n_events: number;
  n_excluded?: number;
  log_likelihood?: number | null;
  coefficients: CoxTvCoefficient[];
  result_text?: string;
}

interface ColumnSelectProps {
  id: string;
  label: string;
  tip: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
}

function ColumnSelect({ id, label, tip, value, options, onChange }: ColumnSelectProps) {
  return (
    <div>
      <label htmlFor={id} className="text-xs text-gray-400 block mb-1">
        {label}
        <Tip text={tip} wide />
      </label>
      <select id={id} className="select w-full" value={options.includes(value) ? value : ""} onChange={(e) => onChange(e.target.value)}>
        <option value="">Select column</option>
        {options.map((c) => <option key={c}>{c}</option>)}
      </select>
    </div>
  );
}

export default function CoxTimeVaryingPanel({ session }: { session: Session }) {
  const allCols = useMemo(() => analysisCols(session.columns).map((c) => c.name), [session.columns]);
  const numCols = useMemo(
    () => analysisCols(session.columns).filter((c) => isNumericKind(c.kind)).map((c) => c.name),
    [session.columns],
  );

  const [idCol, setIdCol] = usePersistedPanelState(PANEL, "idCol", "");
  const [startCol, setStartCol] = usePersistedPanelState(PANEL, "startCol", "");
  const [stopCol, setStopCol] = usePersistedPanelState(PANEL, "stopCol", "");
  const [eventCol, setEventCol] = usePersistedPanelState(PANEL, "eventCol", "");
  const [predictors, setPredictors] = usePersistedPanelState<string[]>(PANEL, "predictors", []);
  const [imputation, setImputation] = usePersistedPanelState<ImputationStrategy>(PANEL, "imputation", "listwise");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const structural = [idCol, startCol, stopCol, eventCol];
  const fitPredictors = predictors.filter((c) => allCols.includes(c) && !structural.includes(c));
  const runParams = { idCol, startCol, stopCol, eventCol, predictors: fitPredictors, imputation };
  const { result, setResult, stale, staleReasons } = useStampedResult<CoxTvResult>(PANEL, runParams);

  const distinct = new Set(structural.filter(Boolean)).size === structural.length;
  const ready = structural.every((c) => allCols.includes(c)) && distinct && fitPredictors.length > 0;
  const toggle = (c: string) => setPredictors((p) => (p.includes(c) ? p.filter((x) => x !== c) : [...p, c]));

  const run = async () => {
    if (!ready) { setError("Select four different id, start, stop and event columns and at least one covariate"); return; }
    setLoading(true); setError(""); setResult(null);
    try {
      const r = await runCoxTV({
        session_id: session.session_id, id_col: idCol, start_col: startCol, stop_col: stopCol,
        event_col: eventCol, predictors: fitPredictors, imputation,
      });
      setResult(r.data as CoxTvResult);
    } catch (e: unknown) {
      setError(requestErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const hd = "pb-1.5 pr-3 font-medium text-xs text-gray-500 text-left";

  return (
    <div className="flex gap-4">
      <div className="w-64 flex-shrink-0 panel space-y-3 self-start">
        <h3 className="text-sm font-semibold text-gray-700">Cox, time-varying covariates</h3>
        <p className="text-[11px] text-gray-500 leading-snug">
          Needs long data: one row per subject per interval, with the covariate values in force during it.
          A file with one row per subject belongs in Cox PH.
        </p>
        <ColumnSelect id="coxtv-id" label="Subject id" value={idCol} options={allCols} onChange={setIdCol}
          tip="Identifies the rows that belong to one subject." />
        <ColumnSelect id="coxtv-start" label="Interval start" value={startCol} options={numCols} onChange={setStartCol}
          tip="Time at which the interval begins (0 for a subject's first row)." />
        <ColumnSelect id="coxtv-stop" label="Interval stop" value={stopCol} options={numCols} onChange={setStopCol}
          tip="Time at which the interval ends; must be greater than its start." />
        <ColumnSelect id="coxtv-event" label="Event at stop (0/1)" value={eventCol} options={allCols} onChange={setEventCol}
          tip="1 if the event happened at the end of this interval, else 0. At most the last row of a subject carries a 1 for a terminal event." />
        <div>
          <span className="text-xs text-gray-400 block mb-1">Covariates</span>
          <div className="max-h-40 overflow-y-auto space-y-0.5">
            {allCols.filter((c) => !structural.includes(c)).map((c) => (
              <label key={c} className="flex items-center gap-1.5 text-xs cursor-pointer">
                <input type="checkbox" className="accent-indigo-500" checked={predictors.includes(c)} onChange={() => toggle(c)} />
                <span className="text-gray-700 truncate">{c}</span>
              </label>
            ))}
          </div>
        </div>
        <MissingGuard sessionId={session.session_id} columns={[...structural, ...fitPredictors].filter(Boolean)}
          imputation={imputation} onImputation={setImputation}>
          <button className="btn-primary w-full" onClick={run} disabled={loading || !ready}>
            {loading ? "Fitting…" : "Fit time-varying Cox"}
          </button>
        </MissingGuard>
        {error && <p className="text-red-600 text-xs" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="flex-1 space-y-4 min-w-0">
          {stale && <StaleResultNotice reasons={staleReasons} onRecompute={run} busy={loading} what="This time-varying Cox model" />}
          <StaleGuard stale={stale} reason={describeStale(staleReasons)}>
            <div className="panel space-y-3">
              <h4 className="font-semibold text-gray-900">{result.model}</h4>
              <p className="text-xs text-gray-600">
                <strong>{result.n_subjects}</strong> subjects · <strong>{result.n_intervals}</strong> intervals ·{" "}
                <strong>{result.n_events}</strong> events
                {result.n_excluded ? <> · {result.n_excluded} rows excluded</> : null}
                {result.log_likelihood != null && <> · log-likelihood {result.log_likelihood.toFixed(2)}</>}
              </p>
              <div className="overflow-auto rounded border border-gray-200">
                <table>
                  <thead>
                    <tr>
                      <th className={hd}>Covariate</th>
                      <th className={hd}>HR</th>
                      <th className={hd}>95% CI</th>
                      <th className={hd}>SE (log HR)</th>
                      <th className={hd}>z</th>
                      <th className={hd}><i>p</i></th>
                      <th className={hd}>VIF</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.coefficients.map((c) => (
                      <tr key={c.variable} className="border-b border-gray-100 hover:bg-gray-50">
                        <td className="font-mono text-xs text-gray-900 pr-3 py-1">{c.variable}</td>
                        <td className="pr-3 font-mono">{c.hr.toFixed(3)}</td>
                        <td className="pr-3">{c.hr_ci_low.toFixed(3)} to {c.hr_ci_high.toFixed(3)}</td>
                        <td className="pr-3">{c.se.toFixed(4)}</td>
                        <td className="pr-3">{c.z.toFixed(3)}</td>
                        <td className="pr-3"><span className={c.p < 0.05 ? "badge-sig" : "badge-ns"}>{fmtP(c.p)}</span></td>
                        <td className={`pr-3 ${c.vif != null && c.vif >= HIGH_VIF ? "text-amber-700 font-semibold" : ""}`}>
                          {c.vif != null ? c.vif.toFixed(2) : ""}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {result.result_text && (
                <div className="flex items-start gap-2">
                  <p className="text-xs text-gray-700 leading-relaxed flex-1">{result.result_text}</p>
                  <CopyTextButton text={result.result_text} />
                </div>
              )}
              <InfoBanner>
                Each hazard ratio compares subjects at risk at the same moment, using the covariate value they had
                then. A covariate measured after the event it predicts (reverse timing) biases the estimate; the
                value on a row must be known at that row's start.
              </InfoBanner>
            </div>
          </StaleGuard>
        </div>
      )}
    </div>
  );
}
