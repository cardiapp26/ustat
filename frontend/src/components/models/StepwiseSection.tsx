/**
 * Stepwise predictor selection (forward, backward or both) for a linear or
 * logistic model. One section of Models & Diagnostics.
 */
import { useState } from "react";
import { runStepwise } from "../../api";
import { Tip, InfoBanner } from "../Tip";
import { MissingGuard, type ImputationStrategy } from "../MissingGuard";
import StaleResultNotice from "../StaleResultNotice";
import StaleGuard from "../StaleGuard";
import { describeStale } from "../../lib/resultStamp";
import { usePersistedPanelState } from "../../hooks/usePersistedPanelState";
import { useStampedResult } from "../../hooks/useStampedResult";
import { requestErrorMessage } from "./requestError";

const PANEL = "visual_model_stepwise";
const DEFAULT_P_ENTER = 0.05;
const DEFAULT_P_REMOVE = 0.1;

type ModelType = "logistic" | "linear";
type Direction = "both" | "forward" | "backward";
type Criterion = "aic" | "bic" | "p";

const DIRECTIONS: { id: Direction; label: string }[] = [
  { id: "both", label: "Both (bidirectional)" },
  { id: "forward", label: "Forward" },
  { id: "backward", label: "Backward" },
];

const CRITERIA: { id: Criterion; label: string }[] = [
  { id: "aic", label: "AIC" },
  { id: "bic", label: "BIC" },
  { id: "p", label: "p-value" },
];

interface TraceStep {
  step: number;
  action: string;
  selected: string[];
  aic?: number | null;
  variable?: string | null;
}

export interface StepwiseResult {
  model_type: ModelType;
  direction: Direction;
  criterion: Criterion;
  selected: string[];
  n_selected: number;
  final_aic?: number | null;
  n_obs: number;
  n_excluded?: number;
  outcome_event_level?: string | null;
  outcome_reference_level?: string | null;
  warnings?: string[];
  trace: TraceStep[];
  result_text?: string;
}

function TraceTable({ trace }: { trace: TraceStep[] }) {
  const hd = "pb-1.5 pr-3 font-medium text-xs text-gray-500 text-left";
  return (
    <div className="overflow-auto rounded border border-gray-200">
      <table>
        <thead>
          <tr>
            <th className={hd}>Step</th>
            <th className={hd}>Action</th>
            <th className={hd}>Model after the step</th>
            <th className={hd}>AIC</th>
          </tr>
        </thead>
        <tbody>
          {trace.map((t) => (
            <tr key={t.step} className="border-b border-gray-100">
              <td className="pr-3 py-1">{t.step}</td>
              <td className="pr-3">{t.action}{t.variable ? `: ${t.variable}` : ""}</td>
              <td className="pr-3 font-mono text-xs">{t.selected.length ? t.selected.join(" + ") : "(intercept only)"}</td>
              <td className="pr-3">{t.aic != null ? t.aic.toFixed(2) : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function StepwiseSection({ sessionId, allCols, numCols, defaultNumCols }: {
  sessionId: string; allCols: string[]; numCols: string[]; defaultNumCols: string[];
}) {
  const [modelType, setModelType] = usePersistedPanelState<ModelType>(PANEL, "modelType", "logistic");
  const [direction, setDirection] = usePersistedPanelState<Direction>(PANEL, "direction", "both");
  const [criterion, setCriterion] = usePersistedPanelState<Criterion>(PANEL, "criterion", "aic");
  const [outcome, setOutcome] = usePersistedPanelState(PANEL, "outcome", defaultNumCols[0] ?? "");
  const [candidates, setCandidates] = usePersistedPanelState<string[]>(PANEL, "candidates", []);
  const [pEnter, setPEnter] = usePersistedPanelState(PANEL, "pEnter", DEFAULT_P_ENTER);
  const [pRemove, setPRemove] = usePersistedPanelState(PANEL, "pRemove", DEFAULT_P_REMOVE);
  const [imputation, setImputation] = usePersistedPanelState<ImputationStrategy>(PANEL, "imputation", "listwise");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const outcomeChoices = modelType === "linear" ? numCols : allCols;
  const fitCandidates = candidates.filter((c) => c !== outcome && allCols.includes(c));
  const usesP = criterion === "p";
  // The thresholds only reach a p-value run, so they are not settings of an AIC or BIC one.
  const runParams = {
    modelType, direction, criterion, outcome, candidates: fitCandidates, imputation,
    pEnter: usesP ? pEnter : undefined, pRemove: usesP ? pRemove : undefined,
  };
  const { result, setResult, stale, staleReasons } = useStampedResult<StepwiseResult>(PANEL, runParams);

  const toggle = (c: string) => setCandidates((p) => (p.includes(c) ? p.filter((x) => x !== c) : [...p, c]));
  const ready = Boolean(outcome) && fitCandidates.length >= 2;

  const run = async () => {
    if (!ready) { setError("Select an outcome and at least two candidate predictors"); return; }
    setLoading(true); setError(""); setResult(null);
    try {
      const r = await runStepwise({
        session_id: sessionId, model_type: modelType, outcome, candidates: fitCandidates,
        direction, criterion, imputation,
        ...(usesP ? { p_enter: pEnter, p_remove: pRemove } : {}),
      });
      setResult(r.data as StepwiseResult);
    } catch (e: unknown) {
      setError(requestErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex gap-4">
      <div className="w-56 flex-shrink-0 panel space-y-3">
        <h3 className="text-sm font-semibold text-gray-700">Stepwise selection</h3>

        <div className="flex rounded overflow-hidden border border-gray-200">
          {(["logistic", "linear"] as const).map((m) => (
            <button key={m} onClick={() => { setModelType(m); setResult(null); }}
              className={`flex-1 text-xs py-1 transition-colors ${modelType === m ? "bg-indigo-600 text-white" : "bg-white text-gray-600 hover:bg-gray-50"}`}>
              {m === "logistic" ? "Logistic" : "Linear"}
            </button>
          ))}
        </div>

        <div>
          <label htmlFor="stepwise-outcome" className="text-xs text-gray-400 block mb-1">
            {modelType === "logistic" ? "Outcome (binary)" : "Outcome (continuous)"}
          </label>
          <select id="stepwise-outcome" className="select w-full" value={outcome} onChange={(e) => setOutcome(e.target.value)}>
            {!outcomeChoices.includes(outcome) && <option value={outcome}>{outcome || "Select outcome"}</option>}
            {outcomeChoices.map((c) => <option key={c}>{c}</option>)}
          </select>
        </div>

        <div>
          <label htmlFor="stepwise-direction" className="text-xs text-gray-400 block mb-1">Direction</label>
          <select id="stepwise-direction" className="select w-full text-xs" value={direction}
            onChange={(e) => setDirection(e.target.value as Direction)}>
            {DIRECTIONS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
          </select>
        </div>

        <div>
          <label htmlFor="stepwise-criterion" className="text-xs text-gray-400 block mb-1">
            Criterion
            <Tip text="AIC and BIC compare whole models (BIC penalises size harder, so it keeps fewer predictors). p-value enters and removes single predictors against the thresholds below." wide />
          </label>
          <select id="stepwise-criterion" className="select w-full text-xs" value={criterion}
            onChange={(e) => setCriterion(e.target.value as Criterion)}>
            {CRITERIA.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
          </select>
        </div>

        {usesP && (
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label htmlFor="stepwise-p-enter" className="text-xs text-gray-400 block mb-1">p to enter</label>
              <input id="stepwise-p-enter" type="number" className="input w-full text-xs" min={0.001} max={0.5} step={0.01}
                value={pEnter} onChange={(e) => setPEnter(Number(e.target.value))} />
            </div>
            <div>
              <label htmlFor="stepwise-p-remove" className="text-xs text-gray-400 block mb-1">p to remove</label>
              <input id="stepwise-p-remove" type="number" className="input w-full text-xs" min={0.001} max={0.5} step={0.01}
                value={pRemove} onChange={(e) => setPRemove(Number(e.target.value))} />
            </div>
          </div>
        )}

        <div>
          <span className="text-xs text-gray-400 block mb-1">Candidate predictors</span>
          <div className="max-h-40 overflow-y-auto space-y-0.5">
            {allCols.filter((c) => c !== outcome).map((c) => (
              <label key={c} className="flex items-center gap-1.5 text-xs cursor-pointer">
                <input type="checkbox" className="accent-indigo-500" checked={candidates.includes(c)} onChange={() => toggle(c)} />
                <span className="text-gray-700 truncate">{c}</span>
              </label>
            ))}
          </div>
        </div>

        <MissingGuard sessionId={sessionId} columns={[outcome, ...fitCandidates].filter(Boolean)}
          imputation={imputation} onImputation={setImputation}>
          <button className="btn-primary w-full" onClick={run} disabled={loading || !ready}>
            {loading ? "Selecting…" : "Run stepwise"}
          </button>
        </MissingGuard>
        {error && <p className="text-red-600 text-xs" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="flex-1 space-y-4">
          {stale && <StaleResultNotice reasons={staleReasons} onRecompute={run} busy={loading} what="This stepwise selection" />}
          <StaleGuard stale={stale} reason={describeStale(staleReasons)}>
            <div className="panel space-y-3">
              <h4 className="font-semibold text-gray-900">
                Stepwise selection ({result.model_type}, {result.direction}, {result.criterion === "p" ? "p-value" : result.criterion.toUpperCase()})
              </h4>
              <p className="text-xs text-gray-600">
                <i>n</i> = <strong>{result.n_obs}</strong>
                {result.n_excluded ? <> ({result.n_excluded} rows excluded)</> : null}
                {result.final_aic != null && <> · final AIC: <strong>{result.final_aic.toFixed(2)}</strong></>}
                {result.outcome_event_level != null && (
                  <> · event: <strong>{result.outcome_event_level}</strong> vs {result.outcome_reference_level}</>
                )}
              </p>
              <div>
                <p className="text-xs text-gray-500 mb-1">Retained predictors ({result.n_selected})</p>
                {result.selected.length > 0 ? (
                  <div className="flex flex-wrap gap-1">
                    {result.selected.map((v) => (
                      <span key={v} className="px-2 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-xs font-mono text-indigo-800">{v}</span>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-gray-700">None: no candidate improved on the intercept-only model.</p>
                )}
              </div>
              {result.trace.length > 0 && <TraceTable trace={result.trace} />}
              {result.result_text && <p className="text-xs text-gray-700 leading-relaxed">{result.result_text}</p>}
              {(result.warnings ?? []).map((w) => (
                <p key={w} className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">{w}</p>
              ))}
              <InfoBanner>
                Stepwise selection is exploratory. The p-values and confidence intervals of a model refitted on the
                retained predictors are too optimistic, because the same data chose them. Prefer predictors fixed in
                advance, and check a selected model with bootstrap validation (Models, Validation). To get
                coefficients, fit the retained predictors in Models, Regression.
              </InfoBanner>
            </div>
          </StaleGuard>
        </div>
      )}
    </div>
  );
}
