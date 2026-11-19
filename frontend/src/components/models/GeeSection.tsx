/**
 * Generalized estimating equations: a population-averaged model for
 * clustered or repeated observations. One section of Models & Diagnostics.
 */
import { useState } from "react";
import { runGEE } from "../../api";
import { Tip, InfoBanner } from "../Tip";
import { MissingGuard, type ImputationStrategy } from "../MissingGuard";
import StaleResultNotice from "../StaleResultNotice";
import StaleGuard from "../StaleGuard";
import { fmtP } from "../../lib/format";
import { describeStale } from "../../lib/resultStamp";
import { usePersistedPanelState } from "../../hooks/usePersistedPanelState";
import { useStampedResult } from "../../hooks/useStampedResult";
import { requestErrorMessage } from "./requestError";

const PANEL = "visual_model_gee";

type Family = "gaussian" | "binomial" | "poisson";
type CovStruct = "exchangeable" | "independence" | "ar";

const FAMILIES: { id: Family; label: string; effect: string | null; hint: string }[] = [
  { id: "gaussian", label: "Gaussian (continuous)", effect: null, hint: "Continuous outcome; coefficients are mean differences." },
  { id: "binomial", label: "Binomial (0/1)", effect: "OR", hint: "Binary outcome; exp(β) is a population-averaged odds ratio." },
  { id: "poisson", label: "Poisson (count)", effect: "IRR", hint: "Count outcome; exp(β) is an incidence rate ratio." },
];

const COV_STRUCTS: { id: CovStruct; label: string }[] = [
  { id: "exchangeable", label: "Exchangeable" },
  { id: "independence", label: "Independence" },
  { id: "ar", label: "AR(1)" },
];

interface GeeCoefficient {
  variable: string;
  estimate: number;
  se: number;
  z: number;
  p: number;
  ci_low: number;
  ci_high: number;
}

export interface GeeResult {
  n_obs: number;
  n_clusters: number;
  n_excluded?: number;
  family: Family;
  cov_struct: string;
  cov_struct_used?: string;
  coefficients: GeeCoefficient[];
  warnings?: string[];
  result_text?: string;
}

function CoefficientTable({ rows, effect }: { rows: GeeCoefficient[]; effect: string | null }) {
  const hd = "pb-1.5 pr-3 font-medium text-xs text-gray-500 text-left";
  return (
    <div className="overflow-auto rounded border border-gray-200">
      <table>
        <thead>
          <tr>
            <th className={hd}>Variable</th>
            <th className={hd}>β</th>
            <th className={hd}>SE</th>
            <th className={hd}>95% CI</th>
            {effect && <th className={hd}>{effect} (95% CI)</th>}
            <th className={hd}>z</th>
            <th className={hd}><i>p</i></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr key={c.variable} className="border-b border-gray-100 hover:bg-gray-50">
              <td className="font-mono text-xs text-gray-900 pr-3 py-1">{c.variable}</td>
              <td className="pr-3 font-mono">{c.estimate.toFixed(4)}</td>
              <td className="pr-3">{c.se.toFixed(4)}</td>
              <td className="pr-3">{c.ci_low.toFixed(3)} to {c.ci_high.toFixed(3)}</td>
              {effect && (
                <td className="pr-3">
                  {c.variable === "const"
                    ? ""
                    : `${Math.exp(c.estimate).toFixed(3)} (${Math.exp(c.ci_low).toFixed(3)} to ${Math.exp(c.ci_high).toFixed(3)})`}
                </td>
              )}
              <td className="pr-3">{c.z.toFixed(3)}</td>
              <td className="pr-3"><span className={c.p < 0.05 ? "badge-sig" : "badge-ns"}>{fmtP(c.p)}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function GeeSection({ sessionId, allCols, numCols, defaultNumCols }: {
  sessionId: string; allCols: string[]; numCols: string[]; defaultNumCols: string[];
}) {
  const [family, setFamily] = usePersistedPanelState<Family>(PANEL, "family", "gaussian");
  const [covStruct, setCovStruct] = usePersistedPanelState<CovStruct>(PANEL, "covStruct", "exchangeable");
  const [outcome, setOutcome] = usePersistedPanelState(PANEL, "outcome", defaultNumCols[0] ?? "");
  const [groupCol, setGroupCol] = usePersistedPanelState(PANEL, "groupCol", "");
  const [predictors, setPredictors] = usePersistedPanelState<string[]>(PANEL, "predictors", []);
  const [imputation, setImputation] = usePersistedPanelState<ImputationStrategy>(PANEL, "imputation", "listwise");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // A column cannot be the outcome or the cluster and a predictor at once.
  const fitPredictors = predictors.filter((c) => c !== outcome && c !== groupCol && allCols.includes(c));
  const runParams = { family, covStruct, outcome, groupCol, predictors: fitPredictors, imputation };
  const { result, setResult, stale, staleReasons } = useStampedResult<GeeResult>(PANEL, runParams);

  const toggle = (c: string) => setPredictors((p) => (p.includes(c) ? p.filter((x) => x !== c) : [...p, c]));
  // A 0/1 column is usually typed categorical, so a binomial fit offers every column.
  const outcomeChoices = family === "binomial" ? allCols : numCols;
  const ready = Boolean(groupCol && fitPredictors.length > 0) && outcomeChoices.includes(outcome);
  const familyInfo = FAMILIES.find((f) => f.id === family) ?? FAMILIES[0];

  const run = async () => {
    if (!ready) { setError("Select an outcome, a cluster column and at least one predictor"); return; }
    setLoading(true); setError(""); setResult(null);
    try {
      const r = await runGEE({
        session_id: sessionId, outcome, predictors: fitPredictors, group_col: groupCol,
        family, cov_struct: covStruct, imputation,
      });
      setResult(r.data as GeeResult);
    } catch (e: unknown) {
      setError(requestErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const resultEffect = FAMILIES.find((f) => f.id === result?.family)?.effect ?? null;

  return (
    <div className="flex gap-4">
      <div className="w-56 flex-shrink-0 panel space-y-3">
        <h3 className="text-sm font-semibold text-gray-700">GEE (population-averaged)</h3>

        <div>
          <label htmlFor="gee-family" className="text-xs text-gray-400 block mb-1">
            Family
            <Tip text={familyInfo.hint} wide />
          </label>
          <select id="gee-family" className="select w-full text-xs" value={family}
            onChange={(e) => { setFamily(e.target.value as Family); setResult(null); }}>
            {FAMILIES.map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
          </select>
        </div>

        <div>
          <label htmlFor="gee-cov" className="text-xs text-gray-400 block mb-1">
            Working correlation
            <Tip text="Exchangeable: every pair within a cluster equally correlated (centres, families). AR(1): correlation decays with distance between repeated visits; rows must be in visit order. Independence: no within-cluster correlation, robust SEs only." wide />
          </label>
          <select id="gee-cov" className="select w-full text-xs" value={covStruct}
            onChange={(e) => setCovStruct(e.target.value as CovStruct)}>
            {COV_STRUCTS.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
          </select>
        </div>

        <div>
          <label htmlFor="gee-outcome" className="text-xs text-gray-400 block mb-1">Outcome</label>
          <select id="gee-outcome" className="select w-full" value={outcome} onChange={(e) => setOutcome(e.target.value)}>
            {!outcomeChoices.includes(outcome) && <option value={outcome}>Select outcome</option>}
            {outcomeChoices.map((c) => <option key={c}>{c}</option>)}
          </select>
        </div>

        <div>
          <label htmlFor="gee-group" className="text-xs text-gray-400 block mb-1">
            Cluster / subject column
            <Tip text="The unit observations are grouped by: a patient id for repeated visits, or a centre, family or practice. It needs several rows per value." wide />
          </label>
          <select id="gee-group" className="select w-full" value={groupCol} onChange={(e) => setGroupCol(e.target.value)}>
            <option value="">Select cluster column</option>
            {allCols.filter((c) => c !== outcome).map((c) => <option key={c}>{c}</option>)}
          </select>
        </div>

        <div>
          <span className="text-xs text-gray-400 block mb-1">Predictors</span>
          <div className="max-h-40 overflow-y-auto space-y-0.5">
            {allCols.filter((c) => c !== outcome && c !== groupCol).map((c) => (
              <label key={c} className="flex items-center gap-1.5 text-xs cursor-pointer">
                <input type="checkbox" className="accent-indigo-500" checked={predictors.includes(c)} onChange={() => toggle(c)} />
                <span className="text-gray-700 truncate">{c}</span>
              </label>
            ))}
          </div>
        </div>

        <MissingGuard sessionId={sessionId} columns={[outcome, groupCol, ...fitPredictors].filter(Boolean)}
          imputation={imputation} onImputation={setImputation}>
          <button className="btn-primary w-full" onClick={run} disabled={loading || !ready}>
            {loading ? "Fitting…" : "Fit GEE"}
          </button>
        </MissingGuard>
        {error && <p className="text-red-600 text-xs" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="flex-1 space-y-4">
          {stale && <StaleResultNotice reasons={staleReasons} onRecompute={run} busy={loading} what="This GEE model" />}
          <StaleGuard stale={stale} reason={describeStale(staleReasons)}>
            <div className="panel space-y-3">
              <h4 className="font-semibold text-gray-900">Generalized estimating equations</h4>
              <p className="text-xs text-gray-600">
                <i>n</i> = <strong>{result.n_obs}</strong> observations in <strong>{result.n_clusters}</strong> clusters
                {result.n_excluded ? <> ({result.n_excluded} rows excluded)</> : null}
                {" · "}family: <strong>{result.family}</strong>
                {" · "}working correlation: <strong>{result.cov_struct_used ?? result.cov_struct}</strong>
              </p>
              <CoefficientTable rows={result.coefficients} effect={resultEffect} />
              {result.result_text && <p className="text-xs text-gray-700 leading-relaxed">{result.result_text}</p>}
              {(result.warnings ?? []).map((w) => (
                <p key={w} className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">{w}</p>
              ))}
              <InfoBanner>
                Standard errors are cluster-robust (sandwich). Coefficients describe the <strong>average</strong> effect
                across the population, not the effect within one subject; use a mixed model for the latter. With few
                clusters (under about 40) the robust SEs run small.
              </InfoBanner>
            </div>
          </StaleGuard>
        </div>
      )}
    </div>
  );
}
