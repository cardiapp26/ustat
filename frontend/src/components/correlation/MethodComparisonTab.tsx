/**
 * Method comparison for two continuous measurements of the same quantity:
 * Bland-Altman limits of agreement, Deming and Passing-Bablok regression,
 * and Lin's concordance correlation coefficient.
 */
import { useState } from "react";
import Plot from "../../PlotComponent";
import { runBlandAltman, runConcordance, runDeming, runPassingBablok } from "../../api";
import { Tip, InfoBanner } from "../Tip";
import StaleResultNotice from "../StaleResultNotice";
import StaleGuard from "../StaleGuard";
import { usePlotLayout, usePalette } from "../../plotStyle";
import { fmtP } from "../../lib/format";
import { describeStale } from "../../lib/resultStamp";
import { usePersistedPanelState } from "../../hooks/usePersistedPanelState";
import { useStampedResult } from "../../hooks/useStampedResult";
import { requestErrorMessage } from "../models/requestError";
import type { PlotData } from "../../lib/plotTypes";

const PANEL = "correlation_method_comparison";
const DEFAULT_ERROR_RATIO = 1;
const PLOT_HEIGHT = 340;

interface Interval { low: number; high: number }

interface BlandAltmanResult {
  plot_data: { means: number[]; diffs: number[] };
  summary: { mean_diff: number; sd_diff: number; n: number };
  limits_of_agreement: { lower: number; upper: number; ci_loa_lower: Interval; ci_loa_upper: Interval };
  ci_mean_diff: Interval;
  bias_regression?: { slope: number; intercept: number; p: number; significant: boolean };
  result_text?: string;
}

interface RegressionResult {
  slope: number;
  intercept: number;
  ci_slope: Interval;
  ci_intercept: Interval;
  summary: { n: number };
  cusum_p?: number;
  result_text?: string;
}

interface ConcordanceResult {
  ccc: number;
  ci: Interval;
  precision: number;
  accuracy: number;
  interpretation_label: string;
  result_text?: string;
}

export interface MethodComparisonResult {
  method1: string;
  method2: string;
  blandAltman: BlandAltmanResult | null;
  deming: RegressionResult | null;
  passingBablok: RegressionResult | null;
  concordance: ConcordanceResult | null;
  /** Analyses that failed, keyed by their display name. */
  failures: Record<string, string>;
}

interface MethodComparisonTabProps {
  sessionId: string;
  columns: string[];
  defaultColumns: string[];
}

const ci = (i: Interval, digits = 3) => `${i.low.toFixed(digits)} to ${i.high.toFixed(digits)}`;
const contains = (i: Interval, value: number) => i.low <= value && value <= i.high;

async function settle<T>(name: string, call: () => Promise<{ data: unknown }>, failures: Record<string, string>): Promise<T | null> {
  try {
    return (await call()).data as T;
  } catch (e: unknown) {
    failures[name] = requestErrorMessage(e);
    return null;
  }
}

function BlandAltmanCard({ data, method1, method2 }: { data: BlandAltmanResult; method1: string; method2: string }) {
  const layout = usePlotLayout();
  const palette = usePalette();
  const { lower, upper } = data.limits_of_agreement;
  const bias = data.summary.mean_diff;
  const hline = (y: number, dash: "solid" | "dash") => ({
    type: "line" as const, xref: "paper" as const, x0: 0, x1: 1, yref: "y" as const, y0: y, y1: y,
    line: { color: dash === "solid" ? palette[1] ?? "#dc2626" : "#6b7280", width: 1.5, dash },
  });
  return (
    <div className="panel space-y-3">
      <h4 className="font-semibold text-gray-900">Bland-Altman</h4>
      <Plot
        data={[{
          type: "scatter", mode: "markers", x: data.plot_data.means, y: data.plot_data.diffs,
          marker: { color: palette[0], size: 6, opacity: 0.7 }, name: "Subjects",
        } as PlotData]}
        layout={{
          ...layout, height: PLOT_HEIGHT, showlegend: false, margin: { t: 20, r: 20, b: 50, l: 60 },
          xaxis: { title: { text: `Mean of ${method1} and ${method2}` } },
          yaxis: { title: { text: `${method1} minus ${method2}` } },
          shapes: [hline(bias, "solid"), hline(lower, "dash"), hline(upper, "dash")],
        }}
        style={{ width: "100%" }}
        useResizeHandler
        config={{ responsive: true, displayModeBar: false }}
      />
      <p className="text-xs text-gray-700">
        Bias (mean difference): <strong>{bias.toFixed(3)}</strong> (95% CI {ci(data.ci_mean_diff)}), SD {data.summary.sd_diff.toFixed(3)},{" "}
        <i>n</i> = {data.summary.n}. Limits of agreement: <strong>{lower.toFixed(3)}</strong> (95% CI {ci(data.limits_of_agreement.ci_loa_lower)}){" "}
        to <strong>{upper.toFixed(3)}</strong> (95% CI {ci(data.limits_of_agreement.ci_loa_upper)}).
      </p>
      {data.bias_regression && (
        <p className="text-xs text-gray-600">
          Proportional bias (difference regressed on mean): slope {data.bias_regression.slope.toFixed(3)}, <i>p</i> {fmtP(data.bias_regression.p)}
          {data.bias_regression.significant ? ". The difference changes with the size of the measurement." : "."}
        </p>
      )}
    </div>
  );
}

function RegressionCard({ title, data, note }: { title: string; data: RegressionResult; note?: string }) {
  const slopeOk = contains(data.ci_slope, 1);
  const interceptOk = contains(data.ci_intercept, 0);
  return (
    <div className="panel space-y-2 flex-1">
      <h4 className="font-semibold text-gray-900">{title}</h4>
      <p className="text-xs text-gray-700">
        Slope <strong>{data.slope.toFixed(3)}</strong> (95% CI {ci(data.ci_slope)})<br />
        Intercept <strong>{data.intercept.toFixed(3)}</strong> (95% CI {ci(data.ci_intercept)})<br />
        <i>n</i> = {data.summary.n}
      </p>
      <p className="text-xs text-gray-600">
        {slopeOk ? "No proportional difference (slope CI includes 1)." : "Proportional difference (slope CI excludes 1)."}{" "}
        {interceptOk ? "No constant difference (intercept CI includes 0)." : "Constant difference (intercept CI excludes 0)."}
      </p>
      {data.cusum_p != null && (
        <p className="text-xs text-gray-600">
          Linearity (cusum test): <i>p</i> {fmtP(data.cusum_p)}{data.cusum_p < 0.05 ? ". The relation is not linear; the fit is not valid." : "."}
        </p>
      )}
      {note && <p className="text-[11px] text-gray-500">{note}</p>}
    </div>
  );
}

export default function MethodComparisonTab({ sessionId, columns, defaultColumns }: MethodComparisonTabProps) {
  const [method1, setMethod1] = usePersistedPanelState(PANEL, "method1", defaultColumns[0] ?? "");
  const [method2, setMethod2] = usePersistedPanelState(PANEL, "method2", defaultColumns[1] ?? "");
  const [errorRatio, setErrorRatio] = usePersistedPanelState(PANEL, "errorRatio", DEFAULT_ERROR_RATIO);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runParams = { method1, method2, errorRatio };
  const { result, setResult, stale, staleReasons } = useStampedResult<MethodComparisonResult>(PANEL, runParams);
  const ready = Boolean(method1 && method2 && method1 !== method2 && errorRatio > 0);

  const run = async () => {
    if (!ready) { setError("Select two different numeric columns"); return; }
    setLoading(true); setError(""); setResult(null);
    const pair = { session_id: sessionId, method1, method2 };
    const failures: Record<string, string> = {};
    const [blandAltman, deming, passingBablok, concordance] = await Promise.all([
      settle<BlandAltmanResult>("Bland-Altman", () => runBlandAltman(pair), failures),
      settle<RegressionResult>("Deming regression", () => runDeming({ ...pair, error_ratio: errorRatio }), failures),
      settle<RegressionResult>("Passing-Bablok regression", () => runPassingBablok(pair), failures),
      settle<ConcordanceResult>("Lin's concordance", () => runConcordance(pair), failures),
    ]);
    setLoading(false);
    if (!blandAltman && !deming && !passingBablok && !concordance) {
      setError(Object.values(failures)[0] ?? "Request failed");
      return;
    }
    setResult({ method1, method2, blandAltman, deming, passingBablok, concordance, failures });
  };

  return (
    <div className="flex gap-4 h-full overflow-y-auto">
      <div className="w-64 flex-shrink-0 panel space-y-3 self-start">
        <h3 className="text-sm font-semibold text-gray-700">Method comparison</h3>
        <p className="text-[11px] text-gray-500 leading-snug">
          Two measurements of the same quantity on the same subjects, in the same units.
          A high correlation does not show agreement; these methods do.
        </p>
        <div>
          <label htmlFor="mc-method1" className="text-xs text-gray-400 block mb-1">Method 1 (reference, x)</label>
          <select id="mc-method1" className="select w-full" value={method1} onChange={(e) => setMethod1(e.target.value)}>
            {!method1 && <option value="">Select column</option>}
            {columns.map((c) => <option key={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="mc-method2" className="text-xs text-gray-400 block mb-1">Method 2 (new, y)</label>
          <select id="mc-method2" className="select w-full" value={method2} onChange={(e) => setMethod2(e.target.value)}>
            {!method2 && <option value="">Select column</option>}
            {columns.map((c) => <option key={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label htmlFor="mc-error-ratio" className="text-xs text-gray-400 block mb-1">
            Deming error ratio (λ)
            <Tip text="Ratio of the two methods' measurement-error variances. 1 assumes both are equally imprecise (orthogonal regression). Use a value from replicate measurements when you have one." wide />
          </label>
          <input id="mc-error-ratio" type="number" className="input w-full text-xs" min={0.01} step={0.1}
            value={errorRatio} onChange={(e) => setErrorRatio(Number(e.target.value))} />
        </div>
        <button className="btn-primary w-full" onClick={run} disabled={loading || !ready}>
          {loading ? "Comparing…" : "Compare methods"}
        </button>
        {error && <p className="text-red-600 text-xs" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="flex-1 space-y-4 min-w-0">
          {stale && <StaleResultNotice reasons={staleReasons} onRecompute={run} busy={loading} what="This method comparison" />}
          <StaleGuard stale={stale} reason={describeStale(staleReasons)}>
            <div className="space-y-4">
              {Object.entries(result.failures).map(([name, message]) => (
                <p key={name} className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1" role="status">
                  {name} could not be computed: {message}
                </p>
              ))}
              {result.blandAltman && <BlandAltmanCard data={result.blandAltman} method1={result.method1} method2={result.method2} />}
              <div className="flex gap-4">
                {result.deming && (
                  <RegressionCard title="Deming regression" data={result.deming}
                    note="Allows measurement error in both methods; assumes roughly normal errors." />
                )}
                {result.passingBablok && (
                  <RegressionCard title="Passing-Bablok regression" data={result.passingBablok}
                    note="Rank-based: robust to outliers and makes no distribution assumption." />
                )}
              </div>
              {result.concordance && (
                <div className="panel space-y-2">
                  <h4 className="font-semibold text-gray-900">Lin's concordance correlation coefficient</h4>
                  <p className="text-xs text-gray-700">
                    CCC <strong>{result.concordance.ccc.toFixed(3)}</strong> (95% CI {ci(result.concordance.ci)}), agreement:{" "}
                    <strong>{result.concordance.interpretation_label}</strong>. Precision (Pearson r) {result.concordance.precision.toFixed(3)},
                    accuracy (bias correction) {result.concordance.accuracy.toFixed(3)}.
                  </p>
                </div>
              )}
              <InfoBanner>
                Decide the largest difference that would not matter clinically <strong>before</strong> looking: the
                methods are interchangeable only if the limits of agreement fall inside it.
              </InfoBanner>
            </div>
          </StaleGuard>
        </div>
      )}
    </div>
  );
}
