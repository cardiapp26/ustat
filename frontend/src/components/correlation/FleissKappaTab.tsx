/** Fleiss' kappa: chance-corrected agreement among three or more raters. */
import { useState } from "react";
import { runFleissKappa } from "../../api";
import { InfoBanner } from "../Tip";
import StaleResultNotice from "../StaleResultNotice";
import StaleGuard from "../StaleGuard";
import CopyTextButton from "../CopyTextButton";
import { fmtP } from "../../lib/format";
import { describeStale } from "../../lib/resultStamp";
import { usePersistedPanelState } from "../../hooks/usePersistedPanelState";
import { useStampedResult } from "../../hooks/useStampedResult";
import { requestErrorMessage } from "../models/requestError";

const PANEL = "correlation_fleiss";
const MIN_RATERS = 2;

interface CategoryKappa {
  category: string;
  kappa: number;
  prevalence: number;
}

export interface FleissResult {
  kappa: number;
  ci_low: number;
  ci_high: number;
  se: number;
  z: number;
  p: number;
  n_subjects: number;
  n_raters: number;
  n_categories: number;
  per_category?: CategoryKappa[];
  interpretation: string;
  result_text?: string;
}

interface FleissKappaTabProps {
  sessionId: string;
  columns: string[];
}

export default function FleissKappaTab({ sessionId, columns }: FleissKappaTabProps) {
  const [raters, setRaters] = usePersistedPanelState<string[]>(PANEL, "raters", []);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const raterCols = raters.filter((c) => columns.includes(c));
  const { result, setResult, stale, staleReasons } = useStampedResult<FleissResult>(PANEL, { raters: raterCols });

  const toggle = (c: string) => setRaters((p) => (p.includes(c) ? p.filter((x) => x !== c) : [...p, c]));
  const ready = raterCols.length >= MIN_RATERS;

  const run = async () => {
    if (!ready) { setError(`Select at least ${MIN_RATERS} rater columns`); return; }
    setLoading(true); setError(""); setResult(null);
    try {
      const r = await runFleissKappa({ session_id: sessionId, rater_cols: raterCols });
      setResult(r.data as FleissResult);
    } catch (e: unknown) {
      setError(requestErrorMessage(e));
    } finally {
      setLoading(false);
    }
  };

  const hd = "pb-1.5 pr-3 font-medium text-xs text-gray-500 text-left";

  return (
    <div className="flex gap-4 h-full overflow-y-auto">
      <div className="w-64 flex-shrink-0 panel space-y-3 self-start">
        <h3 className="text-sm font-semibold text-gray-700">Fleiss' κ (multiple raters)</h3>
        <p className="text-[11px] text-gray-500 leading-snug">
          One column per rater, one row per subject, every column using the same categories.
          For exactly two raters Cohen's κ is the usual choice.
        </p>
        <div>
          <span className="text-xs text-gray-400 block mb-1">Rater columns ({raterCols.length} selected)</span>
          <div className="max-h-64 overflow-y-auto space-y-0.5">
            {columns.map((c) => (
              <label key={c} className="flex items-center gap-1.5 text-xs cursor-pointer">
                <input type="checkbox" className="accent-indigo-500" checked={raters.includes(c)} onChange={() => toggle(c)} />
                <span className="text-gray-700 truncate">{c}</span>
              </label>
            ))}
          </div>
        </div>
        <button className="btn-primary w-full" onClick={run} disabled={loading || !ready}>
          {loading ? "Computing…" : "Compute Fleiss' κ"}
        </button>
        {error && <p className="text-red-600 text-xs" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="flex-1 space-y-4">
          {stale && <StaleResultNotice reasons={staleReasons} onRecompute={run} busy={loading} what="This Fleiss' kappa" />}
          <StaleGuard stale={stale} reason={describeStale(staleReasons)}>
            <div className="panel space-y-3">
              <h4 className="font-semibold text-gray-900">Fleiss' κ</h4>
              <div className="grid grid-cols-4 gap-3">
                {([
                  ["κ", result.kappa.toFixed(3)],
                  ["95% CI", `${result.ci_low.toFixed(3)} to ${result.ci_high.toFixed(3)}`],
                  ["z", result.z.toFixed(2)],
                  ["p", fmtP(result.p)],
                ] as const).map(([k, v]) => (
                  <div key={k} className="bg-gray-50 border border-gray-200 rounded-lg p-3">
                    <p className="text-xs text-gray-400">{k}</p>
                    <p className="font-semibold text-gray-900 text-sm">{v}</p>
                  </div>
                ))}
              </div>
              <p className="text-xs text-gray-600">
                <strong>{result.n_raters}</strong> raters, <strong>{result.n_subjects}</strong> subjects,{" "}
                <strong>{result.n_categories}</strong> categories · agreement: <strong>{result.interpretation}</strong>
              </p>
              {result.per_category && result.per_category.length > 0 && (
                <div className="overflow-auto rounded border border-gray-200">
                  <table>
                    <thead>
                      <tr>
                        <th className={hd}>Category</th>
                        <th className={hd}>κ for this category</th>
                        <th className={hd}>Share of ratings</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.per_category.map((c) => (
                        <tr key={c.category} className="border-b border-gray-100">
                          <td className="pr-3 py-1 font-mono text-xs">{c.category}</td>
                          <td className="pr-3">{c.kappa.toFixed(3)}</td>
                          <td className="pr-3">{(c.prevalence * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {result.result_text && (
                <div className="flex items-start gap-2">
                  <p className="text-xs text-gray-700 leading-relaxed flex-1">{result.result_text}</p>
                  <CopyTextButton text={result.result_text} />
                </div>
              )}
              <InfoBanner>
                Landis and Koch: above 0.80 almost perfect, 0.61 to 0.80 substantial, 0.41 to 0.60 moderate,
                0.21 to 0.40 fair. κ falls when one category dominates, even with high raw agreement.
              </InfoBanner>
            </div>
          </StaleGuard>
        </div>
      )}
    </div>
  );
}
