/**
 * How tall a Summary chart is drawn inside its resizable frame.
 *
 * The charts used a fixed 360px while the frame around them shrinks with the
 * window, so on a laptop at 100% zoom the first chart was cut off and had to
 * be scrolled inside its own frame. The chart now takes what the frame leaves
 * after its own controls, within sensible bounds.
 */
import { createContext, useContext } from "react";

/** The height the Summary charts were designed at; never drawn taller by default. */
export const SUMMARY_CHART_MAX_HEIGHT = 360;
/** Below this a chart stops being readable; the frame scrolls instead. */
export const SUMMARY_CHART_MIN_HEIGHT = 220;
/** Frame padding plus the chart's label editor and size sliders above the plot. */
export const SUMMARY_CHART_CHROME = 112;

/** Chart height that lets one chart and its controls fit in a frame `frameHeight` tall. */
export function fitSummaryChartHeight(frameHeight: number): number {
  if (!Number.isFinite(frameHeight) || frameHeight <= 0) return SUMMARY_CHART_MAX_HEIGHT;
  const room = Math.floor(frameHeight - SUMMARY_CHART_CHROME);
  return Math.max(SUMMARY_CHART_MIN_HEIGHT, Math.min(SUMMARY_CHART_MAX_HEIGHT, room));
}

export const SummaryChartHeightContext = createContext<number>(SUMMARY_CHART_MAX_HEIGHT);

export function useSummaryChartHeight(): number {
  return useContext(SummaryChartHeightContext);
}
