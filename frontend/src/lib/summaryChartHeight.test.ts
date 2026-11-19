import { describe, expect, it } from 'vitest'
import {
  SUMMARY_CHART_CHROME, SUMMARY_CHART_MAX_HEIGHT, SUMMARY_CHART_MIN_HEIGHT, fitSummaryChartHeight,
} from './summaryChartHeight'

describe('fitSummaryChartHeight', () => {
  it('keeps the design height when the frame has room for it', () => {
    expect(fitSummaryChartHeight(520)).toBe(SUMMARY_CHART_MAX_HEIGHT)
    expect(fitSummaryChartHeight(900)).toBe(SUMMARY_CHART_MAX_HEIGHT)
  })

  it('shrinks the chart so it and its controls fit a shorter frame', () => {
    const frame = 400
    const chart = fitSummaryChartHeight(frame)
    expect(chart).toBe(frame - SUMMARY_CHART_CHROME)
    expect(chart + SUMMARY_CHART_CHROME).toBeLessThanOrEqual(frame)
  })

  it('stops at a readable minimum and lets the frame scroll', () => {
    expect(fitSummaryChartHeight(250)).toBe(SUMMARY_CHART_MIN_HEIGHT)
  })

  it('falls back to the design height before the frame has been measured', () => {
    expect(fitSummaryChartHeight(0)).toBe(SUMMARY_CHART_MAX_HEIGHT)
    expect(fitSummaryChartHeight(Number.NaN)).toBe(SUMMARY_CHART_MAX_HEIGHT)
  })
})
