import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { afterEach, describe, expect, it } from 'vitest'
import { server } from '../../test/server'
import { clearSession, installSession, makeSession } from '../../test/testUtils'
import FleissKappaTab from './FleissKappaTab'
import MethodComparisonTab from './MethodComparisonTab'

afterEach(() => clearSession())

const fleissResponse = {
  kappa: 0.179, ci_low: 0.066, ci_high: 0.292, se: 0.058, z: 3.1, p: 0.0019,
  n_subjects: 100, n_raters: 3, n_categories: 2,
  per_category: [
    { category: '0', kappa: 0.179, prevalence: 0.663 },
    { category: '1', kappa: 0.179, prevalence: 0.337 },
  ],
  interpretation: 'Slight',
  result_text: "Fleiss' kappa for 3 raters on 100 subjects = 0.179.",
}

const interval = (low: number, high: number) => ({ low, high })
const blandAltman = {
  plot_data: { means: [1, 2, 3], diffs: [0.1, -0.2, 0.3] },
  summary: { mean_diff: 5.882, sd_diff: 3.535, n: 96 },
  limits_of_agreement: { lower: -1.047, upper: 12.811, ci_loa_lower: interval(-2.275, 0.182), ci_loa_upper: interval(11.583, 14.04) },
  ci_mean_diff: interval(5.166, 6.598),
  bias_regression: { slope: 0.348, intercept: 2.89, p: 0.034, significant: true },
}
const deming = { slope: 0.423, intercept: 0.78, ci_slope: interval(0.045, 0.801), ci_intercept: interval(-3.7, 5.26), summary: { n: 96 } }
const passingBablok = { slope: 0.776, intercept: -3.212, ci_slope: interval(0.533, 1.042), ci_intercept: interval(-6.445, -0.577), summary: { n: 96 }, cusum_p: 0.996 }
const concordance = { ccc: 0.069, ci: interval(-0.134, 0.266), precision: 0.223, accuracy: 0.309, interpretation_label: 'poor' }

describe('FleissKappaTab', () => {
  it('sends the chosen rater columns and shows kappa with the per-category table', async () => {
    installSession(makeSession())
    let sent: Record<string, unknown> | undefined
    server.use(
      http.post('/api/stats/fleiss_kappa', async ({ request }) => {
        sent = (await request.json()) as Record<string, unknown>
        return HttpResponse.json(fleissResponse)
      }),
    )
    const user = userEvent.setup()
    render(<FleissKappaTab sessionId="s1" columns={['R1', 'R2', 'R3', 'AGE']} />)

    const runButton = screen.getByRole('button', { name: "Compute Fleiss' κ" })
    expect(runButton).toBeDisabled()
    for (const c of ['R1', 'R2', 'R3']) await user.click(screen.getByRole('checkbox', { name: c }))
    await user.click(runButton)

    // The overall kappa, then one row per category.
    await waitFor(() => expect(screen.getAllByText('0.179')).toHaveLength(3))
    expect(sent).toEqual({ session_id: 's1', rater_cols: ['R1', 'R2', 'R3'] })
    expect(screen.getByText('0.066 to 0.292')).toBeInTheDocument()
    expect(screen.getByText('66.3%')).toBeInTheDocument()
    expect(screen.getByText('Slight')).toBeInTheDocument()
  })

  it('shows the server message on failure', async () => {
    installSession(makeSession())
    server.use(
      http.post('/api/stats/fleiss_kappa', () => HttpResponse.json({ detail: 'Raters use different categories' }, { status: 422 })),
    )
    const user = userEvent.setup()
    render(<FleissKappaTab sessionId="s1" columns={['R1', 'R2']} />)
    await user.click(screen.getByRole('checkbox', { name: 'R1' }))
    await user.click(screen.getByRole('checkbox', { name: 'R2' }))
    await user.click(screen.getByRole('button', { name: "Compute Fleiss' κ" }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Raters use different categories')
  })
})

describe('MethodComparisonTab', () => {
  const columns = ['M1', 'M2', 'AGE']

  it('runs the four analyses on the chosen pair and reads slope and intercept against 1 and 0', async () => {
    installSession(makeSession())
    const bodies: Record<string, Record<string, unknown>> = {}
    const capture = (name: string, payload: object) =>
      http.post(`/api/agreement/${name}`, async ({ request }) => {
        bodies[name] = (await request.json()) as Record<string, unknown>
        return HttpResponse.json(payload)
      })
    server.use(
      capture('bland_altman', blandAltman), capture('deming', deming),
      capture('passing_bablok', passingBablok), capture('concordance', concordance),
    )
    const user = userEvent.setup()
    render(<MethodComparisonTab sessionId="s1" columns={columns} defaultColumns={columns} />)
    await user.click(screen.getByRole('button', { name: 'Compare methods' }))

    await waitFor(() => expect(screen.getByText('Bland-Altman')).toBeInTheDocument())
    expect(bodies.bland_altman).toEqual({ session_id: 's1', method1: 'M1', method2: 'M2' })
    expect(bodies.deming).toMatchObject({ method1: 'M1', method2: 'M2', error_ratio: 1 })
    expect(screen.getByText('5.882')).toBeInTheDocument()
    // Deming slope CI 0.045 to 0.801 excludes 1; Passing-Bablok 0.533 to 1.042 includes it.
    expect(screen.getAllByText(/Proportional difference \(slope CI excludes 1\)/)).toHaveLength(1)
    expect(screen.getAllByText(/No proportional difference \(slope CI includes 1\)/)).toHaveLength(1)
    expect(screen.getByText(/Constant difference \(intercept CI excludes 0\)/)).toBeInTheDocument()
    expect(screen.getByText('poor')).toBeInTheDocument()
  })

  it('keeps the analyses that worked and names the one that failed', async () => {
    installSession(makeSession())
    server.use(
      http.post('/api/agreement/bland_altman', () => HttpResponse.json(blandAltman)),
      http.post('/api/agreement/deming', () => HttpResponse.json(deming)),
      http.post('/api/agreement/passing_bablok', () => HttpResponse.json({ detail: 'Too many ties' }, { status: 400 })),
      http.post('/api/agreement/concordance', () => HttpResponse.json(concordance)),
    )
    const user = userEvent.setup()
    render(<MethodComparisonTab sessionId="s1" columns={columns} defaultColumns={columns} />)
    await user.click(screen.getByRole('button', { name: 'Compare methods' }))
    expect(await screen.findByRole('status')).toHaveTextContent('Passing-Bablok regression could not be computed: Too many ties')
    expect(screen.getByText('Deming regression')).toBeInTheDocument()
  })

  it('refuses the same column twice', async () => {
    installSession(makeSession())
    const user = userEvent.setup()
    render(<MethodComparisonTab sessionId="s1" columns={columns} defaultColumns={columns} />)
    await user.selectOptions(screen.getByLabelText(/Method 2/), 'M1')
    expect(screen.getByRole('button', { name: 'Compare methods' })).toBeDisabled()
  })
})
