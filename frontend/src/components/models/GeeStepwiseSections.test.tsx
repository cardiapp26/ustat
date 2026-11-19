import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { afterEach, describe, expect, it } from 'vitest'
import { server } from '../../test/server'
import { clearSession, installSession, makeSession } from '../../test/testUtils'
import GeeSection from './GeeSection'
import StepwiseSection from './StepwiseSection'

afterEach(() => clearSession())

const ALL = ['QOL', 'EVENT', 'AGE', 'ARM', 'SITE']
const NUM = ['QOL', 'EVENT', 'AGE']

const session = () =>
  makeSession({
    columns: [
      { name: 'QOL', dtype: 'float64', kind: 'numeric' },
      { name: 'EVENT', dtype: 'int64', kind: 'numeric' },
      { name: 'AGE', dtype: 'float64', kind: 'numeric' },
      { name: 'ARM', dtype: 'object', kind: 'categorical' },
      { name: 'SITE', dtype: 'object', kind: 'categorical' },
    ],
    preview: [{ QOL: 70, EVENT: 0, AGE: 60, ARM: 'treat', SITE: 's1' }],
  })

const geeResponse = {
  n_obs: 100,
  n_clusters: 5,
  n_excluded: 0,
  family: 'binomial',
  cov_struct: 'exchangeable',
  cov_struct_used: 'exchangeable',
  coefficients: [
    { variable: 'const', estimate: -3.45, se: 1.42, z: -2.43, p: 0.015, ci_low: -6.25, ci_high: -0.66 },
    { variable: 'AGE', estimate: 0.6931, se: 0.2, z: 3.47, p: 0.0005, ci_low: 0.3, ci_high: 1.09 },
  ],
  warnings: ['Few clusters.'],
  result_text: 'GEE model with binomial family.',
}

const stepwiseResponse = {
  model_type: 'logistic',
  direction: 'both',
  criterion: 'aic',
  selected: ['AGE', 'ARM'],
  n_selected: 2,
  final_aic: 125.87,
  n_obs: 100,
  n_excluded: 0,
  outcome_event_level: '1',
  outcome_reference_level: '0',
  warnings: [],
  trace: [
    { step: 1, action: 'forward', selected: ['AGE'], aic: 130.2 },
    { step: 2, action: 'forward', selected: ['AGE', 'ARM'], aic: 125.87 },
  ],
  result_text: 'Stepwise both selection retained 2 predictors.',
}

describe('GeeSection', () => {
  it('sends family, working correlation and cluster, and shows odds ratios for a binomial fit', async () => {
    installSession(session())
    let sent: Record<string, unknown> | undefined
    server.use(
      http.post('/api/models/gee', async ({ request }) => {
        sent = (await request.json()) as Record<string, unknown>
        return HttpResponse.json(geeResponse)
      }),
    )
    const user = userEvent.setup()
    render(<GeeSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)

    await user.selectOptions(screen.getByLabelText(/Family/), 'binomial')
    await user.selectOptions(screen.getByLabelText('Outcome'), 'EVENT')
    await user.selectOptions(screen.getByLabelText(/Cluster/), 'SITE')
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('button', { name: 'Fit GEE' }))

    await waitFor(() => expect(screen.getByText('Generalized estimating equations')).toBeInTheDocument())
    expect(sent).toMatchObject({
      session_id: 's1', outcome: 'EVENT', predictors: ['AGE'], group_col: 'SITE',
      family: 'binomial', cov_struct: 'exchangeable',
    })
    // exp(0.6931) = 2.000; the intercept gets no odds ratio.
    expect(screen.getByText('2.000 (1.350 to 2.974)')).toBeInTheDocument()
    expect(screen.getByText('OR (95% CI)')).toBeInTheDocument()
    expect(screen.getByText('Few clusters.')).toBeInTheDocument()
  })

  it('offers categorical columns as the outcome only for a binomial fit', async () => {
    installSession(session())
    const user = userEvent.setup()
    render(<GeeSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)
    const outcome = screen.getByLabelText('Outcome')
    expect(within(outcome).queryByRole('option', { name: 'ARM' })).not.toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText(/Family/), 'binomial')
    expect(within(outcome).getByRole('option', { name: 'ARM' })).toBeInTheDocument()
  })

  it('keeps the run button off until a cluster column is chosen', async () => {
    installSession(session())
    const user = userEvent.setup()
    render(<GeeSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    expect(screen.getByRole('button', { name: 'Fit GEE' })).toBeDisabled()
  })

  it('shows the server message when the fit is refused', async () => {
    installSession(session())
    server.use(
      http.post('/api/models/gee', () => HttpResponse.json({ detail: 'Outcome must be 0/1' }, { status: 422 })),
    )
    const user = userEvent.setup()
    render(<GeeSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)
    await user.selectOptions(screen.getByLabelText(/Cluster/), 'SITE')
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('button', { name: 'Fit GEE' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Outcome must be 0/1')
  })
})

describe('StepwiseSection', () => {
  it('runs the selection and lists the retained predictors and the trace', async () => {
    installSession(session())
    let sent: Record<string, unknown> | undefined
    server.use(
      http.post('/api/models/stepwise', async ({ request }) => {
        sent = (await request.json()) as Record<string, unknown>
        return HttpResponse.json(stepwiseResponse)
      }),
    )
    const user = userEvent.setup()
    render(<StepwiseSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)

    await user.selectOptions(screen.getByLabelText(/Outcome/), 'EVENT')
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('checkbox', { name: 'ARM' }))
    await user.click(screen.getByRole('button', { name: 'Run stepwise' }))

    await waitFor(() => expect(screen.getByText('Retained predictors (2)')).toBeInTheDocument())
    expect(sent).toMatchObject({
      session_id: 's1', model_type: 'logistic', outcome: 'EVENT', candidates: ['AGE', 'ARM'],
      direction: 'both', criterion: 'aic',
    })
    // AIC runs do not send the p thresholds.
    expect(sent).not.toHaveProperty('p_enter')
    expect(screen.getByText('AGE + ARM')).toBeInTheDocument()
    expect(screen.getByText(/Stepwise selection is exploratory/)).toBeInTheDocument()
  })

  it('sends the entry and removal thresholds only for a p-value run', async () => {
    installSession(session())
    let sent: Record<string, unknown> | undefined
    server.use(
      http.post('/api/models/stepwise', async ({ request }) => {
        sent = (await request.json()) as Record<string, unknown>
        return HttpResponse.json({ ...stepwiseResponse, criterion: 'p' })
      }),
    )
    const user = userEvent.setup()
    render(<StepwiseSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)
    await user.selectOptions(screen.getByLabelText(/Criterion/), 'p')
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('checkbox', { name: 'ARM' }))
    await user.click(screen.getByRole('button', { name: 'Run stepwise' }))
    await waitFor(() => expect(sent).toBeDefined())
    expect(sent).toMatchObject({ criterion: 'p', p_enter: 0.05, p_remove: 0.1 })
  })

  it('needs at least two candidates', async () => {
    installSession(session())
    const user = userEvent.setup()
    render(<StepwiseSection sessionId="s1" allCols={ALL} numCols={NUM} defaultNumCols={NUM} />)
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    expect(screen.getByRole('button', { name: 'Run stepwise' })).toBeDisabled()
  })
})
