import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { afterEach, describe, expect, it } from 'vitest'
import { server } from '../../test/server'
import { clearSession, installSession, makeSession } from '../../test/testUtils'
import CoxTimeVaryingPanel from './CoxTimeVaryingPanel'

afterEach(() => clearSession())

const longSession = () =>
  makeSession({
    columns: [
      { name: 'PID', dtype: 'int64', kind: 'numeric' },
      { name: 'START', dtype: 'float64', kind: 'numeric' },
      { name: 'STOP', dtype: 'float64', kind: 'numeric' },
      { name: 'EVENT', dtype: 'int64', kind: 'numeric' },
      { name: 'AGE', dtype: 'float64', kind: 'numeric' },
      { name: 'ARM', dtype: 'object', kind: 'categorical' },
    ],
    preview: [{ PID: 1, START: 0, STOP: 5, EVENT: 0, AGE: 60, ARM: 'treat' }],
  })

const response = {
  model: 'Cox Proportional Hazards (time-varying covariates)',
  n_intervals: 206, n_subjects: 100, n_events: 106, n_excluded: 0, log_likelihood: -426.54,
  coefficients: [
    { variable: 'AGE', log_hr: -0.0035, hr: 0.996, se: 0.0093, z: -0.381, p: 0.703, hr_ci_low: 0.978, hr_ci_high: 1.015, vif: 1.02 },
    { variable: 'ARM_treat', log_hr: 0.5, hr: 1.649, se: 0.2, z: 2.5, p: 0.012, hr_ci_low: 1.114, hr_ci_high: 2.44, vif: 6.4 },
  ],
  result_text: 'Cox regression with time-varying covariates on 100 subjects.',
}

async function pickStructure(user: ReturnType<typeof userEvent.setup>) {
  await user.selectOptions(screen.getByLabelText(/Subject id/), 'PID')
  await user.selectOptions(screen.getByLabelText(/Interval start/), 'START')
  await user.selectOptions(screen.getByLabelText(/Interval stop/), 'STOP')
  await user.selectOptions(screen.getByLabelText(/Event at stop/), 'EVENT')
}

describe('CoxTimeVaryingPanel', () => {
  it('sends the counting-process columns and shows hazard ratios with subject, interval and event counts', async () => {
    const session = longSession()
    installSession(session)
    let sent: Record<string, unknown> | undefined
    server.use(
      http.post('/api/models/survival/cox_tv', async ({ request }) => {
        sent = (await request.json()) as Record<string, unknown>
        return HttpResponse.json(response)
      }),
    )
    const user = userEvent.setup()
    render(<CoxTimeVaryingPanel session={session} />)

    await pickStructure(user)
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('checkbox', { name: 'ARM' }))
    await user.click(screen.getByRole('button', { name: 'Fit time-varying Cox' }))

    await waitFor(() => expect(screen.getByText(response.model)).toBeInTheDocument())
    expect(sent).toMatchObject({
      id_col: 'PID', start_col: 'START', stop_col: 'STOP', event_col: 'EVENT', predictors: ['AGE', 'ARM'],
    })
    expect(screen.getByText('1.649')).toBeInTheDocument()
    expect(screen.getByText('1.114 to 2.440')).toBeInTheDocument()
    expect(screen.getByText('206')).toBeInTheDocument()
    expect(screen.getByText('106')).toBeInTheDocument()
  })

  it('does not offer the structural columns as covariates and stays off until all four are set', async () => {
    const session = longSession()
    installSession(session)
    const user = userEvent.setup()
    render(<CoxTimeVaryingPanel session={session} />)
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    expect(screen.getByRole('button', { name: 'Fit time-varying Cox' })).toBeDisabled()
    await pickStructure(user)
    expect(screen.queryByRole('checkbox', { name: 'STOP' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Fit time-varying Cox' })).toBeEnabled()
  })

  it('shows the server message when the data are not in counting-process form', async () => {
    const session = longSession()
    installSession(session)
    server.use(
      http.post('/api/models/survival/cox_tv', () => HttpResponse.json({ detail: 'stop must exceed start' }, { status: 422 })),
    )
    const user = userEvent.setup()
    render(<CoxTimeVaryingPanel session={session} />)
    await pickStructure(user)
    await user.click(screen.getByRole('checkbox', { name: 'AGE' }))
    await user.click(screen.getByRole('button', { name: 'Fit time-varying Cox' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('stop must exceed start')
  })
})
