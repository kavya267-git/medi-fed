/** DP-SGD privacy budget: the hospital meter, the round table's column and the "used of" text. */
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ParticipantsTable, privacyUsed } from '../pages/FederatedLearning'
import { PrivacyBudget } from '../pages/HospitalDetail'

describe('privacy budget', () => {
  it('shows one meter per model with the share used, and says when a budget is used up', () => {
    render(
      <PrivacyBudget
        budget={{
          budgets: [
            { modality: 'ehr', epsilon_spent: 4.73, max_epsilon: 10, delta: 1e-5, used_share: 0.473, rounds_with_dp: 1, exhausted: false },
            { modality: 'diabetes', epsilon_spent: 9.7, max_epsilon: 9.7, delta: 1e-5, used_share: 1, rounds_with_dp: 2, exhausted: true },
          ],
        }}
      />,
    )
    const meters = screen.getAllByRole('meter')
    expect(meters).toHaveLength(2)
    expect(meters[0]).toHaveAttribute('aria-valuenow', '4.73')
    expect(screen.getByText(/ε 4\.73 of 10/)).toBeInTheDocument()
    expect(screen.getByText('Budget used up')).toBeInTheDocument()
  })

  it('says when a hospital stopped below the cap because one more round would pass it', () => {
    render(
      <PrivacyBudget
        budget={{ budgets: [{ modality: 'ehr', epsilon_spent: 8.9, max_epsilon: 10, delta: 1e-5, used_share: 0.89, rounds_with_dp: 3, exhausted: true, refused_last_round: true }] }}
      />,
    )
    expect(screen.getByText('No budget for another round')).toBeInTheDocument()
  })

  it('says when no DP-SGD round has run yet', () => {
    render(<PrivacyBudget budget={{ budgets: [] }} />)
    expect(screen.getByText('No DP-SGD round yet')).toBeInTheDocument()
    render(<PrivacyBudget budget={null} />)
  })

  it('formats the epsilon used against the maximum', () => {
    expect(privacyUsed({ epsilon_spent: 1.8412, max_epsilon: 10 })).toBe('1.84 of 10')
    expect(privacyUsed(null)).toBe('—')
  })

  it('adds a privacy column to the round table for DP-SGD rounds only', () => {
    const participant = {
      hospital_id: 'hospital_a',
      hospital_name: 'Northfield General Hospital',
      status: 'EVALUATED',
      num_samples: 900,
      local_metrics: { privacy: { epsilon_spent: 2.5, max_epsilon: 10 }, training_history: [{ loss: 0.5 }] },
    }
    const round = (dp) => ({ modality: 'ehr', config: { differential_privacy: dp, aggregation: { coefficients: {} } }, participants: [participant] })
    const { unmount } = render(<ParticipantsTable round={round({ enabled: true, mechanism: 'dp-sgd', max_epsilon: 10 })} />)
    expect(screen.getByText('Privacy budget (ε used)')).toBeInTheDocument()
    expect(screen.getByText('2.50 of 10')).toBeInTheDocument()
    unmount()
    render(<ParticipantsTable round={round({ enabled: false })} />)
    expect(screen.queryByText('Privacy budget (ε used)')).not.toBeInTheDocument()
  })
})
