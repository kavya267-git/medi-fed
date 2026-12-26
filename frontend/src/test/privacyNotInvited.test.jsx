/** DP-SGD: a round says which hospitals it did not invite because it would have taken them past their budget. */
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { NotInvitedForPrivacy } from '../pages/FederatedLearning'
import { startedRound } from './fixtures'

const leftOut = {
  hospital_id: 'hospital_c',
  hospital_name: 'Lakeside Clinic',
  epsilon_spent: 8.91,
  epsilon_after: 10.42,
  max_epsilon: 10,
  reason: 'privacy budget: it has spent epsilon 8.91 of 10 for EHR, and this round would bring it to 10.42',
}

describe('Hospitals not invited for privacy budget', () => {
  it('names each hospital with its reason', () => {
    const round = { ...startedRound, config: { ...startedRound.config, privacy_not_invited: [leftOut] } }
    render(<NotInvitedForPrivacy round={round} />)
    expect(screen.getByText('1 hospital was not invited: privacy budget')).toBeInTheDocument()
    expect(screen.getByText('Lakeside Clinic')).toBeInTheDocument()
    expect(screen.getByText(/this round would bring it to 10.42/)).toBeInTheDocument()
    expect(screen.getByText(/Recorded in the audit log/)).toBeInTheDocument()
  })

  it('shows nothing when every hospital was invited, or for rounds from before the check', () => {
    const { container, rerender } = render(<NotInvitedForPrivacy round={{ ...startedRound, config: { ...startedRound.config, privacy_not_invited: [] } }} />)
    expect(container).toBeEmptyDOMElement()
    rerender(<NotInvitedForPrivacy round={startedRound} />)
    expect(container).toBeEmptyDOMElement()
  })
})
