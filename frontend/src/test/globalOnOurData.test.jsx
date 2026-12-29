/** My hospital: the newest global model scored on this hospital's own held-out patients, against its own model. */
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { GlobalOnOurData } from '../pages/MyHospital'

const row = (modality, round, f1, extra = {}) => ({
  modality,
  round_id: `${modality}-r${round}`,
  round_number: round,
  model_version: round,
  split: 'val',
  num_samples: 80,
  metrics: { f1, accuracy: f1 + 0.02 },
  ...extra,
})

describe('the global model on your patients', () => {
  it('shows the newest round per modality and the gain over the hospital’s own model', () => {
    render(
      <GlobalOnOurData
        metrics={{
          global_model_on_local_data: [row('xray', 9, 0.9), row('xray', 10, 0.985), row('xray', 10, 0.5, { split: 'train' })],
          local_validation: [row('xray', 10, 0.8), row('ecg', 10, 0.1)],
        }}
      />,
    )
    expect(screen.getByText('98.5%')).toBeInTheDocument()
    expect(screen.getByText(/Your model alone: 80.0%/)).toBeInTheDocument()
    expect(screen.getByText(/\+18\.5 pts/)).toBeInTheDocument()
    expect(screen.getByText(/80 patients/)).toBeInTheDocument()
    expect(screen.getByText(/Only the scores reached the server/)).toBeInTheDocument()
  })

  it('says when nothing has been scored yet', () => {
    render(<GlobalOnOurData metrics={{ global_model_on_local_data: [], local_validation: [] }} />)
    expect(screen.getByText('No global model scored here yet')).toBeInTheDocument()
  })
})
