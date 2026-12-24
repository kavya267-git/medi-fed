/** Vaccine Planning page: summary cards, the ranked table, the settings form (administrators only), the sidebar. */
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { navItemsFor } from '../components/layout/navigation'
import VaccinePlanning from '../pages/VaccinePlanning'
import { api } from '../services/endpoints'

const auth = vi.hoisted(() => ({ user: null }))
vi.mock('../context/AuthContext', () => ({ useAuth: () => auth }))
vi.mock('../services/endpoints', () => ({ api: { vaccinePlan: vi.fn(), setVaccineSettings: vi.fn() } }))

const settings = {
  coverage_target: 0.8,
  doses_per_person: 2,
  wastage_factor: 1.1,
  buffer_stock_weeks: 2,
  case_to_susceptible: { dengue: 8, influenza_like_illness: 10 },
  is_default: true,
}
const item = (region, disease, label, total, priority, rank) => ({
  region_id: region,
  region_name: region === 'R01' ? 'Northshire' : 'Southvale',
  disease,
  disease_label: label,
  forecasted_cases: 400,
  doses_needed: total / 1.5,
  doses_needed_low: total / 2,
  doses_needed_high: total,
  buffer_stock: total / 3,
  total_requirement: total,
  priority_score: priority,
  rank,
  weeks: [],
})
const plan = {
  available: true,
  weeks: 4,
  settings,
  label: 'Planning estimate',
  data_status: { simulated: true },
  forecast: { data_through: '2026-11-02' },
  items: [item('R02', 'dengue', 'Dengue', 10560, 72.5, 1), item('R01', 'influenza_like_illness', 'Influenza-like illness', 7040, 20, 2)],
  regions: [
    { region_id: 'R02', region_name: 'Southvale', total_requirement: 10560, doses_needed: 7040, by_disease: { dengue: 10560 }, priority_score: 72.5 },
    { region_id: 'R01', region_name: 'Northshire', total_requirement: 7040, doses_needed: 4693, by_disease: { influenza_like_illness: 7040 }, priority_score: 20 },
  ],
  highest_priority: item('R02', 'dengue', 'Dengue', 10560, 72.5, 1),
  totals: { doses_needed: 11733, buffer_stock: 5867, total_requirement: 17600, forecasted_cases: 800 },
  missing: [],
}

describe('Vaccine Planning page', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    api.vaccinePlan.mockResolvedValue(plan)
  })

  it('shows the totals, the highest-priority region and the ranked table', async () => {
    auth.user = { role: 'coordinator', email: 'coordinator@fl-healthcare.demo' }
    render(<VaccinePlanning />)
    expect(await screen.findByText('17,600')).toBeInTheDocument()
    expect(screen.getAllByText('Southvale').length).toBeGreaterThan(0)
    expect(screen.getByText('Dengue, priority 72.5')).toBeInTheDocument()
    expect(screen.getByText('4 weeks', { selector: 'p' })).toBeInTheDocument()
    const rows = screen.getAllByRole('row')
    expect(rows[1]).toHaveTextContent('Southvale')
    expect(rows[1]).toHaveTextContent('72.5')
    expect(rows[2]).toHaveTextContent('Northshire')
    // Coordinators see the parameters but cannot change them.
    expect(screen.queryByRole('button', { name: 'Save parameters' })).not.toBeInTheDocument()
    expect(screen.getByText('Coverage target: 80%')).toBeInTheDocument()
    expect(screen.getByText('SIMULATED / DEMONSTRATION DATA')).toBeInTheDocument()
    expect(screen.getByText('Default: assumed values, replace with local figures.')).toBeInTheDocument()
    expect(screen.queryByText(/undefined/)).not.toBeInTheDocument()
  })

  it('names who set the parameters, and never shows an undefined name', async () => {
    auth.user = { role: 'coordinator', email: 'coordinator@fl-healthcare.demo' }
    api.vaccinePlan.mockResolvedValue({ ...plan, settings: { ...settings, is_default: false, updated_by: 'admin@fl-healthcare.demo' } })
    const { unmount } = render(<VaccinePlanning />)
    expect(await screen.findByText(/Set by admin@fl-healthcare\.demo/)).toBeInTheDocument()
    unmount()
    api.vaccinePlan.mockResolvedValue({ ...plan, settings: { ...settings, is_default: false } })
    render(<VaccinePlanning />)
    expect(await screen.findByText('Default: assumed values, replace with local figures.')).toBeInTheDocument()
    expect(screen.queryByText(/undefined/)).not.toBeInTheDocument()
  })

  it('lets an administrator change the planning parameters', async () => {
    auth.user = { role: 'admin', email: 'admin@fl-healthcare.demo' }
    api.setVaccineSettings.mockResolvedValue({ ...settings, doses_per_person: 1, is_default: false })
    render(<VaccinePlanning />)
    const doses = await screen.findByLabelText('Doses per person')
    await userEvent.clear(doses)
    await userEvent.type(doses, '1')
    await userEvent.click(screen.getByRole('button', { name: 'Save parameters' }))
    await waitFor(() => expect(api.setVaccineSettings).toHaveBeenCalled())
    expect(api.setVaccineSettings.mock.calls[0][0]).toMatchObject({ doses_per_person: 1, coverage_target: 0.8 })
    expect(api.setVaccineSettings.mock.calls[0][0].case_to_susceptible).toMatchObject({ dengue: 8 })
  })

  it('says why there is no plan yet', async () => {
    auth.user = { role: 'admin', email: 'admin@fl-healthcare.demo' }
    api.vaccinePlan.mockResolvedValue({ available: false, settings, reason: 'The forecast is still being computed.', data_status: {} })
    render(<VaccinePlanning />)
    expect(await screen.findByText('The forecast is still being computed.')).toBeInTheDocument()
  })

  it('appears in the sidebar for administrators and coordinators only', () => {
    const paths = (role) => navItemsFor({ role, email: `${role}@x` }).map((i) => i.to)
    expect(paths('admin')).toContain('/vaccine-planning')
    expect(paths('coordinator')).toContain('/vaccine-planning')
    for (const role of ['viewer', 'researcher', 'hospital_manager', 'health_officer']) expect(paths(role)).not.toContain('/vaccine-planning')
  })
})
