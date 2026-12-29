/** Resource planning additions: the operations plan (ICU, ventilators, staff, oxygen, supplies, outcomes) and the COVID-19 demo. */
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { computeOperations, OperationsPlanner } from '../components/planning/OperationsPlanner'
import { COVID, OutbreakScenario, simulateOutbreak } from '../components/planning/OutbreakScenario'

const week = (horizon, mid) => ({
  horizon,
  week_start: `2027-01-0${horizon}`,
  label: `2027-W0${horizon}`,
  admissions_mid: mid.admissions,
  beds_mid: mid.beds,
  icu_beds_mid: mid.icu,
})

const plan = () => ({
  available: true,
  hospital: { id: 'hospital_test' },
  capacity: { total_beds: 100, icu_beds: 10, occupancy_percent: 70 },
  current_beds_occupied: 70,
  current_icu_occupied: 6,
  diseases: [
    {
      disease: { id: 'dengue', label: 'Dengue' },
      available: true,
      weeks: [week(1, { admissions: 10, beds: 8, icu: 1 }), week(2, { admissions: 40, beds: 30, icu: 6 })],
    },
    {
      disease: { id: 'influenza_like_illness', label: 'Influenza-like illness' },
      available: true,
      weeks: [week(1, { admissions: 20, beds: 10, icu: 2 }), week(2, { admissions: 20, beds: 10, icu: 2 })],
    },
    { disease: { id: 'acute_gastroenteritis', label: 'Acute gastroenteritis' }, available: false, weeks: [] },
  ],
})

const settings = {
  ventilators: 4,
  oxygenStock: 100,
  oxygenDelivery: 10,
  oxygenLpm: 5,
  cylinderLitres: 7000,
  nurses: 60,
  doctors: 20,
  wardNurseRatio: 6,
  icuNurseRatio: 2,
  wardDoctorRatio: 15,
  icuDoctorRatio: 5,
  stock: { 'IV fluid (litres)': 100, 'Platelet units': 100, 'Antiviral courses': 100 },
}
const normal = { cases: 1, bedsClosed: 0, staffAbsent: 0 }

describe('operations plan arithmetic', () => {
  it('adds the diseases to today’s patients, week by week, and flags ICU and ventilator shortfalls', () => {
    const ops = computeOperations(plan(), settings, normal)
    expect(ops.weeks).toHaveLength(2)
    // Week 2: ICU = 6 today + 6 dengue + 2 influenza; ward = 64 today + 24 + 8.
    expect(ops.weeks[1].icu).toBeCloseTo(14)
    expect(ops.weeks[1].ward).toBeCloseTo(96)
    expect(ops.first.icu).toBe(2)
    expect(ops.peak.icuShort).toBeCloseTo(4)
    // Ventilators: 30% of today's ICU patients, plus each disease's ventilated share of its ICU patients.
    expect(ops.weeks[1].ventilators).toBeCloseTo(6 * 0.3 + 6 * 0.2 + 2 * 0.4)
  })

  it('splits admissions into discharges and deaths with the stated mortality', () => {
    const ops = computeOperations(plan(), settings, normal)
    const dengue = ops.weeks[1].perDisease.find((d) => d.id === 'dengue')
    expect(dengue.deaths).toBeCloseTo(40 * 0.005)
    expect(dengue.discharges + dengue.deaths).toBeCloseTo(40)
  })

  it('what-if sliders: more cases, closed beds and absent staff make it worse', () => {
    const base = computeOperations(plan(), settings, normal)
    const worse = computeOperations(plan(), settings, { cases: 2, bedsClosed: 20, staffAbsent: 20 })
    expect(worse.peak.icu).toBeGreaterThan(base.peak.icu)
    expect(worse.icuOpen).toBeCloseTo(8)
    expect(worse.staffAvailable.nurses).toBeCloseTo(48)
    expect(worse.peak.nurseShort).toBeGreaterThan(base.peak.nurseShort)
  })

  it('says on which day oxygen runs out', () => {
    const ops = computeOperations(plan(), { ...settings, oxygenStock: 0, oxygenDelivery: 0 }, normal)
    expect(ops.oxygenOutDay).toBe(1)
    expect(computeOperations(plan(), { ...settings, oxygenDelivery: 1000 }, normal).oxygenOutDay).toBeNull()
  })

  it('shows the plan with actions to take', () => {
    localStorage.clear()
    render(<OperationsPlanner plan={plan()} />)
    expect(screen.getByText(/ICU beds at the peak/)).toBeInTheDocument()
    expect(screen.getByText('Act now')).toBeInTheDocument()
    expect(screen.getByText(/Prepare 4 surge ICU beds by week 2/)).toBeInTheDocument()
    expect(screen.getByRole('slider', { name: /Cases vs forecast/ })).toBeInTheDocument()
  })
})

describe('COVID-19 demo', () => {
  const base = { totalBeds: 220, icuBeds: 24, occupancyPercent: 72, severity: 2 }

  it('the early alert comes before the ICU fills, and fewer patients go without an ICU bed', () => {
    const late = simulateOutbreak({ ...base, early: false })
    const early = simulateOutbreak({ ...base, early: true })
    expect(early.alertDay).toBeLessThan(late.alertDay)
    expect(early.readyDay - early.alertDay).toBe(COVID.leadTime)
    expect(late.readyDay - late.alertDay).toBe(COVID.leadTime)
    expect(early.denied).toBeLessThan(late.denied)
    expect(early.deaths).toBeLessThan(late.deaths)
    expect(early.oxygenShortDays).toBeLessThanOrEqual(late.oxygenShortDays)
  })

  it('is the same wave on both sides', () => {
    const late = simulateOutbreak({ ...base, early: false })
    const early = simulateOutbreak({ ...base, early: true })
    expect(late.days.map((d) => d.demand)).toEqual(early.days.map((d) => d.demand))
  })

  describe('playing', () => {
    beforeEach(() => vi.useFakeTimers())
    afterEach(() => vi.useRealTimers())

    it('plays to the end and sums up', () => {
      render(<OutbreakScenario capacity={{ total_beds: 220, icu_beds: 24, occupancy_percent: 72 }} />)
      expect(screen.getByText('Simulated')).toBeInTheDocument()
      fireEvent.click(screen.getByRole('button', { name: /Play the outbreak/ }))
      act(() => vi.advanceTimersByTime(200 * COVID.days))
      expect(screen.getByText(`Day ${COVID.days - 1}`, { selector: 'span' })).toBeInTheDocument()
      expect(screen.getByText('End of the wave')).toBeInTheDocument()
      const steps = within(screen.getByRole('list', { name: 'What happens, day by day' })).getAllByRole('listitem')
      expect(steps[0]).toHaveTextContent('regional forecast')
    })
  })

  it('the day slider moves through the wave', async () => {
    render(<OutbreakScenario capacity={{ total_beds: 220, icu_beds: 24, occupancy_percent: 72 }} />)
    fireEvent.change(screen.getByLabelText(/Day 0/), { target: { value: '40' } })
    expect(screen.getByText('Day 40', { selector: 'span' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Reset' }))
    expect(screen.getByText('Day 0', { selector: 'span' })).toBeInTheDocument()
  })
})
