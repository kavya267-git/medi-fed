import { AlertTriangle, BedDouble, CheckCircle2, HeartPulse, Pill, Stethoscope, Users, Wind } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Td, Th } from '../ui/Misc'
import { classNames, formatDate, formatNumber } from '../../utils/format'

/*
 * Operations planner: turns the bed projection (the server's forecast-based estimate per disease and week) into
 * what a hospital has to have ready: ICU beds, ventilators, nurses and doctors, oxygen, medicines, and the expected
 * discharges and deaths. All arithmetic is here and uses the assumptions shown on screen; the defaults are
 * illustrative and are meant to be replaced with the hospital's own figures. Nothing here is sent anywhere: the
 * settings are kept in this browser only.
 */

/** Illustrative per-disease defaults (share of admitted patients needing oxygen, share of ICU patients needing a
 *  ventilator, in-hospital mortality, and supplies used per admitted patient). Replace with local figures. */
export const DISEASE_DEFAULTS = {
  dengue: {
    oxygen: 0.05,
    ventilated: 0.2,
    mortality: 0.005,
    supplies: [
      { item: 'IV fluid (litres)', perPatient: 6 },
      { item: 'Platelet units', perPatient: 0.3 },
    ],
  },
  influenza_like_illness: {
    oxygen: 0.35,
    ventilated: 0.4,
    mortality: 0.02,
    supplies: [{ item: 'Antiviral courses', perPatient: 1 }],
  },
  acute_gastroenteritis: {
    oxygen: 0.02,
    ventilated: 0.1,
    mortality: 0.002,
    supplies: [
      { item: 'ORS packets', perPatient: 10 },
      { item: 'IV fluid (litres)', perPatient: 4 },
    ],
  },
}
const FALLBACK = { oxygen: 0.1, ventilated: 0.3, mortality: 0.01, supplies: [] }

const DEFAULT_SETTINGS = {
  ventilators: 12,
  oxygenStock: 220, // cylinders on hand
  oxygenDelivery: 25, // cylinders delivered per day
  oxygenLpm: 5, // litres per minute per patient on oxygen
  cylinderLitres: 7000, // jumbo (D-type) cylinder
  nurses: 140,
  doctors: 45,
  wardNurseRatio: 6, // patients per nurse per shift
  icuNurseRatio: 2,
  wardDoctorRatio: 15,
  icuDoctorRatio: 5,
  stock: { 'IV fluid (litres)': 900, 'Platelet units': 40, 'Antiviral courses': 120, 'ORS packets': 1500 },
}

const SCENARIO_DEFAULT = { cases: 1, bedsClosed: 0, staffAbsent: 0 }

function useStored(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(key) || 'null')
      return saved ? { ...initial, ...saved, stock: { ...initial.stock, ...(saved.stock || {}) } } : initial
    } catch {
      return initial
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value))
    } catch {
      /* private mode: keep it in memory */
    }
  }, [key, value])
  return [value, setValue]
}

/** The plan, week by week, for the current settings and what-if scenario. Exported for the tests. */
export function computeOperations(plan, settings, scenario) {
  const blocks = (plan.diseases || []).filter((b) => b.available)
  if (!blocks.length) return null
  const capacity = plan.capacity
  const horizon = Math.min(...blocks.map((b) => b.weeks.length))
  const bedsOpen = capacity.total_beds * (1 - scenario.bedsClosed / 100)
  const icuOpen = capacity.icu_beds * (1 - scenario.bedsClosed / 100)
  const baseWard = Math.max(0, (plan.current_beds_occupied || 0) - (plan.current_icu_occupied || 0))
  const baseIcu = plan.current_icu_occupied || 0
  const staffFactor = 1 - scenario.staffAbsent / 100
  const dailyLitresPerPatient = settings.oxygenLpm * 60 * 24
  const weeks = []
  let oxygenStock = settings.oxygenStock
  let oxygenOutDay = null
  const supplyStock = { ...settings.stock }
  const supplyOut = {}
  for (let i = 0; i < horizon; i += 1) {
    let ward = baseWard
    let icu = baseIcu
    let ventilators = baseIcu * 0.3
    let onOxygen = baseWard * 0.1 + baseIcu * 0.8
    const perDisease = []
    const supplyUse = {}
    for (const block of blocks) {
      const w = block.weeks[i]
      const d = DISEASE_DEFAULTS[block.disease.id] || FALLBACK
      const beds = (w.beds_mid || 0) * scenario.cases
      const icuBeds = (w.icu_beds_mid || 0) * scenario.cases
      const admissions = (w.admissions_mid || 0) * scenario.cases
      ward += Math.max(0, beds - icuBeds)
      icu += icuBeds
      ventilators += icuBeds * d.ventilated
      onOxygen += beds * d.oxygen
      perDisease.push({
        id: block.disease.id,
        label: block.disease.label,
        admissions,
        discharges: admissions * (1 - d.mortality),
        deaths: admissions * d.mortality,
      })
      for (const s of d.supplies) supplyUse[s.item] = (supplyUse[s.item] || 0) + admissions * s.perPatient
    }
    const nursesNeeded = (ward / settings.wardNurseRatio + icu / settings.icuNurseRatio) * 3 * 1.4
    const doctorsNeeded = (ward / settings.wardDoctorRatio + icu / settings.icuDoctorRatio) * 3 * 1.4
    const cylindersPerDay = (onOxygen * dailyLitresPerPatient) / settings.cylinderLitres
    for (let day = 0; day < 7; day += 1) {
      oxygenStock += settings.oxygenDelivery - cylindersPerDay
      if (oxygenStock < 0 && oxygenOutDay == null) oxygenOutDay = i * 7 + day + 1
    }
    for (const [item, used] of Object.entries(supplyUse)) {
      const before = supplyStock[item] ?? 0
      supplyStock[item] = before - used
      if (supplyStock[item] < 0 && supplyOut[item] == null) {
        supplyOut[item] = i * 7 + Math.max(1, Math.ceil((before / Math.max(used, 1e-9)) * 7))
      }
    }
    weeks.push({
      horizon: i + 1,
      weekStart: blocks[0].weeks[i].week_start,
      ward,
      icu,
      ventilators,
      onOxygen,
      cylindersPerDay,
      oxygenStock,
      nursesNeeded,
      doctorsNeeded,
      wardShort: Math.max(0, ward - (bedsOpen - icuOpen)),
      icuShort: Math.max(0, icu - icuOpen),
      ventShort: Math.max(0, ventilators - settings.ventilators),
      nurseShort: Math.max(0, nursesNeeded - settings.nurses * staffFactor),
      doctorShort: Math.max(0, doctorsNeeded - settings.doctors * staffFactor),
      perDisease,
      supplyUse,
    })
  }
  const peak = (key) => Math.max(...weeks.map((w) => w[key]))
  const firstShort = (key) => weeks.find((w) => w[key] > 0.5)?.horizon ?? null
  return {
    weeks,
    bedsOpen,
    icuOpen,
    peak: {
      ward: peak('ward'),
      icu: peak('icu'),
      ventilators: peak('ventilators'),
      nurses: peak('nursesNeeded'),
      doctors: peak('doctorsNeeded'),
      cylindersPerDay: peak('cylindersPerDay'),
      wardShort: peak('wardShort'),
      icuShort: peak('icuShort'),
      ventShort: peak('ventShort'),
      nurseShort: peak('nurseShort'),
      doctorShort: peak('doctorShort'),
    },
    first: {
      ward: firstShort('wardShort'),
      icu: firstShort('icuShort'),
      vent: firstShort('ventShort'),
      nurse: firstShort('nurseShort'),
      doctor: firstShort('doctorShort'),
    },
    oxygenOutDay,
    supplyOut,
    staffAvailable: { nurses: settings.nurses * staffFactor, doctors: settings.doctors * staffFactor },
  }
}

const n0 = (v) => formatNumber(Math.round(v))

function Tile({ icon: Icon, label, value, of, short, note }) {
  return (
    <div className={classNames('rounded-[18px] border p-4', short ? 'border-alert/40 bg-alert-soft' : 'border-line bg-surface')}>
      <p className="flex items-center gap-2 text-xs font-medium text-muted">
        <Icon className={classNames('h-4 w-4', short ? 'text-alert' : 'text-brand-700')} aria-hidden="true" />
        {label}
      </p>
      <p className="mt-2 font-display text-2xl font-bold text-ink">
        {value}
        {of != null ? <span className="text-base font-semibold text-muted"> / {of}</span> : null}
      </p>
      <p className={classNames('mt-1 text-xs', short ? 'font-semibold text-alert' : 'text-muted')}>{note}</p>
    </div>
  )
}

function Slider({ id, label, value, min, max, step, format, onChange }) {
  return (
    <div>
      <label htmlFor={id} className="flex items-center justify-between text-sm text-ink">
        <span>{label}</span>
        <span className="font-semibold">{format(value)}</span>
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-2 w-full accent-[#d8c1ad]"
      />
    </div>
  )
}

function NumberInput({ id, label, value, onChange }) {
  return (
    <label htmlFor={id} className="flex items-center justify-between gap-3 text-sm text-ink">
      <span className="text-muted">{label}</span>
      <input
        id={id}
        type="number"
        min="0"
        value={value}
        onChange={(event) => onChange(Math.max(0, Number(event.target.value) || 0))}
        className="w-24 rounded-lg border border-line bg-surface px-2 py-1 text-right text-sm text-ink"
      />
    </label>
  )
}

export function OperationsPlanner({ plan }) {
  const hospitalId = plan.hospital?.id || 'hospital'
  const [settings, setSettings] = useStored(`medifed.ops.${hospitalId}`, DEFAULT_SETTINGS)
  const [scenario, setScenario] = useState(SCENARIO_DEFAULT)
  const ops = useMemo(() => computeOperations(plan, settings, scenario), [plan, settings, scenario])
  if (!ops) return null
  const set = (key) => (value) => setSettings((s) => ({ ...s, [key]: value }))
  const setStock = (item) => (value) => setSettings((s) => ({ ...s, stock: { ...s.stock, [item]: value } }))
  const weekText = (w) => (w ? `from week ${w}` : 'enough for all weeks')

  const actions = []
  if (ops.peak.wardShort > 0.5) actions.push(`Open ${n0(ops.peak.wardShort)} more ward beds by week ${ops.first.ward}.`)
  if (ops.peak.icuShort > 0.5) actions.push(`Prepare ${n0(ops.peak.icuShort)} surge ICU beds by week ${ops.first.icu}.`)
  if (ops.peak.ventShort > 0.5) actions.push(`Arrange ${n0(ops.peak.ventShort)} more ventilators by week ${ops.first.vent}.`)
  if (ops.peak.nurseShort > 0.5) actions.push(`Roster ${n0(ops.peak.nurseShort)} more nurses by week ${ops.first.nurse}.`)
  if (ops.peak.doctorShort > 0.5) actions.push(`Roster ${n0(ops.peak.doctorShort)} more doctors by week ${ops.first.doctor}.`)
  if (ops.oxygenOutDay != null)
    actions.push(`Oxygen runs out on day ${ops.oxygenOutDay}: raise deliveries to ${n0(ops.peak.cylindersPerDay)} cylinders a day.`)
  for (const [item, day] of Object.entries(ops.supplyOut)) actions.push(`${item}: stock runs out on day ${day}; reorder now.`)

  const supplyItems = Object.keys({ ...settings.stock, ...ops.weeks[0].supplyUse })
  const diseases = ops.weeks[0].perDisease.map((d) => d.id)

  return (
    <Card>
      <CardHeader
        title="Operations plan: beds, ICU, ventilators, staff, oxygen and supplies"
        description="From the bed projection above (middle estimate), your stock and the assumptions below. Move the sliders to test a worse week."
      />
      <CardBody className="space-y-6">
        {/* What-if */}
        <div className="grid gap-5 rounded-[18px] border border-line bg-brand-50/50 p-4 md:grid-cols-3">
          <Slider id="whatif-cases" label="Cases vs forecast" value={scenario.cases} min={0.5} max={3} step={0.1} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => setScenario((s) => ({ ...s, cases: v }))} />
          <Slider id="whatif-beds" label="Beds closed" value={scenario.bedsClosed} min={0} max={40} step={5} format={(v) => `${v}%`} onChange={(v) => setScenario((s) => ({ ...s, bedsClosed: v }))} />
          <Slider id="whatif-staff" label="Staff absent" value={scenario.staffAbsent} min={0} max={40} step={5} format={(v) => `${v}%`} onChange={(v) => setScenario((s) => ({ ...s, staffAbsent: v }))} />
        </div>

        {/* Peak needs */}
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          <Tile icon={BedDouble} label="Ward beds at the peak" value={n0(ops.peak.ward)} of={n0(ops.bedsOpen - ops.icuOpen)} short={ops.peak.wardShort > 0.5} note={ops.peak.wardShort > 0.5 ? `${n0(ops.peak.wardShort)} short, ${weekText(ops.first.ward)}` : 'Enough beds'} />
          <Tile icon={HeartPulse} label="ICU beds at the peak" value={n0(ops.peak.icu)} of={n0(ops.icuOpen)} short={ops.peak.icuShort > 0.5} note={ops.peak.icuShort > 0.5 ? `${n0(ops.peak.icuShort)} short, ${weekText(ops.first.icu)}` : 'Enough ICU beds'} />
          <Tile icon={Wind} label="Ventilators at the peak" value={n0(ops.peak.ventilators)} of={n0(settings.ventilators)} short={ops.peak.ventShort > 0.5} note={ops.peak.ventShort > 0.5 ? `${n0(ops.peak.ventShort)} short, ${weekText(ops.first.vent)}` : 'Enough ventilators'} />
          <Tile icon={Users} label="Nurses needed (roster)" value={n0(ops.peak.nurses)} of={n0(ops.staffAvailable.nurses)} short={ops.peak.nurseShort > 0.5} note={ops.peak.nurseShort > 0.5 ? `${n0(ops.peak.nurseShort)} short, ${weekText(ops.first.nurse)}` : 'Roster covers it'} />
          <Tile icon={Stethoscope} label="Doctors needed (roster)" value={n0(ops.peak.doctors)} of={n0(ops.staffAvailable.doctors)} short={ops.peak.doctorShort > 0.5} note={ops.peak.doctorShort > 0.5 ? `${n0(ops.peak.doctorShort)} short, ${weekText(ops.first.doctor)}` : 'Roster covers it'} />
          <Tile icon={Wind} label="Oxygen cylinders a day (peak)" value={n0(ops.peak.cylindersPerDay)} of={n0(settings.oxygenDelivery)} short={ops.oxygenOutDay != null} note={ops.oxygenOutDay != null ? `Stock runs out on day ${ops.oxygenOutDay}` : 'Stock and deliveries last'} />
        </div>

        {/* Actions */}
        <div className={classNames('rounded-[18px] border p-4', actions.length ? 'border-warn/40 bg-warn-soft' : 'border-ok/30 bg-ok-soft')}>
          <p className="flex items-center gap-2 text-sm font-semibold text-ink">
            {actions.length ? <AlertTriangle className="h-4 w-4 text-warn" aria-hidden="true" /> : <CheckCircle2 className="h-4 w-4 text-ok" aria-hidden="true" />}
            {actions.length ? 'Act now' : 'No shortage expected in the forecast weeks'}
          </p>
          {actions.length ? (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-ink">
              {actions.map((a) => (
                <li key={a}>{a}</li>
              ))}
            </ul>
          ) : null}
        </div>

        {/* Week by week */}
        <div className="overflow-x-auto rounded-[16px] border border-line">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr>
                <Th>Week</Th>
                <Th align="right">Ward</Th>
                <Th align="right">ICU</Th>
                <Th align="right">Ventilators</Th>
                <Th align="right">On oxygen</Th>
                <Th align="right">Cylinders/day</Th>
                <Th align="right">Nurses</Th>
                <Th align="right">Doctors</Th>
              </tr>
            </thead>
            <tbody>
              {ops.weeks.map((w) => (
                <tr key={w.horizon}>
                  <Td>
                    {w.horizon} <span className="text-xs text-muted">{formatDate(w.weekStart)}</span>
                  </Td>
                  <Td align="right" className={w.wardShort > 0.5 ? 'font-semibold text-alert' : ''}>{n0(w.ward)}</Td>
                  <Td align="right" className={w.icuShort > 0.5 ? 'font-semibold text-alert' : ''}>{n0(w.icu)}</Td>
                  <Td align="right" className={w.ventShort > 0.5 ? 'font-semibold text-alert' : ''}>{n0(w.ventilators)}</Td>
                  <Td align="right">{n0(w.onOxygen)}</Td>
                  <Td align="right" className={w.oxygenStock < 0 ? 'font-semibold text-alert' : ''}>{n0(w.cylindersPerDay)}</Td>
                  <Td align="right" className={w.nurseShort > 0.5 ? 'font-semibold text-alert' : ''}>{n0(w.nursesNeeded)}</Td>
                  <Td align="right" className={w.doctorShort > 0.5 ? 'font-semibold text-alert' : ''}>{n0(w.doctorsNeeded)}</Td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Outcomes per disease */}
        <div>
          <h3 className="text-sm font-semibold text-ink">Expected admissions, discharges and deaths per disease</h3>
          <div className="mt-2 overflow-x-auto rounded-[16px] border border-line">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr>
                  <Th>Disease</Th>
                  <Th align="right">Admissions</Th>
                  <Th align="right">Discharged alive</Th>
                  <Th align="right">Deaths</Th>
                  <Th align="right">In-hospital mortality (assumed)</Th>
                </tr>
              </thead>
              <tbody>
                {diseases.map((id) => {
                  const rows = ops.weeks.map((w) => w.perDisease.find((d) => d.id === id))
                  const sum = (k) => rows.reduce((t, r) => t + (r?.[k] || 0), 0)
                  return (
                    <tr key={id}>
                      <Td>{rows[0]?.label}</Td>
                      <Td align="right">{n0(sum('admissions'))}</Td>
                      <Td align="right">{n0(sum('discharges'))}</Td>
                      <Td align="right">{n0(sum('deaths'))}</Td>
                      <Td align="right">{((DISEASE_DEFAULTS[id] || FALLBACK).mortality * 100).toFixed(1)}%</Td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="mt-1 text-xs text-muted">Over the {ops.weeks.length} forecast weeks. Mortality and supply figures are illustrative assumptions, not clinical guidance.</p>
        </div>

        {/* Inputs */}
        <details className="group rounded-[16px] border border-line p-4">
          <summary className="cursor-pointer text-sm font-semibold text-brand-700">Your stock, staff and assumptions (kept in this browser)</summary>
          <div className="mt-4 grid gap-x-8 gap-y-3 md:grid-cols-2">
            <NumberInput id="ops-vent" label="Ventilators" value={settings.ventilators} onChange={set('ventilators')} />
            <NumberInput id="ops-nurses" label="Nurses on roll" value={settings.nurses} onChange={set('nurses')} />
            <NumberInput id="ops-doctors" label="Doctors on roll" value={settings.doctors} onChange={set('doctors')} />
            <NumberInput id="ops-o2" label="Oxygen cylinders in stock" value={settings.oxygenStock} onChange={set('oxygenStock')} />
            <NumberInput id="ops-o2d" label="Cylinders delivered a day" value={settings.oxygenDelivery} onChange={set('oxygenDelivery')} />
            <NumberInput id="ops-lpm" label="Oxygen per patient (L/min)" value={settings.oxygenLpm} onChange={set('oxygenLpm')} />
            <NumberInput id="ops-wnr" label="Ward patients per nurse" value={settings.wardNurseRatio} onChange={set('wardNurseRatio')} />
            <NumberInput id="ops-inr" label="ICU patients per nurse" value={settings.icuNurseRatio} onChange={set('icuNurseRatio')} />
            {supplyItems.map((item) => (
              <NumberInput key={item} id={`ops-stock-${item}`} label={`Stock: ${item}`} value={settings.stock[item] ?? 0} onChange={setStock(item)} />
            ))}
          </div>
          <p className="mt-3 flex items-start gap-2 text-xs text-muted">
            <Pill className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Staff needed = patients ÷ ratio, for 3 shifts, plus 40% for days off and leave. Oxygen: patients on oxygen × L/min × 1,440 ÷
            7,000 L per cylinder.
          </p>
        </details>
      </CardBody>
    </Card>
  )
}
