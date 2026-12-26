import { CalendarRange, MapPin, Syringe } from 'lucide-react'
import { useState } from 'react'
import { VaccineBarChart } from '../components/charts/VaccineBarChart'
import { Badge, SimulatedTag } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Field, Note, PageHeader, Select, Stat, Td, Th, inputClass } from '../components/ui/Misc'
import { AsyncView, UnavailableState } from '../components/ui/StateViews'
import { useAuth } from '../context/AuthContext'
import { useApi } from '../hooks/useApi'
import { toApiError } from '../services/api'
import { api } from '../services/endpoints'
import { formatDateTime, formatNumber } from '../utils/format'

const doses = (value) => formatNumber(Math.round(value))
const WEEK_OPTIONS = [4, 6, 8, 12].map((w) => ({ value: String(w), label: `${w} weeks` }))

function priorityTone(score) {
  if (score >= 60) return 'alert'
  if (score >= 30) return 'warn'
  return 'neutral'
}

/** Planning parameters. Only an administrator can change them. */
function SettingsForm({ settings, diseases, onSaved }) {
  const [values, setValues] = useState({
    coverage_target: settings.coverage_target,
    doses_per_person: settings.doses_per_person,
    wastage_factor: settings.wastage_factor,
    buffer_stock_weeks: settings.buffer_stock_weeks,
    ...Object.fromEntries(diseases.map((d) => [`ratio:${d.id}`, settings.case_to_susceptible?.[d.id] ?? 5])),
  })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const set = (key) => (event) => setValues((current) => ({ ...current, [key]: event.target.value }))

  async function save(event) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.setVaccineSettings({
        coverage_target: Number(values.coverage_target),
        doses_per_person: Number(values.doses_per_person),
        wastage_factor: Number(values.wastage_factor),
        buffer_stock_weeks: Number(values.buffer_stock_weeks),
        case_to_susceptible: Object.fromEntries(diseases.map((d) => [d.id, Number(values[`ratio:${d.id}`])])),
      })
      onSaved()
    } catch (failure) {
      setError(toApiError(failure).message)
    } finally {
      setBusy(false)
    }
  }

  const fields = [
    ['coverage_target', 'Coverage target', 'Share of the people at risk to vaccinate (0–1).'],
    ['doses_per_person', 'Doses per person', 'Doses in the full schedule.'],
    ['wastage_factor', 'Wastage factor', '1.10 means 10% of doses are wasted.'],
    ['buffer_stock_weeks', 'Buffer stock (weeks)', 'Extra stock, in weeks of average need.'],
  ]
  return (
    <form onSubmit={save} className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2">
        {fields.map(([key, label, hint]) => (
          <Field key={key} label={label} htmlFor={`vaccine-${key}`} hint={hint}>
            <input id={`vaccine-${key}`} type="number" step="any" className={inputClass} value={values[key]} onChange={set(key)} />
          </Field>
        ))}
        {diseases.map((d) => (
          <Field key={d.id} label={`People at risk per case: ${d.label}`} htmlFor={`vaccine-ratio-${d.id}`}>
            <input id={`vaccine-ratio-${d.id}`} type="number" step="any" className={inputClass} value={values[`ratio:${d.id}`]} onChange={set(`ratio:${d.id}`)} />
          </Field>
        ))}
      </div>
      {error ? <Note tone="alert">{error}</Note> : null}
      <Button type="submit" variant="primary" loading={busy}>
        Save parameters
      </Button>
    </form>
  )
}

export default function VaccinePlanning() {
  const { user } = useAuth()
  const isAdmin = user?.role === 'admin'
  const [weeks, setWeeks] = useState('4')
  const [disease, setDisease] = useState('')
  const state = useApi(() => api.vaccinePlan({ weeks: Number(weeks), disease: disease || undefined }), [weeks, disease])

  return (
    <>
      <PageHeader
        title="Vaccine Planning"
        description="How many vaccine doses each region may need over the next weeks, from the regional case forecasts. A planning estimate under stated ratios, not a prediction of who will be vaccinated."
        actions={<Badge tone="brand">Planning estimate</Badge>}
      />
      <AsyncView state={state} what="the vaccine plan">
        {(plan) => {
          const labels = Object.fromEntries(
            [...(plan.items || []), ...(plan.missing || [])].map((i) => [i.disease, i.disease_label]),
          )
          for (const id of Object.keys(plan.settings.case_to_susceptible || {})) {
            if (!labels[id]) labels[id] = id.replaceAll('_', ' ')
          }
          const chartDiseases = Object.entries(labels).map(([id, label]) => ({ id, label }))
          // A disease filter keeps the other diseases in the list so the filter can be changed back.
          const diseaseOptions = [{ value: '', label: 'All diseases' }, ...chartDiseases.map((d) => ({ value: d.id, label: d.label }))]
          return (
            <div className="space-y-6">
              {plan.data_status?.simulated ? <SimulatedTag /> : null}
              <div className="flex flex-wrap items-end gap-4">
                <Field label="Forecast horizon" htmlFor="vaccine-weeks">
                  <Select id="vaccine-weeks" value={weeks} onChange={setWeeks} options={WEEK_OPTIONS} />
                </Field>
                <Field label="Disease" htmlFor="vaccine-disease">
                  <Select id="vaccine-disease" value={disease} onChange={setDisease} options={diseaseOptions} />
                </Field>
              </div>
              {!plan.available ? (
                <UnavailableState title="No plan yet" reason={plan.reason} />
              ) : (
                <>
                  <div className="grid gap-4 sm:grid-cols-3">
                    <Stat
                      label="Total doses needed"
                      value={doses(plan.totals.total_requirement)}
                      detail={`${doses(plan.totals.doses_needed)} doses + ${doses(plan.totals.buffer_stock)} buffer stock`}
                      icon={Syringe}
                    />
                    <Stat
                      label="Highest priority"
                      value={plan.highest_priority ? plan.highest_priority.region_name : '—'}
                      detail={
                        plan.highest_priority
                          ? `${plan.highest_priority.disease_label}, priority ${plan.highest_priority.priority_score}`
                          : 'No forecast to rank'
                      }
                      icon={MapPin}
                    />
                    <Stat
                      label="Forecast horizon"
                      value={`${plan.weeks} weeks`}
                      detail={`Forecast from data through ${plan.forecast.data_through}`}
                      icon={CalendarRange}
                    />
                  </div>

                  <Card>
                    <CardHeader
                      title="Doses needed by region"
                      description={`Over the next ${plan.weeks} weeks, including buffer stock, by disease.`}
                    />
                    <CardBody>
                      {plan.regions.length ? (
                        <VaccineBarChart regions={plan.regions} diseases={chartDiseases} />
                      ) : (
                        <p className="text-sm text-muted">No region has a forecast for this selection.</p>
                      )}
                    </CardBody>
                  </Card>

                  <Card>
                    <CardHeader
                      title="Regions ranked by priority"
                      description="Priority (0–100) combines how unusual the latest week is (the surveillance z-score) with whether cases are expected to rise."
                    />
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr>
                            <Th>Region</Th>
                            <Th>Disease</Th>
                            <Th align="right">{`Forecasted cases (${plan.weeks} wk)`}</Th>
                            <Th align="right">Doses needed</Th>
                            <Th align="right">With buffer</Th>
                            <Th align="right">Priority</Th>
                          </tr>
                        </thead>
                        <tbody>
                          {plan.items.map((item) => (
                            <tr key={`${item.disease}:${item.region_id}`} className="border-t border-line">
                              <Td>{item.region_name}</Td>
                              <Td>{item.disease_label}</Td>
                              <Td align="right">{doses(item.forecasted_cases)}</Td>
                              <Td align="right" title={`Likely range ${doses(item.doses_needed_low)}–${doses(item.doses_needed_high)}`}>
                                {doses(item.doses_needed)}
                              </Td>
                              <Td align="right">{doses(item.total_requirement)}</Td>
                              <Td align="right">
                                <Badge tone={priorityTone(item.priority_score)}>{item.priority_score}</Badge>
                              </Td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </Card>

                  {plan.missing?.length ? (
                    <Note tone="info" title="Not planned">
                      {plan.missing.length} region–disease pair(s) have no forecast yet, so no doses are shown for them.
                    </Note>
                  ) : null}
                </>
              )}

              <Card>
                <CardHeader
                  title="Planning parameters"
                  description={
                    plan.settings.is_default || !plan.settings.updated_by
                      ? 'Default: assumed values, replace with local figures.'
                      : `Set by ${plan.settings.updated_by}${plan.settings.updated_at ? `, ${formatDateTime(plan.settings.updated_at)}` : ''}.`
                  }
                />
                <CardBody>
                  <p className="mb-4 text-sm text-muted">
                    Doses = forecasted cases × people at risk per case × coverage target × doses per person × wastage factor.
                    Buffer stock = average weekly doses × buffer weeks.
                  </p>
                  {isAdmin ? (
                    <SettingsForm
                      settings={plan.settings}
                      diseases={chartDiseases}
                      onSaved={() => state.reload({ silent: true })}
                    />
                  ) : (
                    <ul className="grid gap-1 text-sm text-muted sm:grid-cols-2">
                      <li>Coverage target: {formatNumber(plan.settings.coverage_target * 100)}%</li>
                      <li>Doses per person: {plan.settings.doses_per_person}</li>
                      <li>Wastage factor: {plan.settings.wastage_factor}</li>
                      <li>Buffer stock: {plan.settings.buffer_stock_weeks} weeks</li>
                    </ul>
                  )}
                </CardBody>
              </Card>
            </div>
          )
        }}
      </AsyncView>
    </>
  )
}
