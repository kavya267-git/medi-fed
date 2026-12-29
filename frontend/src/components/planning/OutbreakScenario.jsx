import { AlertTriangle, Pause, Play, RotateCcw, ShieldCheck } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Badge } from '../ui/Badge'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { classNames, formatNumber } from '../../utils/format'

/*
 * A playable COVID-19 surge for one hospital, SIMULATED for a demo. It compares two responses to the same wave:
 * the hospital acting when its ICU fills up, and the hospital acting when MediFed's regional forecast first shows
 * cases rising in the district. Both take the same time to add beds, staff and oxygen; only the start differs.
 * Every number comes from the illustrative assumptions below and this hospital's bed counts, not from real patients.
 */

export const COVID = {
  days: 84,
  peakDay: 46,
  spread: 10, // days: width of the wave
  icuShare: 0.18, // of COVID admissions
  wardStay: 7,
  icuStay: 10,
  oxygenWardShare: 0.6, // ward COVID patients on oxygen
  leadTime: 10, // days to open surge beds, roster staff and get oxygen
  signalShare: 0.03, // the regional forecast flags the rise when admissions reach this share of the peak
  icuDeath: 0.25, // admitted to ICU
  deniedDeath: 0.6, // needed ICU, no bed
  wardDeath: 0.02,
  oxygenShortDeath: 0.02, // per patient-day on oxygen without oxygen
  cylindersPerPatientDay: 1, // about 5 L/min for 24 h from a 7,000 L cylinder
}

const windowSum = (series, d, length) => series.slice(Math.max(0, d - length + 1), d + 1).reduce((t, v) => t + v, 0)

/**
 * Simulates one response to the wave. Exported for the tests.
 * Hospital alone: starts preparing the day its ICU is full, and improvises the surge (60% more ICU beds, double oxygen).
 * With MediFed: starts when the regional forecast flags the rise, and sizes the surge to the forecast peak.
 * Both need the same lead time.
 */
export function simulateOutbreak({ totalBeds, icuBeds, occupancyPercent, severity, early }) {
  const c = COVID
  const occ = Math.min(0.95, Math.max(0, (occupancyPercent ?? 70) / 100))
  const peak = Math.max(2, totalBeds * 0.06 * severity)
  const wanted = Array.from({ length: c.days }, (_, d) => peak * Math.exp(-(((d - c.peakDay) / c.spread) ** 2) / 2))
  const needIcu = wanted.map((a) => a * c.icuShare)
  // What the ICU would hold if every patient who needs a bed got one: the forecast the alert is based on.
  const demand = needIcu.map((_, d) => windowSum(needIcu, d, c.icuStay))
  const oxygenDemand = wanted.map((_, d) => demand[d] + windowSum(wanted, d, c.wardStay) * (1 - c.icuShare) * c.oxygenWardShare)
  const icuFree = Math.max(1, Math.round(icuBeds * (1 - occ)))
  const baseDelivery = Math.max(4, Math.round(icuBeds * 1.2))
  const surgeIcu = early
    ? Math.min(Math.round(icuBeds * 1.5), Math.max(4, Math.ceil(Math.max(...demand) - icuFree)))
    : Math.max(4, Math.round(icuBeds * 0.6))
  const surgeDelivery = early ? Math.max(baseDelivery, Math.ceil(Math.max(...oxygenDemand))) : baseDelivery * 2
  let stock = baseDelivery * 4
  const signalDay = wanted.findIndex((a) => a >= peak * c.signalShare)
  let alertDay = early ? signalDay : null
  let readyDay = early ? signalDay + c.leadTime : null
  const icuIn = []
  const wardIn = []
  const days = []
  let denied = 0
  let deaths = 0
  let oxygenOut = null
  let oxygenShortDays = 0
  for (let d = 0; d < c.days; d += 1) {
    const ready = readyDay != null && d >= readyDay
    const cap = icuFree + (ready ? surgeIcu : 0)
    const occupied = windowSum(icuIn, d - 1, c.icuStay - 1)
    const admitted = Math.max(0, Math.min(needIcu[d], cap - occupied))
    const turnedAway = needIcu[d] - admitted
    icuIn.push(admitted)
    wardIn.push(wanted[d] - needIcu[d] + turnedAway)
    denied += turnedAway
    deaths += admitted * c.icuDeath + turnedAway * c.deniedDeath + (wanted[d] - needIcu[d]) * c.wardDeath
    if (!early && alertDay == null && turnedAway > 0.05) {
      alertDay = d
      readyDay = d + c.leadTime
    }
    const icuNow = occupied + admitted
    const onOxygen = icuNow + windowSum(wardIn, d, c.wardStay) * c.oxygenWardShare
    stock += (ready ? surgeDelivery : baseDelivery) - onOxygen * c.cylindersPerPatientDay
    if (stock < 0) {
      oxygenShortDays += 1
      if (oxygenOut == null) oxygenOut = d
      deaths += (-stock / c.cylindersPerPatientDay) * c.oxygenShortDeath
      stock = 0
    }
    days.push({ day: d, demand: demand[d], icu: icuNow, cap, stock, turnedAway, oxygenShort: stock === 0 })
  }
  return { days, alertDay, readyDay, signalDay, denied, deaths, oxygenOut, oxygenShortDays, icuFree, surgeIcu, surgeDelivery, baseDelivery }
}

function Chart({ sim, upTo, tone, max }) {
  const W = 520
  const H = 190
  const pad = { l: 34, r: 8, t: 10, b: 22 }
  const x = (d) => pad.l + (d / (sim.days.length - 1)) * (W - pad.l - pad.r)
  const y = (v) => H - pad.b - (v / max) * (H - pad.t - pad.b)
  const shown = sim.days.slice(0, upTo + 1)
  const line = (key) => shown.map((d, i) => `${i ? 'L' : 'M'}${x(d.day).toFixed(1)},${y(d[key]).toFixed(1)}`).join(' ')
  const area =
    shown.length > 1
      ? `${line('demand')} L${x(shown.at(-1).day).toFixed(1)},${y(0)} L${x(0)},${y(0)} Z`
      : ''
  const color = tone === 'good' ? '#2fa37a' : '#e05a5a'
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="ICU beds needed against ICU beds available, by day">
      {[0, 0.5, 1].map((f) => (
        <g key={f}>
          <line x1={pad.l} x2={W - pad.r} y1={y(max * f * 0.9)} y2={y(max * f * 0.9)} stroke="currentColor" className="text-line" strokeWidth="1" />
          <text x={pad.l - 6} y={y(max * f * 0.9) + 4} textAnchor="end" fontSize="10" className="fill-muted">
            {Math.round(max * f * 0.9)}
          </text>
        </g>
      ))}
      {[0, 14, 28, 42, 56, 70, 83].map((d) => (
        <text key={d} x={x(d)} y={H - 6} textAnchor="middle" fontSize="10" className="fill-muted">
          {d}
        </text>
      ))}
      {area ? <path d={area} fill={color} opacity="0.14" /> : null}
      {shown.length > 1 ? <path d={line('demand')} fill="none" stroke={color} strokeWidth="2.5" /> : null}
      {shown.length > 1 ? <path d={line('cap')} fill="none" stroke="#7a8aa6" strokeWidth="2" strokeDasharray="6 4" /> : null}
      {[
        [sim.alertDay, 'Alert'],
        [sim.readyDay, 'Ready'],
      ].map(([d, label]) =>
        d != null && d <= upTo ? (
          <g key={label}>
            <line x1={x(d)} x2={x(d)} y1={pad.t} y2={H - pad.b} stroke={color} strokeWidth="1.5" strokeDasharray="2 3" />
            <text x={x(d) + 4} y={pad.t + 10} fontSize="10" fontWeight="600" fill={color}>
              {label} d{d}
            </text>
          </g>
        ) : null,
      )}
      <circle cx={x(shown.at(-1).day)} cy={y(shown.at(-1).demand)} r="4" fill={color} />
    </svg>
  )
}

function Outcome({ title, subtitle, sim, upTo, tone, icon: Icon, max }) {
  const past = sim.days.slice(0, upTo + 1)
  const deniedSoFar = past.reduce((t, d) => t + d.turnedAway, 0)
  const today = sim.days[upTo]
  const full = today.turnedAway > 0.05
  const o2out = today.oxygenShort
  return (
    <div className={classNames('rounded-[18px] border p-4', tone === 'good' ? 'border-ok/40' : 'border-alert/40')}>
      <p className="flex items-center gap-2 font-semibold text-ink">
        <Icon className={classNames('h-5 w-5', tone === 'good' ? 'text-ok' : 'text-alert')} aria-hidden="true" />
        {title}
      </p>
      <p className="mt-0.5 text-xs text-muted">{subtitle}</p>
      <div className="mt-3">
        <Chart sim={sim} upTo={upTo} tone={tone} max={max} />
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-2 text-center">
        <div className="rounded-xl bg-raised p-2">
          <dt className="text-[11px] text-muted">Needed ICU, no bed (so far)</dt>
          <dd className={classNames('font-display text-xl font-bold', deniedSoFar > 0.5 ? 'text-alert' : 'text-ink')}>{formatNumber(Math.round(deniedSoFar))}</dd>
        </div>
        <div className="rounded-xl bg-raised p-2">
          <dt className="text-[11px] text-muted">ICU today</dt>
          <dd className={classNames('font-display text-xl font-bold', full ? 'text-alert' : 'text-ok')}>{full ? 'Full' : today.icu > 0.5 ? 'Coping' : 'Quiet'}</dd>
        </div>
        <div className="rounded-xl bg-raised p-2">
          <dt className="text-[11px] text-muted">Oxygen today</dt>
          <dd className={classNames('font-display text-xl font-bold', o2out ? 'text-alert' : 'text-ok')}>{o2out ? 'Run out' : 'In stock'}</dd>
        </div>
      </dl>
    </div>
  )
}

export function OutbreakScenario({ capacity }) {
  const [severity, setSeverity] = useState(2)
  const [day, setDay] = useState(0)
  const [playing, setPlaying] = useState(false)
  const timer = useRef(null)
  const inputs = { totalBeds: capacity.total_beds, icuBeds: capacity.icu_beds, occupancyPercent: capacity.occupancy_percent, severity }
  const late = useMemo(() => simulateOutbreak({ ...inputs, early: false }), [capacity, severity]) // eslint-disable-line react-hooks/exhaustive-deps
  const early = useMemo(() => simulateOutbreak({ ...inputs, early: true }), [capacity, severity]) // eslint-disable-line react-hooks/exhaustive-deps
  const last = COVID.days - 1
  const max = Math.max(...[...late.days, ...early.days].map((d) => Math.max(d.demand, d.cap))) * 1.1

  useEffect(() => {
    if (!playing) return undefined
    timer.current = setInterval(() => {
      setDay((d) => {
        if (d >= last) {
          setPlaying(false)
          return d
        }
        return d + 1
      })
    }, 140)
    return () => clearInterval(timer.current)
  }, [playing, last])

  const events = [
    [early.signalDay, 'good', 'MediFed’s regional forecast shows COVID-like illness rising in the district. The hospital gets an alert.'],
    [early.readyDay, 'good', `With the alert: ${early.surgeIcu} surge ICU beds open (sized to the forecast peak), oxygen deliveries raised to ${early.surgeDelivery} cylinders a day, staff rostered.`],
    [late.alertDay, 'bad', 'Without the alert: the ICU is full before anyone acts. Patients who need an ICU bed start being turned away.'],
    [late.readyDay, 'bad', `Without the alert: ${late.surgeIcu} improvised ICU beds and double oxygen arrive, but the wave is already near its peak.`],
    [COVID.peakDay, 'neutral', 'The wave peaks.'],
  ]
    .filter(([d]) => d != null)
    .sort((a, b) => a[0] - b[0])
  const saved = Math.max(0, late.deaths - early.deaths)

  return (
    <Card>
      <CardHeader
        title="COVID-19 surge: how early warning prevents the crisis"
        description="A playable demo for this hospital's beds. The same wave, two responses: acting when the ICU is full, or acting on MediFed's early alert."
        action={<Badge tone="alert">Simulated</Badge>}
      />
      <CardBody className="space-y-5">
        <div className="flex flex-wrap items-center gap-3">
          <Button onClick={() => (day >= last ? (setDay(0), setPlaying(true)) : setPlaying((p) => !p))} icon={playing ? Pause : Play}>
            {playing ? 'Pause' : day >= last ? 'Replay' : day ? 'Resume' : 'Play the outbreak'}
          </Button>
          <Button
            variant="secondary"
            icon={RotateCcw}
            onClick={() => {
              setPlaying(false)
              setDay(0)
            }}
          >
            Reset
          </Button>
          <label htmlFor="covid-day" className="ml-auto flex min-w-[14rem] flex-1 items-center gap-3 text-sm text-ink">
            <span className="whitespace-nowrap font-semibold">Day {day}</span>
            <input id="covid-day" type="range" min="0" max={last} value={day} onChange={(e) => setDay(Number(e.target.value))} className="w-full accent-[#d8c1ad]" />
          </label>
          <label htmlFor="covid-severity" className="flex items-center gap-2 text-sm text-ink">
            <span className="text-muted">Wave size</span>
            <input id="covid-severity" type="range" min="0.5" max="3" step="0.25" value={severity} onChange={(e) => setSeverity(Number(e.target.value))} className="w-28 accent-[#d8c1ad]" />
            <span className="w-10 font-semibold">{severity}×</span>
          </label>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <Outcome title="Hospital alone" subtitle="Starts preparing when the ICU is full; 10 days to add beds, staff and oxygen." sim={late} upTo={day} tone="bad" icon={AlertTriangle} max={max} />
          <Outcome title="With MediFed" subtitle="Starts when the regional forecast flags the rise, and sizes the surge to it. Same 10 days." sim={early} upTo={day} tone="good" icon={ShieldCheck} max={max} />
        </div>
        <p className="flex flex-wrap gap-4 text-xs text-muted">
          <span>
            <span className="mr-1 inline-block h-0.5 w-5 bg-[#e05a5a] align-middle" /> ICU beds needed
          </span>
          <span>
            <span className="mr-1 inline-block w-5 border-t-2 border-dashed border-[#7a8aa6] align-middle" /> ICU beds available
          </span>
          <span>Days since the first cases (x-axis)</span>
        </p>

        <ol className="space-y-2" aria-label="What happens, day by day">
          {events.map(([d, tone, text]) => (
            <li
              key={`${d}-${text}`}
              className={classNames(
                'flex gap-3 rounded-xl border px-3 py-2 text-sm transition-opacity',
                d <= day ? 'opacity-100' : 'opacity-40',
                tone === 'good' ? 'border-ok/30' : tone === 'bad' ? 'border-alert/30' : 'border-line',
              )}
            >
              <span className="w-14 shrink-0 font-semibold text-ink">Day {d}</span>
              <span className="text-ink">{text}</span>
            </li>
          ))}
        </ol>

        {day >= last ? (
          <div className="rounded-[18px] border border-ok/40 bg-ok-soft p-4 text-sm text-ink">
            <p className="font-semibold">End of the wave</p>
            <p className="mt-1">
              Without the alert {formatNumber(Math.round(late.denied))} patients needed an ICU bed and did not get one
              {late.oxygenShortDays ? `, and oxygen ran short on ${late.oxygenShortDays} days` : ''}. With MediFed&rsquo;s alert{' '}
              {formatNumber(Math.round(early.denied))} did{early.oxygenShortDays ? `, and oxygen ran short on ${early.oxygenShortDays} days` : ', and oxygen never ran out'}.
              In this simulation that is about {formatNumber(Math.round(saved))} fewer deaths.
            </p>
          </div>
        ) : null}
        <p className="text-xs text-muted">
          Simulated wave and illustrative assumptions ({Math.round(COVID.icuShare * 100)}% of admissions need ICU, {COVID.icuStay}-day ICU stay,{' '}
          {COVID.leadTime} days to add capacity, {Math.round(capacity.occupancy_percent ?? 70)}% of ICU beds already in use). Not a prediction. MediFed&rsquo;s
          surveillance tracks influenza-like illness, the closest signal it has for COVID-19.
        </p>
      </CardBody>
    </Card>
  )
}
