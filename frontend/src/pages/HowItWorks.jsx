import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion, useInView } from 'motion/react'
import { ShieldCheck } from 'lucide-react'
import { NETWORK_IMAGE } from '../assets/illustrations'
import { Card, CardBody } from '../components/ui/Card'
import { PageHeader } from '../components/ui/Misc'

/*
 * One training round, step by step. The network picture stays in view while the steps scroll past; a drawing on
 * top of it shows what moves in the current step. Coordinates are in the picture's own pixels (1323 x 586).
 */
const W = 1323
const H = 586
const CENTER = { x: 665, y: 335 }
const HOSPITALS = [
  { name: 'A', building: { x: 150, y: 140 }, data: { x: 330, y: 122 }, model: { x: 450, y: 122 } },
  { name: 'B', building: { x: 1180, y: 140 }, data: { x: 995, y: 122 }, model: { x: 875, y: 122 } },
  { name: 'C', building: { x: 150, y: 460 }, data: { x: 330, y: 452 }, model: { x: 450, y: 482 } },
  { name: 'D', building: { x: 1180, y: 460 }, data: { x: 995, y: 452 }, model: { x: 875, y: 482 } },
]

const STEPS = [
  {
    key: 'stay',
    label: 'Data stays home',
    title: 'Patient records stay at each hospital',
    body: 'Records, ECG signals and chest X-rays live on the hospital’s own computer. Nothing in this round copies them anywhere: the platform has no message that could carry them.',
  },
  {
    key: 'train',
    label: 'Local training',
    title: 'Each hospital trains the model on its own data',
    body: 'Every hospital starts from the same global model and trains it for a few passes over its own records. Optionally with DP-SGD, which limits what the trained model can reveal about any one patient.',
  },
  {
    key: 'send',
    label: 'Weights only',
    title: 'Only the model’s weights are sent',
    body: 'The hospital sends the changed model weights (numbers, not records), together with how many records it trained on. Each update is screened for size and shape before it is accepted.',
  },
  {
    key: 'aggregate',
    label: 'Secure aggregation',
    title: 'The coordinator averages the masked updates',
    body: 'With secure aggregation, each hospital adds a random mask that cancels out only when all updates are summed. The coordinator sees the total, never one hospital’s update. Hospitals with more records count for more (FedAvg).',
  },
  {
    key: 'return',
    label: 'Global model back',
    title: 'The improved global model goes back to everyone',
    body: 'Every hospital downloads the new global model. A small clinic now benefits from patterns learned at the large teaching hospital, without either seeing the other’s patients.',
  },
  {
    key: 'evaluate',
    label: 'Scored locally',
    title: 'Each hospital tests it on its own patients',
    body: 'The hospital runs the global model on its own held-out records, on its own computer, and sends back only the scores: accuracy, F1, counts. A hospital can do this with new data at any time; the data still never leaves.',
  },
  {
    key: 'surveil',
    label: 'Surveillance',
    title: 'Weekly case counts feed the outbreak map',
    body: 'Separately, hospitals report weekly totals per disease and district, with small counts hidden. They drive hotspot alerts, forecasts and the bed, ICU and oxygen plans.',
  },
]

const NEVER_LEAVES = [
  'Patient records, names and identifiers',
  'ECG signals and chest X-ray images',
  'Any single patient’s diagnosis or test result',
]

function curve(from, to, bend = 0.25) {
  const mx = (from.x + to.x) / 2
  const my = (from.y + to.y) / 2
  const cx = mx + (to.y - from.y) * bend
  const cy = my - (to.x - from.x) * bend * 0.4
  return `M ${from.x} ${from.y} Q ${cx} ${cy} ${to.x} ${to.y}`
}

/** A dot that travels along a path, forever, while it is shown. */
function Packet({ path, color, delay = 0, r = 13 }) {
  return (
    <circle r={r} fill={color} stroke="white" strokeWidth="4" opacity="0.95">
      <animateMotion dur="2.2s" repeatCount="indefinite" begin={`${delay}s`} path={path} />
    </circle>
  )
}

function Ring({ at, color, r = 46, delay = 0 }) {
  return (
    <motion.circle
      cx={at.x}
      cy={at.y}
      r={r}
      fill="none"
      stroke={color}
      strokeWidth="5"
      initial={{ opacity: 0.9, scale: 0.7 }}
      animate={{ opacity: 0, scale: 1.5 }}
      transition={{ duration: 1.8, repeat: Infinity, delay, ease: 'easeOut' }}
      style={{ transformOrigin: `${at.x}px ${at.y}px` }}
    />
  )
}

function Tag({ at, children, color = '#0b1a30', dy = -62 }) {
  const width = 16 + children.length * 13
  return (
    <motion.g initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
      <rect x={at.x - width / 2} y={at.y + dy - 22} width={width} height="40" rx="20" fill={color} opacity="0.92" />
      <text x={at.x} y={at.y + dy + 5} textAnchor="middle" fontSize="22" fontWeight="600" fill="white" fontFamily="Inter, sans-serif">
        {children}
      </text>
    </motion.g>
  )
}

function Lock({ at }) {
  return (
    <g transform={`translate(${at.x + 34} ${at.y - 46})`}>
      <circle r="22" fill="#0b1a30" opacity="0.92" />
      <rect x="-9" y="-3" width="18" height="14" rx="3" fill="white" />
      <path d="M -6 -3 v -5 a 6 6 0 0 1 12 0 v 5" fill="none" stroke="white" strokeWidth="3" />
    </g>
  )
}

/** What moves in each step, drawn over the picture. */
function Overlay({ step }) {
  const blue = '#2f6fe4'
  const green = '#16a37a'
  const amber = '#d98a1c'
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true">
      <AnimatePresence mode="wait">
        <motion.g key={step} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.35 }}>
          {step === 'stay' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Ring at={h.data} color={amber} r={58} delay={i * 0.2} />
                <Lock at={h.data} />
              </g>
            ))}
          {step === 'train' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Ring at={h.model} color={blue} r={52} delay={i * 0.25} />
                <Packet path={`M ${h.data.x} ${h.data.y} L ${h.model.x} ${h.model.y}`} color={amber} delay={i * 0.3} r={10} />
              </g>
            ))}
          {step === 'send' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Packet path={curve(h.model, CENTER)} color={blue} delay={i * 0.35} />
                <Packet path={curve(h.model, CENTER)} color={blue} delay={i * 0.35 + 1.1} r={10} />
              </g>
            ))}
          {step === 'send' && <Tag at={CENTER} dy={-150} color={blue}>weights only</Tag>}
          {step === 'aggregate' && (
            <g>
              <Ring at={CENTER} color={blue} r={110} />
              <Ring at={CENTER} color={blue} r={110} delay={0.9} />
              <Tag at={CENTER} dy={-165} color="#0b1a30">Σ masked updates = average</Tag>
              {HOSPITALS.map((h, i) => (
                <Tag key={h.name} at={h.model} dy={64} color={i % 2 ? '#7a4be0' : blue}>
                  {i % 2 ? '− mask' : '+ mask'}
                </Tag>
              ))}
            </g>
          )}
          {step === 'return' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Packet path={curve(CENTER, h.model, -0.25)} color={green} delay={i * 0.3} />
                <Packet path={curve(CENTER, h.model, -0.25)} color={green} delay={i * 0.3 + 1.1} r={10} />
              </g>
            ))}
          {step === 'return' && <Tag at={CENTER} dy={-150} color={green}>global model v+1</Tag>}
          {step === 'evaluate' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Ring at={h.data} color={green} r={56} delay={i * 0.2} />
                <Packet path={`M ${h.model.x} ${h.model.y} L ${h.data.x} ${h.data.y}`} color={green} delay={i * 0.25} r={10} />
                <Packet path={curve(h.model, CENTER)} color="#0b1a30" delay={i * 0.4 + 0.8} r={9} />
                <Tag at={h.data} dy={-70} color={green}>
                  scored here
                </Tag>
              </g>
            ))}
          {step === 'evaluate' && <Tag at={CENTER} dy={-150} color="#0b1a30">only scores return</Tag>}
          {step === 'surveil' &&
            HOSPITALS.map((h, i) => (
              <g key={h.name}>
                <Packet path={curve(h.building, CENTER, 0.15)} color={amber} delay={i * 0.4} />
                <Tag at={h.building} dy={-110} color={amber}>
                  {['ILI 42', 'Dengue 17', 'AGE 9', 'ILI 31'][i]}
                </Tag>
              </g>
            ))}
          {step === 'surveil' && <Tag at={CENTER} dy={-150} color={amber}>weekly totals → map</Tag>}
        </motion.g>
      </AnimatePresence>
    </svg>
  )
}

function StepBlock({ index, step, onActive, active }) {
  const ref = useRef(null)
  // Active while the block crosses the middle of the window.
  const inView = useInView(ref, { margin: '-45% 0px -45% 0px' })
  useEffect(() => {
    if (inView) onActive(index)
  }, [inView, index, onActive])
  return (
    <li ref={ref} className="flex min-h-[46vh] items-center lg:min-h-[62vh]">
      <motion.div
        animate={{ opacity: active ? 1 : 0.35, x: active ? 0 : 12 }}
        transition={{ duration: 0.4 }}
        className={`w-full rounded-[22px] border px-6 py-5 ${active ? 'border-brand-500/40 bg-surface shadow-card' : 'border-line bg-surface/60'}`}
      >
        <p className="font-display text-xs font-semibold uppercase tracking-[0.14em] text-sand">
          Step {index + 1} · {step.label}
        </p>
        <h2 className="mt-2 text-lg font-semibold leading-snug text-ink">{step.title}</h2>
        <p className="mt-2 text-sm leading-relaxed text-muted">{step.body}</p>
      </motion.div>
    </li>
  )
}

export default function HowItWorks() {
  const [active, setActive] = useState(0)
  const step = STEPS[active]

  return (
    <>
      <PageHeader
        title="How it works"
        description="Scroll through one training round. The picture shows what moves at each step, and what never does."
      />

      <div className="grid gap-8 lg:grid-cols-[1.7fr_1fr]">
        {/* The picture stays in view while the steps scroll past */}
        <div className="sticky top-16 z-10 self-start lg:top-20">
          <div className="overflow-hidden rounded-[24px] border border-line bg-[#f3f8fe] shadow-card">
            <div className="relative">
              <img
                src={NETWORK_IMAGE.src}
                alt={NETWORK_IMAGE.alt}
                width={W}
                height={H}
                className="block h-auto w-full"
              />
              <Overlay step={step.key} />
            </div>
            <div className="flex items-center gap-3 border-t border-[#dbe5f2] bg-white/80 px-5 py-3">
              <span className="font-display text-sm font-bold text-[#0b1a30]">
                {active + 1}/{STEPS.length}
              </span>
              <AnimatePresence mode="wait">
                <motion.span
                  key={step.key}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.25 }}
                  className="text-sm font-medium text-[#33445e]"
                >
                  {step.title}
                </motion.span>
              </AnimatePresence>
            </div>
            <div className="h-1 bg-[#dbe5f2]">
              <motion.div
                className="bg-cta-gradient h-full"
                animate={{ width: `${((active + 1) / STEPS.length) * 100}%` }}
                transition={{ duration: 0.4 }}
              />
            </div>
          </div>
        </div>

        <ol aria-label="The steps of a training round" className="pb-[20vh]">
          {STEPS.map((s, index) => (
            <StepBlock key={s.key} index={index} step={s} active={index === active} onActive={setActive} />
          ))}
        </ol>
      </div>

      <Card as="aside" aria-labelledby="never-leaves" className="mt-4 border-brand-200 bg-brand-50">
        <CardBody>
          <h2 id="never-leaves" className="flex items-center gap-2 text-[15px] font-semibold text-brand-900">
            <ShieldCheck className="h-4 w-4 shrink-0 text-brand-700" aria-hidden="true" />
            What never leaves a hospital
          </h2>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm leading-relaxed text-ink">
            {NEVER_LEAVES.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <p className="mt-4 text-xs leading-relaxed text-muted">
            What is shared: model updates, how many records each hospital trained on, evaluation scores, and weekly case totals per region
            for disease surveillance, with small counts hidden. Model updates can still reveal something about the data they came from, so
            this reduces privacy risk rather than removing it.
          </p>
        </CardBody>
      </Card>
    </>
  )
}
