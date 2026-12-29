import {
  ArrowRight,
  BedDouble,
  Building2,
  Lock,
  Network,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { NETWORK_IMAGE } from '../assets/illustrations'
import { Logo } from '../components/layout/Logo'
import { ParticleLayer } from '../components/particles/ParticleLayer'
import { ThemeToggle } from '../components/ui/ThemeToggle'
import { useAuth } from '../context/AuthContext'
import { useSystem } from '../context/SystemContext'

/** What each particle form stands for, shown under the animation as it changes. */
const STAGES = [
  'Each hospital trains on its own records',
  'Their updates are averaged at the coordinator',
  'One global AI model learns from all of them',
  'It grows stronger with every round',
  'The new model goes back to every hospital',
]

const FEATURES = [
  {
    icon: Network,
    title: 'Federated learning',
    text: 'Four hospitals train shared EHR, ECG, X-ray and diabetes models. Only model weights travel; records never do.',
  },
  {
    icon: Lock,
    title: 'Privacy by design',
    text: 'Secure aggregation masks each update, differential privacy (DP-SGD) bounds what a model can reveal, and every update is screened.',
  },
  {
    icon: TrendingUp,
    title: 'Disease surveillance',
    text: 'Weekly case counts per district, hotspot detection and forecasts for influenza-like illness, dengue and gastroenteritis.',
  },
  {
    icon: BedDouble,
    title: 'Resource planning',
    text: 'Beds, ICU, ventilators, staff and oxygen a hospital may need in the coming weeks, with what-if scenarios.',
  },
]

const STEPS = [
  { n: '01', title: 'Train locally', text: 'Each hospital trains the current model on its own patients.' },
  { n: '02', title: 'Share weights only', text: 'Masked model updates go to the coordinator. No records.' },
  { n: '03', title: 'Aggregate', text: 'The coordinator averages them into one better global model.' },
  { n: '04', title: 'Send it back', text: 'Every hospital gets the improved model and scores it on its own data.' },
]

const rise = {
  hidden: { opacity: 0, y: 24 },
  shown: { opacity: 1, y: 0, transition: { duration: 0.7, ease: [0.22, 1, 0.36, 1] } },
}

function PrimaryLink({ to, children }) {
  return (
    <Link
      to={to}
      className="bg-cta-gradient group inline-flex h-12 items-center gap-2 rounded-full px-7 text-[15px] font-semibold text-cta-ink shadow-[0_18px_40px_-18px_rgb(210_170_120/0.8)] transition-transform hover:-translate-y-0.5"
    >
      {children}
      <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-1" aria-hidden="true" />
    </Link>
  )
}

function SecondaryLink({ to, children }) {
  return (
    <Link
      to={to}
      className="inline-flex h-12 items-center gap-2 rounded-full border border-white/20 bg-white/5 px-7 text-[15px] font-semibold text-white backdrop-blur transition-colors hover:bg-white/10"
    >
      {children}
    </Link>
  )
}

/** The public front page: what MediFed is, the federated-learning animation, and the way in. */
export default function Landing() {
  const { status } = useAuth()
  const { config } = useSystem()
  const [stage, setStage] = useState(0)
  const signedIn = status === 'signedIn'
  const canRegister = Boolean(config?.hospital_registration_enabled)

  return (
    <div className="theme-dark relative min-h-screen overflow-x-hidden">
      {/* Soft glows behind everything */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="absolute -left-40 -top-40 h-[520px] w-[520px] rounded-full bg-brand-500/20 blur-[120px]" />
        <div className="absolute -right-32 top-1/3 h-[460px] w-[460px] rounded-full bg-sand/10 blur-[120px]" />
      </div>

      <header className="relative z-20 mx-auto flex max-w-7xl items-center justify-between px-6 py-6 lg:px-10">
        <Logo light />
        <nav aria-label="Front page" className="flex items-center gap-2 sm:gap-3">
          <a href="#how" className="hidden rounded-full px-4 py-2 text-sm font-medium text-muted hover:text-white sm:inline-block">
            How it works
          </a>
          {canRegister && !signedIn ? (
            <Link to="/register" className="hidden rounded-full px-4 py-2 text-sm font-medium text-muted hover:text-white md:inline-block">
              Register a hospital
            </Link>
          ) : null}
          <ThemeToggle />
          <Link
            to={signedIn ? '/' : '/login'}
            className="inline-flex h-10 items-center rounded-full border border-white/20 bg-white/5 px-5 text-sm font-semibold text-white hover:bg-white/10"
          >
            {signedIn ? 'Open dashboard' : 'Sign in'}
          </Link>
        </nav>
      </header>

      {/* Hero: the message on the left, the federated-learning animation on the right */}
      <section className="relative z-10 mx-auto grid max-w-7xl items-center gap-6 px-6 pb-10 pt-4 lg:min-h-[calc(100vh-96px)] lg:grid-cols-[1.15fr_1fr] lg:px-10">
        <motion.div initial="hidden" animate="shown" variants={{ shown: { transition: { staggerChildren: 0.12 } } }}>
          <motion.p
            variants={rise}
            className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/5 px-3.5 py-1.5 text-xs font-semibold uppercase tracking-[0.14em] text-sand"
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            Privacy-preserving healthcare AI
          </motion.p>
          <motion.h1
            variants={rise}
            className="mt-6 font-display text-[2rem] font-bold uppercase leading-[1.08] tracking-[-0.01em] text-white sm:text-[2.5rem] xl:text-[2.75rem]"
          >
            Hospitals train shared models together.
            <span className="text-sand-gradient block">Patient records stay where they are.</span>
          </motion.h1>
          <motion.p variants={rise} className="mt-6 max-w-xl text-[16px] leading-relaxed text-muted">
            MediFed lets hospitals build better diagnostic AI and track outbreaks as one network, without ever pooling patient data. Each
            hospital trains on its own EHR, ECG, X-ray and diabetes records; only model updates travel.
          </motion.p>
          <motion.div variants={rise} className="mt-9 flex flex-wrap gap-3">
            <PrimaryLink to={signedIn ? '/' : '/login'}>{signedIn ? 'Open dashboard' : 'Sign in'}</PrimaryLink>
            {canRegister && !signedIn ? <SecondaryLink to="/register">Register your hospital</SecondaryLink> : null}
          </motion.div>
          <motion.dl variants={rise} className="mt-12 grid max-w-lg grid-cols-3 gap-6">
            {[
              ['4', 'AI models'],
              ['0', 'patient records shared'],
              ['30', 'districts watched'],
            ].map(([value, label]) => (
              <div key={label}>
                <dt className="sr-only">{label}</dt>
                <dd className="font-display text-3xl font-bold text-white">{value}</dd>
                <dd className="mt-1 text-xs leading-snug text-muted">{label}</dd>
              </div>
            ))}
          </motion.dl>
        </motion.div>

        <motion.div
          className="relative h-[420px] sm:h-[520px] lg:h-[620px]"
          style={{
            maskImage: 'radial-gradient(ellipse 70% 65% at 50% 50%, black 55%, transparent 100%)',
            WebkitMaskImage: 'radial-gradient(ellipse 70% 65% at 50% 50%, black 55%, transparent 100%)',
          }}
          initial={{ opacity: 0, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 1.1, ease: [0.22, 1, 0.36, 1], delay: 0.2 }}
        >
          <ParticleLayer
            className="absolute inset-0"
            onStage={setStage}
            fallback={
              <div className="flex h-full items-center justify-center">
                <img src={NETWORK_IMAGE.src} alt={NETWORK_IMAGE.alt} className="w-full max-w-xl rounded-[28px] border border-white/15" />
              </div>
            }
          />
          <div className="pointer-events-none absolute inset-x-4 bottom-2 flex items-center justify-center gap-3">
            <span className="font-display text-xs font-semibold text-sand">0{stage + 1}</span>
            <AnimatePresence mode="wait">
              <motion.p
                key={stage}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.4 }}
                className="text-sm text-muted"
              >
                {STAGES[stage]}
              </motion.p>
            </AnimatePresence>
          </div>
        </motion.div>
      </section>

      {/* What it does */}
      <section className="relative z-10 mx-auto max-w-7xl px-6 py-20 lg:px-10">
        <motion.h2
          initial="hidden"
          whileInView="shown"
          viewport={{ once: true, margin: '-80px' }}
          variants={rise}
          className="font-display text-2xl font-bold uppercase text-white sm:text-3xl"
        >
          One platform, four jobs
        </motion.h2>
        <motion.div
          className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4"
          initial="hidden"
          whileInView="shown"
          viewport={{ once: true, margin: '-80px' }}
          variants={{ shown: { transition: { staggerChildren: 0.1 } } }}
        >
          {FEATURES.map(({ icon: Icon, title, text }) => (
            <motion.article
              key={title}
              variants={rise}
              whileHover={{ y: -6 }}
              className="glass rounded-[24px] p-6 transition-shadow hover:shadow-[0_30px_60px_-30px_rgb(3_10_24/0.9)]"
            >
              <span className="bg-cta-gradient inline-flex h-11 w-11 items-center justify-center rounded-2xl text-cta-ink">
                <Icon className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-5 text-lg font-semibold text-white">{title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-muted">{text}</p>
            </motion.article>
          ))}
        </motion.div>
      </section>

      {/* The cycle in four steps */}
      <section id="how" className="relative z-10 mx-auto max-w-7xl scroll-mt-10 px-6 py-20 lg:px-10">
        <div className="grid items-center gap-12 lg:grid-cols-2">
          <motion.img
            src={NETWORK_IMAGE.src}
            alt={NETWORK_IMAGE.alt}
            initial={{ opacity: 0, x: -30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: '-80px' }}
            transition={{ duration: 0.8, ease: [0.22, 1, 0.36, 1] }}
            className="w-full rounded-[28px] border border-white/15 shadow-[0_40px_80px_-40px_rgb(3_10_24/0.9)]"
          />
          <div>
            <h2 className="font-display text-2xl font-bold uppercase text-white sm:text-3xl">How a round works</h2>
            <ol className="mt-8 space-y-4">
              {STEPS.map((step, index) => (
                <motion.li
                  key={step.n}
                  initial={{ opacity: 0, x: 30 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  viewport={{ once: true, margin: '-60px' }}
                  transition={{ duration: 0.6, delay: index * 0.08, ease: [0.22, 1, 0.36, 1] }}
                  className="glass flex gap-4 rounded-[20px] p-5"
                >
                  <span className="font-display text-xl font-bold text-sand">{step.n}</span>
                  <div>
                    <h3 className="font-semibold text-white">{step.title}</h3>
                    <p className="mt-1 text-sm leading-relaxed text-muted">{step.text}</p>
                  </div>
                </motion.li>
              ))}
            </ol>
          </div>
        </div>
      </section>

      {/* Call to action */}
      <section className="relative z-10 mx-auto max-w-7xl px-6 pb-20 lg:px-10">
        <motion.div
          initial="hidden"
          whileInView="shown"
          viewport={{ once: true }}
          variants={rise}
          className="glass flex flex-col items-start justify-between gap-6 rounded-[28px] p-8 sm:flex-row sm:items-center sm:p-10"
        >
          <div className="flex items-start gap-4">
            <ShieldCheck className="mt-1 h-8 w-8 shrink-0 text-sand" aria-hidden="true" />
            <div>
              <h2 className="text-xl font-semibold text-white">Bring your hospital into the network</h2>
              <p className="mt-1 max-w-xl text-sm leading-relaxed text-muted">
                Your records stay on your own computer. You get a model trained on every member hospital, and a planning view for your beds.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-3">
            {canRegister && !signedIn ? (
              <SecondaryLink to="/register">
                <Building2 className="h-4 w-4" aria-hidden="true" />
                Register
              </SecondaryLink>
            ) : null}
            <PrimaryLink to={signedIn ? '/' : '/login'}>{signedIn ? 'Open dashboard' : 'Sign in'}</PrimaryLink>
          </div>
        </motion.div>
      </section>

      <footer className="relative z-10 border-t border-white/10">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-6 py-8 text-xs leading-relaxed text-faint sm:flex-row sm:items-center sm:justify-between lg:px-10">
          <p>MediFed · Dept. of CSE (AI &amp; ML), A.G.M Rural College of Engineering and Technology, Varur, Hubballi</p>
          <p className="max-w-lg sm:text-right">
            Hospitals and data in this demo are SIMULATED. A research prototype, not a medical device. Federated learning reduces the need
            to centralise patient data; it does not by itself guarantee privacy.
          </p>
        </div>
      </footer>
    </div>
  )
}
