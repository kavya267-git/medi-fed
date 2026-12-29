import { PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { NavLink, useLocation, useNavigate } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { useAuth } from '../../context/AuthContext'
import { useSystem } from '../../context/SystemContext'
import { api } from '../../services/endpoints'
import { isRoundActive } from '../../utils/constants'
import { classNames } from '../../utils/format'
import { LogoMark } from './Logo'
import { groupForPath, navGroupsFor } from './navigation'

const PANEL_KEY = 'medifed.sidePanel'

/**
 * Live counts for the side panel (refreshed every minute). Each list is asked for only when its page is in this user's
 * menu, so nobody calls an endpoint they could not open anyway. A missing count is just left out.
 */
function useNavCounts(user, pages) {
  const [counts, setCounts] = useState({})
  const key = pages.join(' ')
  const load = useCallback(() => {
    if (!user) return
    const has = (to) => key.split(' ').includes(to)
    const ask = (to, call) => (has(to) ? Promise.resolve().then(call) : Promise.reject(new Error('not shown')))
    Promise.allSettled([
      ask('/hospitals', () => api.hospitals()),
      ask('/federated', () => api.rounds()),
      ask('/models', () => api.models()),
      ask('/hospital-requests', () => api.pendingRegistrations()),
    ]).then(([hospitals, rounds, models, pending]) => {
      const next = {}
      if (hospitals.status === 'fulfilled' && Array.isArray(hospitals.value)) {
        const online = hospitals.value.filter((h) => h.online).length
        next['/hospitals'] = { text: `${online}/${hospitals.value.length}`, title: `${online} of ${hospitals.value.length} hospitals online` }
      }
      if (rounds.status === 'fulfilled' && Array.isArray(rounds.value)) {
        const running = rounds.value.some(isRoundActive)
        const done = rounds.value.filter((r) => r.status === 'COMPLETED').length
        next['/federated'] = running ? { text: 'Live', tone: 'ok', title: 'A round is running' } : { text: String(done), title: `${done} rounds completed` }
      }
      if (models.status === 'fulfilled' && Array.isArray(models.value)) {
        const trained = models.value.filter((m) => m.latest_metrics).length
        next['/models'] = { text: String(trained), title: `${trained} models trained` }
      }
      if (pending.status === 'fulfilled' && Number(pending.value?.pending)) {
        next['/hospital-requests'] = { text: String(pending.value.pending), tone: 'warn', title: `${pending.value.pending} waiting for review` }
      }
      setCounts(next)
    })
  }, [user, key])
  useEffect(() => {
    load()
    const timer = setInterval(load, 60000)
    window.addEventListener('medifed:registrations-changed', load)
    return () => {
      clearInterval(timer)
      window.removeEventListener('medifed:registrations-changed', load)
    }
  }, [load])
  return counts
}

function CountChip({ count }) {
  if (!count) return null
  return (
    <span
      title={count.title}
      className={classNames(
        'ml-auto shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold tabular-nums',
        count.tone === 'warn' ? 'bg-warn text-white' : count.tone === 'ok' ? 'bg-ok-soft text-ok' : 'bg-white/10 text-muted',
      )}
    >
      {count.text}
    </span>
  )
}

function ModeNotice() {
  const { config } = useSystem()
  if (!config?.demo_mode) return null
  return (
    <div className="rounded-2xl border border-white/10 bg-white/5 px-3 py-3">
      <p className="text-xs font-semibold text-brand-900">Demo mode</p>
      <p className="mt-1 text-xs leading-relaxed text-muted">Hospitals and data are simulated. Training and metrics are computed for real on that data.</p>
    </div>
  )
}

/**
 * The desktop sidebar, in two parts. The rail has one icon per feature group (main features at the top, help and
 * settings at the foot); a group's name appears beside its icon on hover and focus. The side panel lists the chosen
 * group's pages with a line about each and live counts. The panel can be hidden; the choice is kept in this browser.
 */
export function Sidebar() {
  const { user } = useAuth()
  const location = useLocation()
  const navigate = useNavigate()
  const groups = navGroupsFor(user)
  const current = groupForPath(groups, location.pathname)
  const counts = useNavCounts(user, groups.flatMap((g) => g.items.map((item) => item.to)))
  const [panelOpen, setPanelOpen] = useState(() => {
    try {
      return localStorage.getItem(PANEL_KEY) !== '0'
    } catch {
      return true
    }
  })
  useEffect(() => {
    try {
      localStorage.setItem(PANEL_KEY, panelOpen ? '1' : '0')
    } catch {
      /* private mode */
    }
  }, [panelOpen])

  const [tip, setTip] = useState(null)
  const hideTimer = useRef(null)
  const show = (label, element, linger = false) => {
    clearTimeout(hideTimer.current)
    const box = element.getBoundingClientRect()
    setTip({ label, top: box.top + box.height / 2, left: box.right + 12 })
    if (linger) hideTimer.current = setTimeout(() => setTip(null), 1200)
  }
  const hide = () => {
    clearTimeout(hideTimer.current)
    setTip(null)
  }
  useEffect(() => () => clearTimeout(hideTimer.current), [])

  const choose = (group, element) => {
    show(group.label, element, true)
    if (group.items.length === 1) return navigate(group.items[0].to)
    if (current?.id === group.id) return setPanelOpen((open) => !open)
    setPanelOpen(true)
    navigate(group.items[0].to)
  }

  const showPanel = panelOpen && current && current.items.length > 1
  const railButton = (group) => {
    const active = current?.id === group.id
    const Icon = group.icon
    const pending = group.items.some((item) => counts[item.to]?.tone === 'warn')
    return (
      <button
        key={group.id}
        type="button"
        aria-label={group.label}
        aria-current={active ? 'page' : undefined}
        onMouseEnter={(event) => show(group.label, event.currentTarget)}
        onMouseLeave={hide}
        onFocus={(event) => show(group.label, event.currentTarget)}
        onBlur={hide}
        onClick={(event) => choose(group, event.currentTarget)}
        className={classNames(
          'relative flex h-11 w-11 items-center justify-center rounded-2xl transition-colors',
          active ? 'text-cta-ink' : 'text-muted hover:bg-white/10 hover:text-ink',
        )}
      >
        {active ? (
          <motion.span
            layoutId="rail-active"
            className="absolute inset-0 rounded-2xl bg-cta-gradient shadow-lg"
            transition={{ type: 'spring', stiffness: 500, damping: 40 }}
            aria-hidden="true"
          />
        ) : null}
        <Icon className="relative h-[18px] w-[18px]" aria-hidden="true" />
        {pending ? <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-warn ring-2 ring-canvas" aria-hidden="true" /> : null}
      </button>
    )
  }

  return (
    <aside className="sticky top-0 hidden h-screen shrink-0 border-r border-white/10 bg-canvas/50 backdrop-blur-xl lg:flex">
      {/* Rail */}
      <div className="flex w-[76px] flex-col items-center border-r border-white/10 py-5">
        <NavLink to="/" aria-label="MediFed home">
          <LogoMark className="h-10 w-10" />
        </NavLink>
        <button
          type="button"
          onClick={() => setPanelOpen((open) => !open)}
          aria-label={panelOpen ? 'Hide side panel' : 'Show side panel'}
          aria-expanded={panelOpen}
          className="mt-4 flex h-10 w-10 items-center justify-center rounded-xl border border-white/10 text-muted transition-colors hover:bg-white/10 hover:text-ink"
        >
          {panelOpen ? <PanelLeftClose className="h-4 w-4" aria-hidden="true" /> : <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />}
        </button>
        <nav aria-label="Main" className="mt-6 flex w-full flex-1 flex-col items-center overflow-y-auto overflow-x-hidden [scrollbar-width:none]" onScroll={hide}>
          <div className="flex flex-col items-center gap-1.5">{groups.filter((g) => !g.bottom).map(railButton)}</div>
          <div className="mt-auto flex flex-col items-center gap-1.5 pt-6">{groups.filter((g) => g.bottom).map(railButton)}</div>
        </nav>
      </div>

      {/* Side panel */}
      <AnimatePresence initial={false}>
        {showPanel ? (
          <motion.div
            key="panel"
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 264, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden"
          >
            <div className="flex h-full w-[264px] flex-col px-4 py-6">
              <AnimatePresence mode="wait" initial={false}>
                <motion.div
                  key={current.id}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 8 }}
                  transition={{ duration: 0.18 }}
                  className="flex min-h-0 flex-1 flex-col"
                >
                  <h2 className="px-2 font-display text-2xl font-bold text-ink">{current.label}</h2>
                  {current.description ? <p className="mt-1 px-2 text-xs text-muted">{current.description}</p> : null}
                  <nav aria-label={current.label} className="mt-5 flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto [scrollbar-width:thin]">
                    {current.items.map(({ to, label, icon: Icon, end, hint }) => (
                      <NavLink
                        key={to}
                        to={to}
                        end={end}
                        className={({ isActive }) =>
                          classNames(
                            'group relative flex items-start gap-3 rounded-2xl px-2.5 py-2.5 transition-colors',
                            isActive ? 'bg-white/[0.08] text-ink' : 'text-muted hover:bg-white/5 hover:text-ink',
                          )
                        }
                      >
                        {({ isActive }) => (
                          <>
                            {isActive ? (
                              <motion.span layoutId="panel-active" className="absolute left-0 top-2.5 h-[calc(100%-20px)] w-[3px] rounded-full bg-cta" aria-hidden="true" />
                            ) : null}
                            <span
                              className={classNames(
                                'flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border transition-colors',
                                isActive ? 'border-transparent bg-cta-gradient text-cta-ink' : 'border-white/10 bg-white/5',
                              )}
                            >
                              <Icon className="h-4 w-4" aria-hidden="true" />
                            </span>
                            <span className="min-w-0 flex-1">
                              <span className="flex items-center gap-2">
                                <span className={classNames('text-sm font-medium leading-tight', isActive ? 'text-ink' : '')}>{label}</span>
                                <CountChip count={counts[to]} />
                              </span>
                              {hint ? <span className="mt-0.5 block text-xs leading-snug text-muted">{hint}</span> : null}
                            </span>
                          </>
                        )}
                      </NavLink>
                    ))}
                  </nav>
                </motion.div>
              </AnimatePresence>
              <div className="pt-4">
                <ModeNotice />
              </div>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>

      <AnimatePresence>
        {tip ? (
          <motion.div
            key={tip.label}
            role="tooltip"
            initial={{ opacity: 0, x: -6 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -4 }}
            transition={{ duration: 0.15 }}
            style={{ top: tip.top, left: tip.left }}
            className="pointer-events-none fixed z-[1300] -translate-y-1/2 whitespace-nowrap rounded-xl border border-white/15 bg-[#0b1a30]/95 px-3 py-1.5 text-sm font-medium text-white shadow-xl backdrop-blur"
          >
            {tip.label}
          </motion.div>
        ) : null}
      </AnimatePresence>
    </aside>
  )
}
