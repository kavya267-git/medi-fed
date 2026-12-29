import { LogOut, Menu, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'motion/react'
import { useAuth } from '../../context/AuthContext'
import { useSystem } from '../../context/SystemContext'
import { ROLE_LABELS } from '../../utils/constants'
import { classNames } from '../../utils/format'
import { SimulatedTag } from '../ui/Badge'
import { ThemeToggle } from '../ui/ThemeToggle'
import { Logo, LogoMark } from './Logo'
import { api } from '../../services/endpoints'
import { navItemsFor } from './navigation'

/** Pending hospital registrations, for the administrator's nav badge. Refreshed every 30 s and after a review. */
function usePendingRegistrations(user) {
  const [count, setCount] = useState(0)
  const load = useCallback(() => {
    if (user?.role !== 'admin') return
    // A missing count must never break the page: the badge is a hint, the page itself has the list.
    Promise.resolve()
      .then(() => api.pendingRegistrations())
      .then((result) => setCount(Number(result?.pending) || 0))
      .catch(() => {})
  }, [user?.role])
  useEffect(() => {
    load()
    if (user?.role !== 'admin') return undefined
    const timer = setInterval(load, 30000)
    window.addEventListener('medifed:registrations-changed', load)
    return () => {
      clearInterval(timer)
      window.removeEventListener('medifed:registrations-changed', load)
    }
  }, [load, user?.role])
  return count
}

function PendingBadge({ count, compact }) {
  if (!count) return null
  return (
    <span
      className={classNames(
        'relative rounded-full bg-warn font-semibold text-white',
        compact ? 'absolute -right-1 -top-1 min-w-[18px] px-1 text-center text-[10px] leading-[18px]' : 'ml-auto px-2 py-0.5 text-xs',
      )}
      aria-label={`${count} pending`}
    >
      {count}
    </span>
  )
}

/** The full sidebar list with labels (the phone menu). */
function Navigation({ onNavigate, layoutId = 'nav-active' }) {
  const { user } = useAuth()
  const pending = usePendingRegistrations(user)
  return (
    <nav aria-label="Main" className="flex flex-col gap-0.5 px-3">
      {navItemsFor(user).map(({ to, label, icon: Icon, end, badge }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={onNavigate}
          className={({ isActive }) =>
            classNames(
              'relative flex items-center gap-3 rounded-full px-3.5 py-2 text-sm font-medium transition-colors',
              isActive ? 'text-cta-ink' : 'text-muted hover:bg-white/5 hover:text-ink',
            )
          }
        >
          {({ isActive }) => (
            <>
              {isActive ? (
                <motion.span
                  layoutId={layoutId}
                  className="absolute inset-0 rounded-full bg-cta-gradient"
                  transition={{ type: 'spring', stiffness: 500, damping: 40 }}
                  aria-hidden="true"
                />
              ) : null}
              <Icon className="relative h-4 w-4 shrink-0" aria-hidden="true" />
              <span className="relative">{label}</span>
              {badge === 'pendingRegistrations' ? <PendingBadge count={pending} /> : null}
            </>
          )}
        </NavLink>
      ))}
    </nav>
  )
}

/**
 * The desktop sidebar: one icon per page. The page's name appears beside the icon on hover and on keyboard focus
 * (and for a moment after a click). The bubble is fixed to the window, so the rail's scrolling cannot clip it.
 */
function IconRail() {
  const { user } = useAuth()
  const pending = usePendingRegistrations(user)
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

  return (
    <>
      <nav aria-label="Main" className="flex flex-col items-center gap-1.5 px-2" onScroll={hide}>
        {navItemsFor(user).map(({ to, label, icon: Icon, end, badge }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            aria-label={label}
            onMouseEnter={(event) => show(label, event.currentTarget)}
            onMouseLeave={hide}
            onFocus={(event) => show(label, event.currentTarget)}
            onBlur={hide}
            onClick={(event) => show(label, event.currentTarget, true)}
            className={({ isActive }) =>
              classNames(
                'relative flex h-11 w-11 items-center justify-center rounded-2xl transition-colors',
                isActive ? 'text-cta-ink' : 'text-muted hover:bg-white/10 hover:text-ink',
              )
            }
          >
            {({ isActive }) => (
              <>
                {isActive ? (
                  <motion.span
                    layoutId="rail-active"
                    className="absolute inset-0 rounded-2xl bg-cta-gradient shadow-lg"
                    transition={{ type: 'spring', stiffness: 500, damping: 40 }}
                    aria-hidden="true"
                  />
                ) : null}
                <Icon className="relative h-[18px] w-[18px]" aria-hidden="true" />
                {badge === 'pendingRegistrations' ? <PendingBadge count={pending} compact /> : null}
              </>
            )}
          </NavLink>
        ))}
      </nav>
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
    </>
  )
}

function ModeNotice() {
  const { config } = useSystem()
  if (!config?.demo_mode) return null
  return (
    <div className="mx-3 rounded-2xl border border-white/10 bg-white/5 px-3 py-3">
      <p className="text-xs font-semibold text-brand-900">Demo mode</p>
      <p className="mt-1 text-xs leading-relaxed text-muted">
        Hospitals and data are simulated. Training and metrics are computed for real on that data.
      </p>
    </div>
  )
}

export function AppShell() {
  const { user, signOut } = useAuth()
  const { config } = useSystem()
  const location = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)

  useEffect(() => setMenuOpen(false), [location.pathname])

  return (
    <div className="min-h-screen lg:flex">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2 focus:text-sm"
      >
        Skip to content
      </a>

      {/* Sidebar (desktop): an icon rail; names appear on hover */}
      <aside className="sticky top-0 hidden h-screen w-[76px] shrink-0 flex-col items-center border-r border-white/10 bg-canvas/50 backdrop-blur-xl lg:flex">
        <NavLink to="/" aria-label="MediFed home" className="py-5">
          <LogoMark className="h-10 w-10" />
        </NavLink>
        <div className="w-full flex-1 overflow-y-auto overflow-x-hidden pb-4 [scrollbar-width:none]">
          <IconRail />
        </div>
      </aside>

      {/* Drawer (mobile) */}
      {menuOpen ? (
        <div className="fixed inset-0 z-[1200] lg:hidden">
          <button type="button" aria-label="Close menu" className="absolute inset-0 bg-brand-950/50" onClick={() => setMenuOpen(false)} />
          <div className="relative flex h-full w-72 max-w-[85%] flex-col bg-canvas pb-4">
            <div className="flex items-center justify-between px-5 py-5">
              <Logo />
              <button type="button" aria-label="Close menu" onClick={() => setMenuOpen(false)} className="rounded p-1 text-muted">
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto">
              <Navigation onNavigate={() => setMenuOpen(false)} layoutId="nav-active-mobile" />
            </div>
            <ModeNotice />
          </div>
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-[1000] flex h-14 items-center justify-between gap-3 border-b border-white/10 bg-canvas/60 px-4 backdrop-blur-xl lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              aria-label="Open menu"
              onClick={() => setMenuOpen(true)}
              className="rounded p-1.5 text-muted hover:bg-canvas lg:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>
            {config?.demo_mode ? <SimulatedTag label={config.simulated_label} /> : null}
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden text-right leading-tight sm:block">
              <p className="max-w-56 truncate text-sm font-medium text-ink">{user?.display_name || user?.email}</p>
              <p className="text-xs text-muted">{ROLE_LABELS[user?.role] || user?.role}</p>
            </div>
            <ThemeToggle />
            <button
              type="button"
              onClick={signOut}
              className="inline-flex h-9 shrink-0 items-center gap-2 whitespace-nowrap rounded-full border border-white/20 px-3 text-sm font-medium text-ink hover:bg-white/10 sm:px-4"
            >
              <LogOut className="h-4 w-4" aria-hidden="true" />
              Sign out
            </button>
          </div>
        </header>
        <main id="main" className="mx-auto w-full max-w-[1320px] flex-1 px-4 py-7 lg:px-8">
          {/* Each page arrives with one short rise; the navigation pill slides to show where you went. */}
          <motion.div
            key={location.pathname}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
          >
            <Outlet />
          </motion.div>
        </main>
      </div>
    </div>
  )
}
