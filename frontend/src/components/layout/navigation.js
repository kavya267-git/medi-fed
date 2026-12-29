import {
  Activity,
  BellRing,
  Building2,
  BrainCircuit,
  Home,
  Radar,
  CircleHelp,
  ClipboardList,
  BedDouble,
  Hospital,
  Inbox,
  Layers,
  LayoutDashboard,
  Lightbulb,
  Map as MapIcon,
  ScrollText,
  Settings,
  Syringe,
  TrendingUp,
} from 'lucide-react'
import { canSeeAudit, canSeeOfficerViews, isHealthOfficer, isHospitalOperator } from '../../utils/constants'

export const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/hospitals', label: 'Hospitals', icon: Building2 },
  { to: '/federated', label: 'Federated Learning', icon: Activity },
  { to: '/models', label: 'Models', icon: Layers },
  { to: '/situation', label: 'Situation report', icon: ClipboardList },
  { to: '/surveillance', label: 'Disease Surveillance', icon: MapIcon },
  { to: '/alerts', label: 'Alerts', icon: BellRing },
  { to: '/forecasting', label: 'Forecasting', icon: TrendingUp },
  { to: '/explainability', label: 'Explainability', icon: Lightbulb },
  { to: '/audit', label: 'Audit Logs', icon: ScrollText },
  { to: '/how-it-works', label: 'How it works', icon: CircleHelp },
  { to: '/settings', label: 'Settings', icon: Settings },
]

const MY_HOSPITAL = { to: '/my-hospital', label: 'My hospital', icon: Hospital }
const PLANNING = { to: '/planning', label: 'Resource planning', icon: BedDouble }
/** Administrators and FL coordinators: doses needed per region from the forecasts. */
export const VACCINE_PLANNING = { to: '/vaccine-planning', label: 'Vaccine Planning', icon: Syringe }
/** Administrators: the public hospital registrations to review. The badge shows how many are pending. */
export const HOSPITAL_REQUESTS = { to: '/hospital-requests', label: 'Hospital requests', icon: Inbox, badge: 'pendingRegistrations' }

/** What a health officer may open (their jurisdiction only; see docs/permissions.md). */
const HEALTH_OFFICER_PAGES = ['/situation', '/surveillance', '/alerts', '/forecasting', '/how-it-works', '/settings']
const OFFICER_VIEWS = ['/situation', '/alerts']

/** The sidebar for this user. The server enforces the same rules; this only hides what it would refuse. */
export function navItemsFor(user) {
  if (isHealthOfficer(user)) {
    return NAV_ITEMS.filter((item) => HEALTH_OFFICER_PAGES.includes(item.to)).map((item) =>
      item.to === '/surveillance' ? { ...item, label: 'Jurisdiction map' } : item,
    )
  }
  const items = NAV_ITEMS.filter(
    (item) => (item.to !== '/audit' || canSeeAudit(user)) && (!OFFICER_VIEWS.includes(item.to) || canSeeOfficerViews(user)),
  )
  if (user?.role === 'hospital_manager') return [PLANNING, MY_HOSPITAL, ...items]
  if (user?.role === 'admin') return [...items.slice(0, -1), PLANNING, VACCINE_PLANNING, HOSPITAL_REQUESTS, items[items.length - 1]]
  if (user?.role === 'coordinator') return [...items.slice(0, -1), VACCINE_PLANNING, items[items.length - 1]]
  if (isHospitalOperator(user))
    return user?.self_registered || user?.plans_resources ? [MY_HOSPITAL, PLANNING, ...items] : [MY_HOSPITAL, ...items]
  return items
}

/** One line under each page in the side panel. */
export const NAV_HINTS = {
  '/': 'Rounds, models and hospitals at a glance',
  '/my-hospital': 'Your node, data and the global model on your patients',
  '/planning': 'Beds, ICU, staff, oxygen and the COVID-19 demo',
  '/hospitals': 'Who takes part, and who is online',
  '/federated': 'Start and follow training rounds',
  '/models': 'Global models and their scores',
  '/hospital-requests': 'Registrations waiting for review',
  '/situation': 'This week, in plain words',
  '/surveillance': 'Unusual case counts on the map',
  '/alerts': 'Warnings to act on',
  '/forecasting': 'Cases expected in the coming weeks',
  '/vaccine-planning': 'Doses needed per region',
  '/explainability': 'Why a model decided what it did',
  '/audit': 'Every action, tamper-evident',
  '/how-it-works': 'A training round, step by step',
  '/settings': 'Your account and the system',
}

/** The rail's groups, top to bottom; `bottom` groups sit at the foot of the rail. A page in no group is never lost:
 *  it goes to "More". */
const GROUPS = [
  { id: 'home', label: 'Home', icon: Home, pages: ['/'] },
  { id: 'hospital', label: 'My hospital', icon: Hospital, pages: ['/my-hospital', '/planning'], description: 'Your hospital, its data and its plans' },
  { id: 'training', label: 'Training', icon: BrainCircuit, pages: ['/federated', '/models', '/hospitals', '/hospital-requests'], description: 'Federated learning across the hospitals' },
  { id: 'surveillance', label: 'Surveillance', icon: Radar, pages: ['/situation', '/surveillance', '/alerts', '/forecasting', '/vaccine-planning'], description: 'Disease watch for the districts' },
  { id: 'insights', label: 'Insights', icon: Lightbulb, pages: ['/explainability', '/audit'], description: 'Explanations and the audit trail' },
  { id: 'help', label: 'How it works', icon: CircleHelp, pages: ['/how-it-works'], bottom: true },
  { id: 'settings', label: 'Settings', icon: Settings, pages: ['/settings'], bottom: true },
]

/**
 * The same pages as navItemsFor(user), grouped for the rail and its side panel. A group shows only the pages this
 * user may open, and a group with none is left out.
 */
export function navGroupsFor(user) {
  const items = navItemsFor(user)
  const placed = new Set()
  const groups = GROUPS.map((group) => {
    const pages = group.pages.map((to) => items.find((item) => item.to === to)).filter(Boolean)
    pages.forEach((item) => placed.add(item.to))
    // A health officer's map is labelled for their jurisdiction; a one-page group takes its page's label.
    const label = pages.length === 1 && group.id !== 'home' ? pages[0].label : group.label
    const icon = pages.length === 1 && group.id !== 'home' ? pages[0].icon : group.icon
    return { ...group, label, icon, items: pages.map((item) => ({ ...item, hint: NAV_HINTS[item.to] })) }
  }).filter((group) => group.items.length)
  const rest = items.filter((item) => !placed.has(item.to))
  if (rest.length) groups.splice(groups.length - 2, 0, { id: 'more', label: 'More', icon: Layers, items: rest.map((item) => ({ ...item, hint: NAV_HINTS[item.to] })) })
  return groups
}

/** The group a path belongs to (a page's own sub-pages, such as /hospitals/x, count as that page). */
export function groupForPath(groups, pathname) {
  const matches = (to) => (to === '/' ? pathname === '/' : pathname === to || pathname.startsWith(`${to}/`))
  return groups.find((group) => group.items.some((item) => matches(item.to))) || null
}
