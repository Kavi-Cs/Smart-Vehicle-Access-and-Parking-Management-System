import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownLeft,
  ArrowUpRight,
  Bell,
  Camera,
  CarFront,
  Check,
  CheckCircle2,
  Clock3,
  Download,
  Eye,
  LayoutDashboard,
  Lock,
  LogIn,
  LogOut,
  Maximize2,
  Minimize2,
  Plus,
  Radio,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Unlock,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'

import Login from './components/Login'
import {
  getCurrentUser,
  getToken,
  clearToken,
  getVehicleEvents,
  getSecurityAlerts,
  getDashboardStats,
  updateSecurityAlert,
} from './services/api'

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8000'
const WS_URL =
  (import.meta.env.VITE_WS_URL as string | undefined) ||
  `${API_BASE.replace(/^http/, 'ws')}/ws`
const WHITELIST_STORAGE_KEY = 'smartvehicle_custom_whitelist_v1'

type Direction = 'ENTRY' | 'EXIT' | 'UNKNOWN'
type AlertStatus = 'Open' | 'Acknowledged' | 'Resolved'
type PageId = 'Overview' | 'Vehicle Events' | 'Security Alerts' | 'Vehicle History' | 'Analytics' | 'Settings'

type VehicleEvent = {
  id: string
  plate: string
  time: string
  camera: string
  device: string
  confidence?: number
  direction: Direction
  registration: 'Registered' | 'Not Registered'
  authorization: 'Authorized' | 'Unauthorized' | 'Unverified'
  crop_image?: string | null
}

type SecurityAlert = {
  id: string
  title: string
  description: string
  plate: string
  time: string
  severity: 'High' | 'Medium' | 'Low'
  status: AlertStatus
}

type WhitelistEntry = {
  plate: string
  owner: string
  role: string
  addedAt: string
}

type WsStatus = 'connecting' | 'connected' | 'disconnected'

const DEFAULT_WHITELIST: WhitelistEntry[] = [
  { plate: 'CAB 6789', owner: 'Eng. Faculty Fleet', role: 'Faculty Staff', addedAt: 'System Default' },
  { plate: 'WP CAA 1234', owner: 'Admin Directorate', role: 'Administration', addedAt: 'System Default' },
  { plate: '65 SRI 1234', owner: 'University Pool', role: 'Official Vehicle', addedAt: 'System Default' },
]

const navigation: { label: PageId; shortLabel: string; icon: typeof LayoutDashboard }[] = [
  { label: 'Overview', shortLabel: 'Live Console', icon: LayoutDashboard },
  { label: 'Vehicle Events', shortLabel: 'Event Log', icon: CarFront },
  { label: 'Security Alerts', shortLabel: 'Alerts', icon: ShieldAlert },
  { label: 'Vehicle History', shortLabel: 'Plate Search', icon: Clock3 },
  { label: 'Analytics', shortLabel: 'Analytics', icon: Activity },
  { label: 'Settings', shortLabel: 'Whitelist', icon: Settings },
]

let sharedAudioCtx: AudioContext | null = null

function normalizePlate(plate: string): string {
  return plate.replace(/[\s\-]/g, '').toUpperCase()
}

function csvEscape(value: string | number): string {
  const str = String(value ?? '')
  return `"${str.replace(/"/g, '""')}"`
}

function playAlertChime() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    if (!sharedAudioCtx) {
      sharedAudioCtx = new AudioCtx()
    }
    if (sharedAudioCtx.state === 'suspended') {
      sharedAudioCtx.resume().catch(() => {})
    }
    const ctx = sharedAudioCtx
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(880, ctx.currentTime)
    osc.frequency.exponentialRampToValueAtTime(587.33, ctx.currentTime + 0.18)
    gain.gain.setValueAtTime(0.08, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22)
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + 0.23)
  } catch {
    // Ignore autoplay restriction
  }
}

function StatusPill({
  children,
  tone = 'neutral',
  pulse = false,
}: {
  children: React.ReactNode
  tone?: 'neutral' | 'green' | 'red' | 'amber' | 'cyan'
  pulse?: boolean
}) {
  const styles = {
    neutral: 'bg-slate-800 text-slate-200 border-slate-600/70',
    green: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/40 shadow-[0_0_16px_-2px_rgba(16,185,129,0.45)]',
    red: 'bg-rose-500/20 text-rose-200 border-rose-400/50 shadow-[0_0_16px_-2px_rgba(244,63,94,0.5)]',
    amber: 'bg-amber-500/15 text-amber-200 border-amber-400/40',
    cyan: 'bg-cyan-500/15 text-cyan-200 border-cyan-400/40 shadow-[0_0_16px_-2px_rgba(34,211,238,0.4)]',
  }
  const dotColors = {
    neutral: 'bg-slate-300',
    green: 'bg-emerald-400',
    red: 'bg-rose-400',
    amber: 'bg-amber-400',
    cyan: 'bg-cyan-400',
  }
  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-bold uppercase tracking-wider ${styles[tone]}`}>
      {pulse && (
        <span className="relative flex h-2 w-2">
          <span className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-80 ${dotColors[tone]}`} />
          <span className={`relative inline-flex h-2 w-2 rounded-full ${dotColors[tone]}`} />
        </span>
      )}
      {children}
    </span>
  )
}

/** High-Visibility Sri Lankan Embossed License Plate */
function SriLankanPlate({ plate, size = 'md' }: { plate: string; size?: 'sm' | 'md' | 'lg' }) {
  const clean = (plate || 'UNKNOWN').toUpperCase()
  const isVintage = clean.includes('SRI')

  const sizing = {
    sm: 'px-2.5 py-1 text-sm rounded-md',
    md: 'px-3.5 py-1.5 text-lg rounded-lg',
    lg: 'px-5 py-2 text-2xl rounded-xl',
  }[size]

  return (
    <div
      className={`inline-flex items-center gap-2 border-2 border-slate-300 bg-gradient-to-b from-white via-slate-50 to-slate-200 font-mono font-black tracking-wider text-slate-950 shadow-[0_4px_14px_rgba(0,0,0,0.55),inset_0_1px_0_#ffffff] ${sizing}`}
    >
      <span className="flex flex-col items-center justify-center border-r-2 border-slate-300 pr-2 text-[9px] font-black leading-none text-slate-700">
        <span>LK</span>
        <span className={`mt-1 h-1.5 w-3 rounded-[1px] ${isVintage ? 'bg-amber-500' : 'bg-cyan-600'}`} />
      </span>
      <span className="tracking-[0.08em]">{clean}</span>
    </div>
  )
}

function PlateThumbnail({ src, alt, size = 'md' }: { src?: string | null; alt: string; size?: 'sm' | 'md' | 'lg' }) {
  const dims =
    size === 'sm'
      ? 'h-12 w-20'
      : size === 'lg'
        ? 'h-32 w-56'
        : 'h-16 w-28'

  if (!src) {
    return (
      <div className={`flex ${dims} shrink-0 items-center justify-center rounded-xl border border-white/15 bg-slate-950 text-slate-500`}>
        <CarFront size={size === 'lg' ? 36 : 22} />
      </div>
    )
  }
  return (
    <div className={`group relative ${dims} shrink-0 overflow-hidden rounded-xl border border-white/20 bg-black shadow-md`}>
      <img src={src} alt={alt} className="h-full w-full object-cover transition duration-300 group-hover:scale-105" />
    </div>
  )
}

/** High-Impact Luminous KPI Card */
function HeroMetricCard({
  label,
  value,
  sublabel,
  icon: Icon,
  theme,
}: {
  label: string
  value: string
  sublabel: string
  icon: typeof CarFront
  theme: 'cyan' | 'emerald' | 'sky' | 'rose'
}) {
  const styles = {
    cyan: {
      card: 'border-cyan-400/30 bg-gradient-to-br from-cyan-500/15 via-[#0B1222] to-[#080D19] shadow-[0_10px_30px_-10px_rgba(34,211,238,0.25)]',
      icon: 'bg-cyan-400/20 text-cyan-300 border-cyan-400/40',
      number: 'text-white drop-shadow-[0_0_18px_rgba(34,211,238,0.35)]',
      accentLine: 'from-cyan-400 to-transparent',
    },
    emerald: {
      card: 'border-emerald-400/30 bg-gradient-to-br from-emerald-500/15 via-[#0B1222] to-[#080D19] shadow-[0_10px_30px_-10px_rgba(16,185,129,0.25)]',
      icon: 'bg-emerald-400/20 text-emerald-300 border-emerald-400/40',
      number: 'text-emerald-200 drop-shadow-[0_0_18px_rgba(16,185,129,0.35)]',
      accentLine: 'from-emerald-400 to-transparent',
    },
    sky: {
      card: 'border-sky-400/30 bg-gradient-to-br from-sky-500/15 via-[#0B1222] to-[#080D19] shadow-[0_10px_30px_-10px_rgba(56,189,248,0.25)]',
      icon: 'bg-sky-400/20 text-sky-300 border-sky-400/40',
      number: 'text-sky-200 drop-shadow-[0_0_18px_rgba(56,189,248,0.35)]',
      accentLine: 'from-sky-400 to-transparent',
    },
    rose: {
      card: 'border-rose-400/35 bg-gradient-to-br from-rose-500/20 via-[#0B1222] to-[#080D19] shadow-[0_10px_30px_-10px_rgba(244,63,94,0.3)]',
      icon: 'bg-rose-500/20 text-rose-300 border-rose-400/40',
      number: 'text-rose-200 drop-shadow-[0_0_18px_rgba(244,63,94,0.4)]',
      accentLine: 'from-rose-400 to-transparent',
    },
  }[theme]

  return (
    <div className={`relative overflow-hidden rounded-2xl border p-5 transition-transform duration-200 hover:-translate-y-0.5 ${styles.card}`}>
      <div className={`absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r ${styles.accentLine}`} />
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-extrabold uppercase tracking-wider text-slate-300">{label}</p>
          <div className={`mt-2 font-mono text-4xl font-black tracking-tight sm:text-5xl ${styles.number}`}>
            {value}
          </div>
          <p className="mt-2 text-xs font-medium text-slate-300/80">{sublabel}</p>
        </div>
        <div className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border ${styles.icon}`}>
          <Icon size={24} strokeWidth={2.2} />
        </div>
      </div>
    </div>
  )
}

function CaptureRowCard({
  event,
  onSelect,
}: {
  event: VehicleEvent
  onSelect: (ev: VehicleEvent) => void
}) {
  const isReg = event.registration === 'Registered'
  return (
    <button
      type="button"
      onClick={() => onSelect(event)}
      className="capture-card-enter group flex w-full items-center gap-4 border-b border-white/[0.08] px-4 py-3.5 text-left transition hover:bg-white/[0.06] last:border-b-0"
    >
      <PlateThumbnail src={event.crop_image} alt={event.plate} size="md" />
      <div className="min-w-0 flex-1">
        <SriLankanPlate plate={event.plate} size="md" />
        <div className="mt-2 flex flex-wrap items-center gap-2.5 text-xs font-semibold text-slate-300">
          <span className="inline-flex items-center gap-1 font-mono text-white">
            <Clock3 size={13} className="text-cyan-400" /> {event.time}
          </span>
          <span className="text-slate-600">•</span>
          <span>{event.camera}</span>
          <span className="text-slate-600">•</span>
          {event.confidence !== undefined && (
            <span className={`font-mono ${event.confidence >= 70 ? 'text-emerald-300' : 'text-amber-300'}`}>
              {event.confidence.toFixed(0)}% conf
            </span>
          )}
        </div>
      </div>
      <div className="flex flex-col items-end gap-2">
        <StatusPill tone={isReg ? 'green' : 'red'}>{isReg ? 'Authorized' : 'Alert'}</StatusPill>
        <span className="text-xs font-semibold text-cyan-300 opacity-0 transition group-hover:opacity-100">
          Inspect →
        </span>
      </div>
    </button>
  )
}

function useLiveVehicleFeed(
  soundEnabled: boolean,
  whitelistSet: Set<string>,
  enabled: boolean
) {
  const [events, setEvents] = useState<VehicleEvent[]>([])
  const [alerts, setAlerts] = useState<SecurityAlert[]>([])
  const [wsStatus, setWsStatus] = useState<WsStatus>('connecting')
  const [streamKey, setStreamKey] = useState(0)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimeoutRef = useRef<number | null>(null)
  const alertCounterRef = useRef(300)
  const seenIdsRef = useRef<Set<string>>(new Set())
  const soundRef = useRef(soundEnabled)
  const whitelistRef = useRef(whitelistSet)

  soundRef.current = soundEnabled
  whitelistRef.current = whitelistSet

  useEffect(() => {
    if (!enabled) {
      setWsStatus('disconnected')
      return
    }

    let cancelled = false

    function buildAlert(payload: VehicleEvent): SecurityAlert {
      alertCounterRef.current += 1
      return {
        id: `ALT-${alertCounterRef.current}`,
        title: 'Unregistered vehicle detected',
        description: `${payload.plate} · ${payload.camera} · ${payload.direction}`,
        plate: payload.plate,
        time: payload.time,
        severity: 'High',
        status: 'Open',
      }
    }

    function ingestEvent(payload: VehicleEvent) {
      if (!payload?.id || seenIdsRef.current.has(payload.id)) return
      seenIdsRef.current.add(payload.id)

      setEvents((current) => [payload, ...current].slice(0, 500))

      const isWhitelisted = whitelistRef.current.has(normalizePlate(payload.plate))
      if (payload.registration === 'Not Registered' && !isWhitelisted) {
        if (soundRef.current) playAlertChime()
        const newAlert = buildAlert(payload)
        setAlerts((current) => [newAlert, ...current].slice(0, 120))
      }
    }

    async function loadHistory() {
      try {
        const history = await getVehicleEvents()

        if (cancelled) return

        const mappedEvents: VehicleEvent[] = history.map((log: {
          id: number
          registration_number: string
          direction: string
          camera_id: string
          authorized: boolean
          timestamp: string
          vehicle_id: number | null
        }) => ({
          id: String(log.id),
          plate: log.registration_number,
          time: new Date(log.timestamp).toLocaleString('en-GB', {
            timeZone: 'Asia/Colombo',
            day: '2-digit',
            month: '2-digit',
            year: 'numeric',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
            hour12: false,
          }),
          camera: log.camera_id,
          device: 'Backend',
          direction: log.direction.toUpperCase() as Direction,
          registration: log.vehicle_id !== null ? 'Registered' : 'Not Registered',
          authorization: log.authorized ? 'Authorized' : 'Unauthorized',
        }))

        const uniqueHistory = mappedEvents.filter(
          (event) => !seenIdsRef.current.has(event.id)
        )

        uniqueHistory.forEach((event) => seenIdsRef.current.add(event.id))

        setEvents(uniqueHistory.slice(0, 500))
      } catch (err) {
        console.error('Failed to load database event history:', err)
      }
    }

    function connect() {
      if (cancelled) return
      setWsStatus('connecting')

      const socket = new WebSocket(WS_URL)
      wsRef.current = socket

      socket.onopen = () => {
        if (!cancelled) {
          setWsStatus('connected')
          setStreamKey((k) => k + 1)
        }
      }

      socket.onmessage = (messageEvent) => {
        if (cancelled) return
        try {
          const payload: VehicleEvent = JSON.parse(messageEvent.data)
          ingestEvent(payload)
        } catch (err) {
          console.error('Failed to parse WebSocket message', err)
        }
      }

      socket.onclose = () => {
        if (cancelled) return
        setWsStatus('disconnected')
        reconnectTimeoutRef.current = window.setTimeout(connect, 2000)
      }

      socket.onerror = () => {
        socket.close()
      }
    }

    loadHistory().then(connect)

    return () => {
      cancelled = true
      if (reconnectTimeoutRef.current) window.clearTimeout(reconnectTimeoutRef.current)
      wsRef.current?.close()
    }
  }, [enabled])

  return { events, setAlerts, alerts, wsStatus, streamKey, bumpStream: () => setStreamKey((k) => k + 1) }
}

export default function App() {
    const [currentUser, setCurrentUser] = useState<{
    email: string
    role: string
  } | null>(null)

  const [authLoading, setAuthLoading] = useState(true)

  useEffect(() => {
    async function checkSession() {
      if (!getToken()) {
        setAuthLoading(false)
        return
      }

      try {
        const user = await getCurrentUser()

        if (user.role === 'admin') {
          setCurrentUser(user)
        } else {
          clearToken()
        }
      } catch {
        clearToken()
      } finally {
        setAuthLoading(false)
      }
    }

    checkSession()
  }, [])
  const [activePage, setActivePage] = useState<PageId>('Overview')
  const [search, setSearch] = useState('')
  const [directionFilter, setDirectionFilter] = useState('All directions')
  const [streamTab, setStreamTab] = useState<'SPLIT' | 'ALL' | 'ALERTS'>('SPLIT')
  const [alertFilter, setAlertFilter] = useState('All alerts')
  const [selectedAlert, setSelectedAlert] = useState<SecurityAlert | null>(null)
  const [inspectedEvent, setInspectedEvent] = useState<VehicleEvent | null>(null)
  const [toast, setToast] = useState('')
  const [selectedCamera, setSelectedCamera] = useState('CAM-01')
  const [hudOverlay, setHudOverlay] = useState(true)
  const [feedFullscreen, setFeedFullscreen] = useState(false)
  const [videoError, setVideoError] = useState(false)
  const [soundEnabled, setSoundEnabled] = useState(true)
  const [gateState, setGateState] = useState<'AUTO' | 'ENTRY_OPEN' | 'EXIT_OPEN' | 'LOCKDOWN'>('AUTO')
  const [clock, setClock] = useState(() => new Date())
  const [backendStats, setBackendStats] = useState({
    vehicles_inside: 0,
    entries_today: 0,
    exits_today: 0,
  })

  const toastTimerRef = useRef<number | null>(null)

  const [whitelist, setWhitelist] = useState<WhitelistEntry[]>(() => {
    try {
      const saved = localStorage.getItem(WHITELIST_STORAGE_KEY)
      return saved ? JSON.parse(saved) : DEFAULT_WHITELIST
    } catch {
      return DEFAULT_WHITELIST
    }
  })
  const [newPlateInput, setNewPlateInput] = useState('')
  const [newOwnerInput, setNewOwnerInput] = useState('')
  const [newRoleInput, setNewRoleInput] = useState('Faculty Staff')

  const whitelistSet = useMemo(() => new Set(whitelist.map((w) => normalizePlate(w.plate))), [whitelist])

  useEffect(() => {
    try {
      localStorage.setItem(WHITELIST_STORAGE_KEY, JSON.stringify(whitelist))
    } catch {
      // ignore storage errors
    }
  }, [whitelist])

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      if (selectedAlert) setSelectedAlert(null)
      else if (inspectedEvent) setInspectedEvent(null)
      else if (feedFullscreen) setFeedFullscreen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedAlert, inspectedEvent, feedFullscreen])

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    }
  }, [])

  const { events: rawEvents, alerts, setAlerts, wsStatus, streamKey, bumpStream } = useLiveVehicleFeed(
    soundEnabled,
    whitelistSet,
    currentUser !== null
  )

  // Load dashboard statistics from PostgreSQL
  useEffect(() => {
    if (!currentUser) return

    let cancelled = false

    async function loadDashboardStats() {
      try {
        const data = await getDashboardStats()

        if (cancelled) return

        setBackendStats({
          vehicles_inside: data.vehicles_inside,
          entries_today: data.entries_today,
          exits_today: data.exits_today,
        })
      } catch (error) {
        console.error('Failed to load dashboard statistics:', error)
      }
    }

    loadDashboardStats()

    const refreshTimer = window.setInterval(loadDashboardStats, 10000)

    return () => {
      cancelled = true
      window.clearInterval(refreshTimer)
    }
  }, [currentUser])

  // Load persistent security alerts from PostgreSQL
  useEffect(() => {
    if (!currentUser) return

    let cancelled = false

    async function loadSecurityAlerts() {
      try {
        const data = await getSecurityAlerts()

        if (cancelled) return

        const statusMap: Record<string, AlertStatus> = {
          open: 'Open',
          acknowledged: 'Acknowledged',
          resolved: 'Resolved',
        }

        const mappedAlerts: SecurityAlert[] = data.alerts.map((alert: {
          id: number
          registration_number: string
          direction: string
          timestamp: string
          status: string
          message: string
        }) => ({
          id: String(alert.id),
          title: 'Unauthorized vehicle detected',
          description: `${alert.direction.toUpperCase()} · ${alert.message}`,
          plate: alert.registration_number,
          time: new Date(alert.timestamp).toLocaleString('en-GB', {
            timeZone: 'Asia/Colombo',
            day: '2-digit',
            month: '2-digit',
            year: 'numeric',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
            hour12: false,
          }),
          severity: 'High',
          status: statusMap[alert.status] ?? 'Open',
        }))

        setAlerts(mappedAlerts)
      } catch (error) {
        console.error('Failed to load security alerts:', error)
      }
    }

    // Load immediately when the administrator logs in
    loadSecurityAlerts()

    // Refresh alerts every 10 seconds
    const refreshTimer = window.setInterval(() => {
      loadSecurityAlerts()
    }, 5000)

    return () => {
      cancelled = true
      window.clearInterval(refreshTimer)
    }
  }, [currentUser, setAlerts])

  useEffect(() => {
    if (wsStatus === 'connected') setVideoError(false)
  }, [wsStatus, streamKey])

  const events = useMemo(() => {
    return rawEvents.map((ev) => {
      if (whitelistSet.has(normalizePlate(ev.plate))) {
        return { ...ev, registration: 'Registered' as const, authorization: 'Authorized' as const }
      }
      return ev
    })
  }, [rawEvents, whitelistSet])

  const showToast = useCallback((msg: string) => {
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    setToast(msg)
    toastTimerRef.current = window.setTimeout(() => setToast(''), 3200)
  }, [])

  function addPlateToWhitelist(plate: string, owner = 'Authorized Campus Vehicle', role = 'Verified Pass') {
    const formatted = plate.trim().toUpperCase()
    if (!formatted) return
    if (whitelistSet.has(normalizePlate(formatted))) {
      showToast(`${formatted} is already authorized.`)
      return
    }
    setWhitelist((prev) => [
      {
        plate: formatted,
        owner: owner.trim() || 'Authorized Campus Vehicle',
        role: role.trim() || 'Verified Pass',
        addedAt: new Date().toLocaleTimeString(),
      },
      ...prev,
    ])
    showToast(`Authorized ${formatted} and synced to campus whitelist.`)
  }

  function removePlateFromWhitelist(plate: string) {
    setWhitelist((prev) => prev.filter((item) => normalizePlate(item.plate) !== normalizePlate(plate)))
    showToast(`Removed ${plate} from whitelist.`)
  }

  const latestEvent = events[0] ?? null
  const inEvents = useMemo(() => events.filter((e) => e.direction === 'ENTRY'), [events])
  const outEvents = useMemo(() => events.filter((e) => e.direction === 'EXIT'), [events])
  const alertEvents = useMemo(() => events.filter((e) => e.registration === 'Not Registered'), [events])

  const metrics = useMemo(() => {
    const unresolved = alerts.filter(
      (a) => a.status === 'Open'
    ).length

    return {
      entries: backendStats.entries_today,
      exits: backendStats.exits_today,
      inside: backendStats.vehicles_inside,
      unresolved,
    }
  }, [backendStats, alerts])

  const filteredEvents = useMemo(() => {
    const query = search.trim().toLowerCase()
    return events.filter((event) => {
      const matchesSearch =
        !query ||
        `${event.plate} ${event.id} ${event.camera} ${event.device}`.toLowerCase().includes(query)
      const matchesDirection = directionFilter === 'All directions' || event.direction === directionFilter
      return matchesSearch && matchesDirection
    })
  }, [events, search, directionFilter])

  const filteredAlerts = useMemo(() => {
    const query = search.trim().toLowerCase()
    return alerts.filter((alert) => {
      const matchesSearch =
        !query ||
        `${alert.title} ${alert.description} ${alert.plate} ${alert.id}`.toLowerCase().includes(query)
      const matchesStatus = alertFilter === 'All alerts' || alert.status === alertFilter
      return matchesSearch && matchesStatus
    })
  }, [alerts, search, alertFilter])

  async function updateAlert(id: string, status: AlertStatus) {
    try {
      const backendStatus =
        status === 'Acknowledged' ? 'acknowledged' : 'resolved'

      await updateSecurityAlert(Number(id), backendStatus)

      setAlerts((current) =>
        current.map((alert) =>
          alert.id === id ? { ...alert, status } : alert
        )
      )

      setSelectedAlert(null)
      showToast(`Alert ${id} marked ${status.toLowerCase()}.`)
    } catch (error) {
      showToast(
        error instanceof Error ? error.message : 'Failed to update alert.'
      )
    }
  }

  function exportEvents() {
    const header = 'Event ID,Plate,Time,Camera,Device,Direction,Registration Status,Authorization,Confidence'
    const rows = filteredEvents.map((event) =>
      [
        event.id,
        event.plate,
        event.time,
        event.camera,
        event.device,
        event.direction,
        event.registration,
        event.authorization,
        event.confidence?.toFixed(1) ?? 'N/A',
      ]
        .map(csvEscape)
        .join(',')
    )
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `smartvehicle-events-${new Date().toISOString().slice(0, 10)}.csv`
    link.click()
    URL.revokeObjectURL(url)
    showToast(`Exported ${filteredEvents.length} events to CSV.`)
  }

  function triggerGateAction(mode: 'AUTO' | 'ENTRY_OPEN' | 'EXIT_OPEN' | 'LOCKDOWN', label: string) {
    setGateState(mode)
    showToast(`Gate Hardware: ${label}`)
  }

  const liveTone = wsStatus === 'connected' ? 'green' : wsStatus === 'connecting' ? 'amber' : 'red'
  const liveLabel = wsStatus === 'connected' ? 'AI ONLINE' : wsStatus === 'connecting' ? 'CONNECTING' : 'OFFLINE'

  if (authLoading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#03060E] text-cyan-400">
        Checking administrator session...
      </div>
    )
  }

  if (!currentUser) {
    return <Login onLogin={(user) => setCurrentUser(user)} />
  }

  return (
    <div className="tactical-grid min-h-screen bg-[#03060E] text-white selection:bg-cyan-400 selection:text-slate-950">
      {/* Top Ambient Spotlight */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-80 bg-[radial-gradient(ellipse_75%_55%_at_50%_-15%,rgba(34,211,238,0.16),transparent)]" />

      {/* ==================== TOP GLASS COMMAND NAVIGATION BAR ==================== */}
      <header className="sticky top-0 z-40 border-b border-white/15 bg-[#060A15]/90 backdrop-blur-2xl">
        <div className="mx-auto flex max-w-[1920px] flex-wrap items-center justify-between gap-4 px-5 py-3.5 lg:px-8">
          {/* Brand Identity */}
          <div className="flex items-center gap-3.5">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-400 via-sky-400 to-emerald-400 text-slate-950 shadow-[0_0_24px_rgba(34,211,238,0.5)]">
              <ShieldCheck size={25} strokeWidth={2.5} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-black tracking-tight text-white">SmartVehicle</span>
                <span className="rounded-md bg-cyan-400 px-2 py-0.5 text-[11px] font-black tracking-wider text-slate-950">
                  VISION PRO
                </span>
              </div>
              <p className="text-xs font-medium text-slate-300">University Autonomous Gate &amp; ANPR System</p>
            </div>
          </div>

          {/* Segmented Pill Navigation */}
          <nav className="flex flex-wrap items-center gap-1.5 rounded-2xl border border-white/15 bg-slate-950/90 p-1.5 shadow-inner">
            {navigation.map(({ label, shortLabel, icon: Icon }) => {
              const active = activePage === label
              return (
                <button
                  key={label}
                  onClick={() => {
                    setActivePage(label)
                    setSearch('')
                  }}
                  className={`flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-bold transition-all ${
                    active
                      ? 'bg-gradient-to-r from-cyan-400 to-emerald-400 text-slate-950 shadow-[0_0_20px_rgba(34,211,238,0.45)]'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon size={17} strokeWidth={2.3} />
                  <span>{shortLabel}</span>
                  {label === 'Security Alerts' && metrics.unresolved > 0 && (
                    <span
                      className={`ml-0.5 rounded-full px-2 py-0.5 font-mono text-xs font-black ${
                        active ? 'bg-slate-950 text-white' : 'bg-rose-500 text-white'
                      }`}
                    >
                      {metrics.unresolved}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>

          {/* Right Live Telemetry Controls */}
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2.5 rounded-xl border border-white/15 bg-slate-900/90 px-3.5 py-2 sm:flex">
              <Radio size={15} className="animate-pulse text-cyan-400" />
              <span className="font-mono text-sm font-extrabold tracking-wider text-white">
                {clock.toLocaleTimeString([], { hour12: false })}
              </span>
            </div>

            <button
              onClick={() => {
                setSoundEnabled((s) => {
                  const next = !s
                  showToast(next ? 'Security alert audio enabled.' : 'Security alert audio muted.')
                  return next
                })
              }}
              title={soundEnabled ? 'Mute alert sound' : 'Enable alert sound'}
              className={`flex h-10 w-10 items-center justify-center rounded-xl border transition ${
                soundEnabled
                  ? 'border-cyan-400/40 bg-cyan-400/15 text-cyan-300 hover:bg-cyan-400/25'
                  : 'border-white/15 bg-slate-900 text-slate-400 hover:text-white'
              }`}
            >
              {soundEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
            </button>

            <button
              onClick={() => setActivePage('Security Alerts')}
              aria-label="Security Alerts"
              className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-white/15 bg-slate-900 text-slate-200 hover:border-white/30 hover:text-white"
            >
              <Bell size={18} />
              {metrics.unresolved > 0 && (
                <span className="absolute -right-1.5 -top-1.5 flex h-5 min-w-5 items-center justify-center rounded-full bg-rose-500 px-1 font-mono text-[11px] font-black text-white shadow-[0_0_12px_rgba(244,63,94,0.9)]">
                  {metrics.unresolved}
                </span>
              )}
            </button>

            <StatusPill tone={liveTone} pulse={wsStatus === 'connected'}>
              {liveLabel}
            </StatusPill>
          </div>
        </div>
      </header>

      {/* ==================== MAIN WORKSPACE ==================== */}
      <main className="mx-auto max-w-[1920px] space-y-6 p-5 lg:px-8 lg:py-6">
        {/* ==================== OVERVIEW PAGE ==================== */}
        {activePage === 'Overview' && (
          <div className="grid gap-6 xl:grid-cols-[1fr_500px]">
            {/* LEFT HERO COLUMN: 4 LUMINOUS KPI CARDS + OPTICAL CAMERA STAGE */}
            <div className="space-y-6">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <HeroMetricCard
                  label="Vehicles Inside"
                  value={String(metrics.inside)}
                  sublabel="Active campus occupancy"
                  icon={CarFront}
                  theme="cyan"
                />
                <HeroMetricCard
                  label="Entries Today"
                  value={String(metrics.entries)}
                  sublabel="Inbound gate crossings"
                  icon={ArrowDownLeft}
                  theme="emerald"
                />
                <HeroMetricCard
                  label="Exits Today"
                  value={String(metrics.exits)}
                  sublabel="Outbound gate crossings"
                  icon={ArrowUpRight}
                  theme="sky"
                />
                <HeroMetricCard
                  label="Open Alerts"
                  value={String(metrics.unresolved)}
                  sublabel="Unregistered plates"
                  icon={ShieldAlert}
                  theme="rose"
                />
              </div>

              {/* OPTICAL CAMERA STAGE */}
              <section
                className={`overflow-hidden rounded-2xl border border-white/15 bg-[#080E1C] shadow-[0_20px_50px_rgba(0,0,0,0.65)] ${
                  feedFullscreen ? 'fixed inset-4 z-50 flex flex-col bg-[#03060E]' : ''
                }`}
              >
                {/* Camera Header */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/15 bg-slate-950/90 px-5 py-4">
                  <div className="flex items-center gap-3.5">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/40 bg-cyan-400/15 text-cyan-300">
                      <Camera size={20} />
                    </div>
                    <div>
                      <div className="flex items-center gap-2.5">
                        <h2 className="text-base font-extrabold text-white">Live Optical ANPR Feed</h2>
                        <span className="rounded-md border border-emerald-400/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-xs font-bold text-emerald-300">
                          YOLO11n + EasyOCR
                        </span>
                      </div>
                      <p className="text-xs font-medium text-slate-300">
                        Real-time bounding box tracking &amp; multi-frame license plate resolution
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <select
                      value={selectedCamera}
                      onChange={(e) => setSelectedCamera(e.target.value)}
                      className="rounded-xl border border-white/20 bg-slate-900 px-3.5 py-2 text-xs font-bold text-white outline-none focus:border-cyan-400"
                    >
                      <option value="CAM-01">CAM-01 · Main Gate (Dual-Lane)</option>
                      <option value="CAM-02">CAM-02 · North Entrance</option>
                    </select>

                    <button
                      onClick={() => setHudOverlay((h) => !h)}
                      className={`rounded-xl border px-3.5 py-2 text-xs font-bold transition ${
                        hudOverlay
                          ? 'border-cyan-400/50 bg-cyan-400/20 text-cyan-200'
                          : 'border-white/15 bg-slate-900 text-slate-300'
                      }`}
                    >
                      HUD {hudOverlay ? 'ON' : 'OFF'}
                    </button>

                    <button
                      onClick={exportEvents}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-white/20 bg-slate-900 px-3.5 py-2 text-xs font-bold text-white hover:bg-slate-800"
                    >
                      <Download size={14} /> CSV
                    </button>

                    <button
                      onClick={() => setFeedFullscreen((f) => !f)}
                      title={feedFullscreen ? 'Exit fullscreen' : 'Fullscreen feed'}
                      className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/20 bg-slate-900 text-white hover:bg-slate-800"
                    >
                      {feedFullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
                    </button>
                  </div>
                </div>

                {/* Video Viewport */}
                <div className={`hud-scanline relative flex w-full items-center justify-center bg-black ${feedFullscreen ? 'flex-1' : 'aspect-video'}`}>
                  {wsStatus === 'connected' && !videoError ? (
                    <>
                      <img
                        key={streamKey}
                        src={`${API_BASE}/video_feed?t=${streamKey}`}
                        alt="Live ANPR camera feed"
                        onError={() => setVideoError(true)}
                        className="h-full w-full object-contain"
                      />
                      {hudOverlay && (
                        <div className="pointer-events-none absolute inset-0 p-5">
                          <div className="absolute left-5 top-5 h-7 w-7 border-l-2 border-t-2 border-cyan-400" />
                          <div className="absolute right-5 top-5 h-7 w-7 border-r-2 border-t-2 border-cyan-400" />
                          <div className="absolute bottom-5 left-5 h-7 w-7 border-b-2 border-l-2 border-cyan-400" />
                          <div className="absolute bottom-5 right-5 h-7 w-7 border-b-2 border-r-2 border-cyan-400" />

                          <div className="inline-flex items-center gap-2.5 rounded-xl border border-white/20 bg-black/75 px-3.5 py-1.5 font-mono text-xs font-bold text-white backdrop-blur-md">
                            <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-500" />
                            <span>LIVE · {selectedCamera} · {clock.toLocaleTimeString([], { hour12: false })}</span>
                          </div>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="flex flex-col items-center gap-3 p-8 text-center">
                      <WifiOff size={40} className="text-amber-400" />
                      <p className="text-base font-bold text-white">
                        {videoError ? 'Video Stream Interrupted' : 'Waiting for Backend Video Stream'}
                      </p>
                      <p className="text-xs text-slate-300">
                        Ensure backend server is running at {API_BASE}
                      </p>
                      {videoError && (
                        <button
                          onClick={() => {
                            setVideoError(false)
                            bumpStream()
                          }}
                          className="mt-1 rounded-xl border border-cyan-400/40 bg-cyan-500/20 px-4 py-2 text-xs font-extrabold text-cyan-200 hover:bg-cyan-500/30"
                        >
                          Reconnect Stream
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {/* Hardware Gate Control Bar */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/15 bg-slate-950 px-5 py-3.5">
                  <div className="flex items-center gap-3">
                    <span className="text-xs font-extrabold uppercase tracking-wider text-slate-300">
                      Gate Barrier Status:
                    </span>
                    <StatusPill
                      tone={
                        gateState === 'LOCKDOWN'
                          ? 'red'
                          : gateState === 'AUTO'
                            ? 'cyan'
                            : 'green'
                      }
                    >
                      {gateState.replace('_', ' ')}
                    </StatusPill>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <button
                      onClick={() => triggerGateAction('ENTRY_OPEN', 'Entry Boom Barrier Opened')}
                      className="inline-flex items-center gap-2 rounded-xl border border-emerald-400/40 bg-emerald-500/20 px-4 py-2 text-xs font-extrabold text-emerald-200 transition hover:bg-emerald-500/30"
                    >
                      <Unlock size={15} /> Open Entry
                    </button>
                    <button
                      onClick={() => triggerGateAction('EXIT_OPEN', 'Exit Boom Barrier Opened')}
                      className="inline-flex items-center gap-2 rounded-xl border border-sky-400/40 bg-sky-500/20 px-4 py-2 text-xs font-extrabold text-sky-200 transition hover:bg-sky-500/30"
                    >
                      <Unlock size={15} /> Open Exit
                    </button>
                    <button
                      onClick={() =>
                        triggerGateAction(
                          gateState === 'LOCKDOWN' ? 'AUTO' : 'LOCKDOWN',
                          gateState === 'LOCKDOWN' ? 'Restored Automatic AI Mode' : 'EMERGENCY LOCKDOWN ACTIVATED'
                        )
                      }
                      className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-xs font-extrabold transition ${
                        gateState === 'LOCKDOWN'
                          ? 'border-cyan-400/50 bg-cyan-500/25 text-cyan-200'
                          : 'border-rose-400/40 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30'
                      }`}
                    >
                      <Lock size={15} /> {gateState === 'LOCKDOWN' ? 'Release Lockdown' : 'Emergency Lockdown'}
                    </button>
                  </div>
                </div>
              </section>
            </div>

            {/* RIGHT COLUMN (500px WIDE): LATEST SPOTLIGHT + HIGH-VISIBILITY LIVE CAPTURES */}
            <div className="flex flex-col gap-5">
              {/* HERO SPOTLIGHT: MOST RECENT CAPTURE */}
              <section className="relative overflow-hidden rounded-2xl border border-cyan-400/35 bg-gradient-to-br from-cyan-500/15 via-[#0B1224] to-[#080D19] p-5 shadow-[0_12px_35px_-10px_rgba(34,211,238,0.3)]">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sparkles size={16} className="text-cyan-300" />
                    <span className="text-xs font-extrabold uppercase tracking-widest text-cyan-200">
                      Latest Vehicle Capture
                    </span>
                  </div>
                  {latestEvent && (
                    <StatusPill tone={latestEvent.direction === 'ENTRY' ? 'green' : latestEvent.direction === 'EXIT' ? 'cyan' : 'amber'}>
                      {latestEvent.direction === 'ENTRY'
                        ? 'IN · ENTRY'
                        : latestEvent.direction === 'EXIT'
                          ? 'OUT · EXIT'
                          : 'UNKNOWN'}
                    </StatusPill>
                  )}
                </div>

                {latestEvent ? (
                  <div
                    onClick={() => setInspectedEvent(latestEvent)}
                    className="mt-4 flex cursor-pointer items-center gap-4 rounded-xl border border-white/15 bg-black/50 p-3.5 transition hover:border-cyan-400/50"
                  >
                    <PlateThumbnail src={latestEvent.crop_image} alt={latestEvent.plate} size="md" />
                    <div className="min-w-0 flex-1">
                      <SriLankanPlate plate={latestEvent.plate} size="lg" />
                      <div className="mt-2.5 flex flex-wrap items-center gap-2.5 text-xs font-bold text-slate-200">
                        <span className="font-mono text-cyan-300">{latestEvent.time}</span>
                        <span>•</span>
                        <span>{latestEvent.camera}</span>
                        <span>•</span>
                        <StatusPill tone={latestEvent.registration === 'Registered' ? 'green' : 'red'}>
                          {latestEvent.registration}
                        </StatusPill>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="mt-4 rounded-xl border border-white/10 bg-black/40 p-5 text-center text-sm font-medium text-slate-300">
                    Waiting for incoming vehicles at the gate...
                  </div>
                )}
              </section>

              {/* STREAM VIEW SWITCHER */}
              <div className="flex items-center justify-between rounded-2xl border border-white/15 bg-[#080E1C] p-2">
                {(
                  [
                    { id: 'SPLIT', label: 'Split IN / OUT' },
                    { id: 'ALL', label: `All (${events.length})` },
                    { id: 'ALERTS', label: `Alerts (${alertEvents.length})` },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => setStreamTab(tab.id)}
                    className={`flex-1 rounded-xl py-2 text-xs font-extrabold tracking-wide transition ${
                      streamTab === tab.id
                        ? 'bg-cyan-400 text-slate-950 shadow-[0_0_16px_rgba(34,211,238,0.4)]'
                        : 'text-slate-300 hover:bg-white/10 hover:text-white'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* STREAM PANELS */}
              {streamTab === 'SPLIT' ? (
                <div className="flex flex-1 flex-col gap-5">
                  {/* IN — ENTRY CAPTURES */}
                  <section className="flex h-[340px] flex-col overflow-hidden rounded-2xl border border-emerald-400/35 bg-[#080E1C] shadow-[0_10px_30px_-12px_rgba(16,185,129,0.3)]">
                    <div className="flex items-center justify-between border-b border-emerald-400/25 bg-gradient-to-r from-emerald-500/20 to-transparent px-4 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-emerald-400/20 text-emerald-300">
                          <LogIn size={17} />
                        </span>
                        <h3 className="text-sm font-extrabold uppercase tracking-wider text-emerald-200">
                          IN — Entry Captures
                        </h3>
                      </div>
                      <span className="rounded-xl bg-emerald-400 px-3 py-1 font-mono text-sm font-black text-slate-950">
                        {inEvents.length}
                      </span>
                    </div>
                    <div className="flex-1 overflow-y-auto">
                      {inEvents.length === 0 ? (
                        <div className="flex h-full items-center justify-center p-6 text-sm font-medium text-slate-400">
                          No entry captures yet.
                        </div>
                      ) : (
                        inEvents.map((event) => (
                          <CaptureRowCard key={event.id} event={event} onSelect={setInspectedEvent} />
                        ))
                      )}
                    </div>
                  </section>

                  {/* OUT — EXIT CAPTURES */}
                  <section className="flex h-[340px] flex-col overflow-hidden rounded-2xl border border-sky-400/35 bg-[#080E1C] shadow-[0_10px_30px_-12px_rgba(56,189,248,0.3)]">
                    <div className="flex items-center justify-between border-b border-sky-400/25 bg-gradient-to-r from-sky-500/20 to-transparent px-4 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-sky-400/20 text-sky-300">
                          <LogOut size={17} />
                        </span>
                        <h3 className="text-sm font-extrabold uppercase tracking-wider text-sky-200">
                          OUT — Exit Captures
                        </h3>
                      </div>
                      <span className="rounded-xl bg-sky-400 px-3 py-1 font-mono text-sm font-black text-slate-950">
                        {outEvents.length}
                      </span>
                    </div>
                    <div className="flex-1 overflow-y-auto">
                      {outEvents.length === 0 ? (
                        <div className="flex h-full items-center justify-center p-6 text-sm font-medium text-slate-400">
                          No exit captures yet.
                        </div>
                      ) : (
                        outEvents.map((event) => (
                          <CaptureRowCard key={event.id} event={event} onSelect={setInspectedEvent} />
                        ))
                      )}
                    </div>
                  </section>
                </div>
              ) : (
                <section className="flex h-[700px] flex-col overflow-hidden rounded-2xl border border-white/15 bg-[#080E1C]">
                  <div className="border-b border-white/15 bg-slate-950/80 px-4 py-3.5">
                    <h3 className="text-sm font-extrabold uppercase tracking-wider text-white">
                      {streamTab === 'ALL' ? 'Unified Chronological Stream' : 'Unregistered Security Alerts'}
                    </h3>
                  </div>
                  <div className="flex-1 overflow-y-auto">
                    {(streamTab === 'ALL' ? events : alertEvents).length === 0 ? (
                      <div className="flex h-full items-center justify-center p-6 text-sm font-medium text-slate-400">
                        No records in this view yet.
                      </div>
                    ) : (
                      (streamTab === 'ALL' ? events : alertEvents).map((event) => (
                        <CaptureRowCard key={event.id} event={event} onSelect={setInspectedEvent} />
                      ))
                    )}
                  </div>
                </section>
              )}
            </div>
          </div>
        )}

        {/* ==================== VEHICLE EVENTS PAGE ==================== */}
        {activePage === 'Vehicle Events' && (
          <section className="overflow-hidden rounded-2xl border border-white/15 bg-[#080E1C]">
            <div className="flex flex-col gap-4 border-b border-white/15 p-6 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-lg font-extrabold text-white">Master Vehicle Event Ledger</h2>
                <p className="mt-1 text-sm text-slate-300">Click any row to inspect plate crop or authorize vehicle.</p>
              </div>
              <div className="flex flex-wrap gap-3">
                <div className="relative">
                  <Search size={16} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search plate, event ID..."
                    className="w-full rounded-xl border border-white/20 bg-slate-950 py-2.5 pl-10 pr-4 text-sm text-white outline-none focus:border-cyan-400 sm:w-72"
                  />
                </div>
                <select
                  value={directionFilter}
                  onChange={(e) => setDirectionFilter(e.target.value)}
                  className="rounded-xl border border-white/20 bg-slate-950 px-4 py-2.5 text-sm font-bold text-white outline-none focus:border-cyan-400"
                >
                  <option>All directions</option>
                  <option>ENTRY</option>
                  <option>EXIT</option>
                  <option>UNKNOWN</option>
                </select>
                <button
                  onClick={exportEvents}
                  className="inline-flex items-center gap-2 rounded-xl border border-white/20 bg-slate-900 px-4 py-2.5 text-sm font-bold text-white hover:bg-slate-800"
                >
                  <Download size={16} /> Export CSV
                </button>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[960px] text-left">
                <thead className="bg-slate-950 text-xs font-extrabold uppercase tracking-wider text-slate-300">
                  <tr>
                    {['Plate Crop', 'Event / Time', 'Number Plate', 'Camera / Node', 'Confidence', 'Direction', 'Status', 'Action'].map(
                      (label) => (
                        <th key={label} className="px-5 py-4">
                          {label}
                        </th>
                      )
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/10">
                  {filteredEvents.map((event) => (
                    <tr
                      key={event.id}
                      onClick={() => setInspectedEvent(event)}
                      className="cursor-pointer transition hover:bg-white/[0.05]"
                    >
                      <td className="px-5 py-4">
                        <PlateThumbnail src={event.crop_image} alt={event.plate} size="sm" />
                      </td>
                      <td className="px-5 py-4">
                        <div className="font-mono text-sm font-bold text-white">{event.id}</div>
                        <div className="mt-0.5 text-xs font-medium text-slate-300">{event.time}</div>
                      </td>
                      <td className="px-5 py-4">
                        <SriLankanPlate plate={event.plate} size="sm" />
                      </td>
                      <td className="px-5 py-4">
                        <div className="text-sm font-bold text-white">{event.camera}</div>
                        <div className="mt-0.5 font-mono text-xs text-slate-300">{event.device}</div>
                      </td>
                      <td className="px-5 py-4 font-mono text-sm font-bold text-cyan-300">
                        {event.confidence !== undefined
                          ? `${event.confidence.toFixed(1)}%`
                          : 'N/A'}
                      </td>
                      <td className="px-5 py-4">
                        <StatusPill tone={event.direction === 'ENTRY' ? 'green' : event.direction === 'EXIT' ? 'cyan' : 'amber'}>
                          {event.direction}
                        </StatusPill>
                      </td>
                      <td className="px-5 py-4">
                        <StatusPill tone={event.registration === 'Registered' ? 'green' : 'red'}>
                          {event.registration}
                        </StatusPill>
                      </td>
                      <td className="px-5 py-4">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            setInspectedEvent(event)
                          }}
                          className="rounded-xl border border-white/20 bg-white/5 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-white/15"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {filteredEvents.length === 0 && (
                <div className="p-12 text-center text-base font-medium text-slate-400">No vehicle events match your search.</div>
              )}
            </div>
          </section>
        )}

        {/* ==================== SECURITY ALERTS PAGE ==================== */}
        {activePage === 'Security Alerts' && (
          <section className="overflow-hidden rounded-2xl border border-white/15 bg-[#080E1C]">
            <div className="flex flex-col gap-4 border-b border-white/15 p-6 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-lg font-extrabold text-white">Security Alert Triage Queue</h2>
                <p className="mt-1 text-sm text-slate-300">Review unauthorized plates or approve valid campus vehicles.</p>
              </div>
              <div className="flex flex-wrap gap-3">
                <input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search alerts..."
                  className="rounded-xl border border-white/20 bg-slate-950 px-4 py-2.5 text-sm text-white outline-none focus:border-cyan-400"
                />
                <select
                  value={alertFilter}
                  onChange={(e) => setAlertFilter(e.target.value)}
                  className="rounded-xl border border-white/20 bg-slate-950 px-4 py-2.5 text-sm font-bold text-white outline-none"
                >
                  <option>All alerts</option>
                  <option>Open</option>
                  <option>Acknowledged</option>
                  <option>Resolved</option>
                </select>
              </div>
            </div>
            <div className="divide-y divide-white/10">
              {filteredAlerts.map((alert) => {
                const nowAuthorized = whitelistSet.has(normalizePlate(alert.plate))
                return (
                  <div key={alert.id} className="flex flex-col gap-4 p-6 sm:flex-row sm:items-center">
                    <span
                      className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border ${
                        nowAuthorized
                          ? 'border-emerald-400/40 bg-emerald-400/15 text-emerald-300'
                          : 'border-rose-400/40 bg-rose-500/20 text-rose-300'
                      }`}
                    >
                      {nowAuthorized ? <ShieldCheck size={24} /> : <AlertTriangle size={24} />}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-3">
                        <SriLankanPlate plate={alert.plate} size="sm" />
                        <h3 className="text-base font-bold text-white">{alert.title}</h3>
                        <StatusPill tone={nowAuthorized ? 'green' : 'red'}>
                          {nowAuthorized ? 'Now Authorized' : `${alert.severity} Priority`}
                        </StatusPill>
                      </div>
                      <p className="mt-2 text-sm text-slate-300">{alert.description}</p>
                      <p className="mt-1 font-mono text-xs text-slate-400">
                        {alert.id} · {alert.time} · Status: {alert.status}
                      </p>
                    </div>
                    <div className="flex items-center gap-2.5">
                      {!nowAuthorized && (
                        <button
                          onClick={() => addPlateToWhitelist(alert.plate, 'Approved via Alert Triage', 'Gate Pass')}
                          className="inline-flex items-center gap-2 rounded-xl border border-emerald-400/40 bg-emerald-500/20 px-4 py-2.5 text-xs font-extrabold text-emerald-200 hover:bg-emerald-500/30"
                        >
                          <Check size={16} /> Whitelist
                        </button>
                      )}
                      <button
                        onClick={() => setSelectedAlert(alert)}
                        className="inline-flex items-center gap-2 rounded-xl border border-white/20 bg-white/10 px-4 py-2.5 text-xs font-extrabold text-white hover:bg-white/20"
                      >
                        <Eye size={16} /> Review
                      </button>
                    </div>
                  </div>
                )
              })}
              {filteredAlerts.length === 0 && (
                <div className="p-12 text-center text-base font-medium text-slate-400">No security alerts match your filters.</div>
              )}
            </div>
          </section>
        )}

        {/* ==================== VEHICLE HISTORY PAGE ==================== */}
        {activePage === 'Vehicle History' && (
          <section className="rounded-2xl border border-white/15 bg-[#080E1C] p-6">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div>
                <h2 className="text-lg font-extrabold text-white">License Plate Audit &amp; History</h2>
                <p className="mt-1 text-sm text-slate-300">Search any vehicle number plate to inspect entry/exit logs.</p>
              </div>
              <div className="relative w-full sm:w-96">
                <Search size={18} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
                <input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Enter plate (e.g. CAF 3688)..."
                  className="w-full rounded-xl border border-white/20 bg-slate-950 py-3 pl-11 pr-4 text-sm text-white outline-none focus:border-cyan-400"
                />
              </div>
            </div>
            {filteredEvents.length === 0 ? (
              <div className="mt-6 rounded-2xl border border-white/10 bg-slate-950/60 p-12 text-center text-base font-medium text-slate-400">
                No matching license plate history found.
              </div>
            ) : (
              <div className="mt-6 grid gap-4 md:grid-cols-2">
                {filteredEvents.map((event) => (
                  <div
                    key={event.id}
                    onClick={() => setInspectedEvent(event)}
                    className="flex cursor-pointer items-center justify-between gap-4 rounded-2xl border border-white/15 bg-slate-950/70 p-4 transition hover:border-cyan-400/50"
                  >
                    <div className="flex items-center gap-4">
                      <PlateThumbnail src={event.crop_image} alt={event.plate} />
                      <div>
                        <SriLankanPlate plate={event.plate} size="md" />
                        <div className="mt-2 font-mono text-xs font-semibold text-slate-300">
                          {event.id} · {event.time} · {event.camera}
                        </div>
                      </div>
                    </div>
                    <div className="flex flex-col items-end gap-2">
                      <StatusPill tone={event.direction === 'ENTRY' ? 'green' : event.direction === 'EXIT' ? 'cyan' : 'amber'}>
                        {event.direction}
                      </StatusPill>
                      <StatusPill tone={event.registration === 'Registered' ? 'green' : 'red'}>
                        {event.registration}
                      </StatusPill>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* ==================== ANALYTICS PAGE ==================== */}
        {activePage === 'Analytics' && (
          <div className="grid gap-6 xl:grid-cols-3">
            <section className="rounded-2xl border border-white/15 bg-[#080E1C] p-6">
              <h3 className="text-base font-extrabold text-white">Directional Gate Traffic</h3>
              <p className="mt-1 text-xs text-slate-300">Real-time ENTRY vs EXIT ratio</p>
              {(() => {
                const total = Math.max(metrics.entries + metrics.exits, 1)
                const entryPct = Math.round((metrics.entries / total) * 100)
                const exitPct = 100 - entryPct
                const circumference = 2 * Math.PI * 52
                const entryDash = (entryPct / 100) * circumference

                return (
                  <div className="mt-6 flex flex-col items-center">
                    <div className="relative flex h-40 w-40 items-center justify-center">
                      <svg className="h-full w-full -rotate-90" viewBox="0 0 120 120">
                        <circle cx="60" cy="60" r="52" fill="none" stroke="rgba(56,189,248,0.25)" strokeWidth="13" />
                        <circle
                          cx="60"
                          cy="60"
                          r="52"
                          fill="none"
                          stroke="#34d399"
                          strokeWidth="13"
                          strokeDasharray={`${entryDash} ${circumference}`}
                          strokeLinecap="round"
                        />
                      </svg>
                      <div className="absolute text-center">
                        <div className="font-mono text-3xl font-black text-white">{events.length}</div>
                        <div className="text-xs font-bold uppercase text-slate-300">Total</div>
                      </div>
                    </div>

                    <div className="mt-6 grid w-full grid-cols-2 gap-3">
                      <div className="rounded-xl border border-emerald-400/30 bg-emerald-500/10 p-3.5">
                        <div className="text-xs font-bold text-emerald-200">Entries (IN)</div>
                        <div className="mt-1 font-mono text-2xl font-black text-white">
                          {metrics.entries} <span className="text-sm font-normal">({entryPct}%)</span>
                        </div>
                      </div>
                      <div className="rounded-xl border border-sky-400/30 bg-sky-500/10 p-3.5">
                        <div className="text-xs font-bold text-sky-200">Exits (OUT)</div>
                        <div className="mt-1 font-mono text-2xl font-black text-white">
                          {metrics.exits} <span className="text-sm font-normal">({exitPct}%)</span>
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })()}
            </section>

            <section className="rounded-2xl border border-white/15 bg-[#080E1C] p-6">
              <h3 className="text-base font-extrabold text-white">OCR Confidence Breakdown</h3>
              <p className="mt-1 text-xs text-slate-300">
                Recognition confidence data from {events.filter((e) => e.confidence !== undefined).length} captures
              </p>
              <div className="mt-7 space-y-6">
                {[
                  {
                    label: 'High Precision (80%+)',
                    count: events.filter((e) => e.confidence !== undefined && e.confidence >= 80).length,
                    color: 'bg-emerald-400',
                  },
                  {
                    label: 'Standard Precision (50–79.9%)',
                    count: events.filter((e) => e.confidence !== undefined && e.confidence >= 50 && e.confidence < 80).length,
                    color: 'bg-cyan-400',
                  },
                  {
                    label: 'Steep Angle / Motion Blur (<50%)',
                    count: events.filter((e) => e.confidence !== undefined && e.confidence < 50).length,
                    color: 'bg-amber-400',
                  },
                ].map((item) => (
                  <div key={item.label}>
                    <div className="mb-2 flex items-center justify-between text-sm font-bold">
                      <span className="text-white">{item.label}</span>
                      <span className="font-mono text-cyan-300">{item.count}</span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${item.color}`}
                        style={{ width: events.length > 0 ? `${(item.count / events.length) * 100}%` : '0%' }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-2xl border border-white/15 bg-[#080E1C] p-6">
              <h3 className="text-base font-extrabold text-white">Most Frequent Plates</h3>
              <p className="mt-1 text-xs text-slate-300">Top recurring vehicles in current session</p>
              <div className="mt-5 space-y-3">
                {(() => {
                  const counts = new Map<string, number>()
                  events.forEach((e) => counts.set(e.plate, (counts.get(e.plate) || 0) + 1))
                  const top = Array.from(counts.entries())
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 5)
                  if (top.length === 0) {
                    return <div className="py-10 text-center text-sm text-slate-400">Waiting for detections...</div>
                  }
                  return top.map(([plate, count]) => (
                    <div
                      key={plate}
                      className="flex items-center justify-between rounded-xl border border-white/10 bg-slate-950/70 px-4 py-3"
                    >
                      <SriLankanPlate plate={plate} size="sm" />
                      <span className="rounded-lg bg-cyan-400/20 px-3 py-1 font-mono text-sm font-black text-cyan-300">
                        {count}x
                      </span>
                    </div>
                  ))
                })()}
              </div>
            </section>
          </div>
        )}

        {/* ==================== WHITELIST / SETTINGS PAGE ==================== */}
        {activePage === 'Settings' && (
          <div className="grid gap-6 lg:grid-cols-[420px_1fr]">
            <section className="rounded-2xl border border-white/15 bg-[#080E1C] p-6">
              <div className="flex items-center gap-3">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-400/40 bg-emerald-400/15 text-emerald-300">
                  <SlidersHorizontal size={20} />
                </span>
                <div>
                  <h2 className="text-base font-extrabold text-white">Authorize Campus Vehicle</h2>
                  <p className="text-xs text-slate-300">Add plate number to instant gate whitelist</p>
                </div>
              </div>

              <form
                className="mt-6 space-y-4"
                onSubmit={(e) => {
                  e.preventDefault()
                  if (!newPlateInput.trim()) return
                  addPlateToWhitelist(newPlateInput, newOwnerInput, newRoleInput)
                  setNewPlateInput('')
                  setNewOwnerInput('')
                }}
              >
                <div>
                  <label className="block text-xs font-extrabold uppercase tracking-wider text-slate-300">
                    License Plate Number
                  </label>
                  <input
                    value={newPlateInput}
                    onChange={(e) => setNewPlateInput(e.target.value.toUpperCase())}
                    placeholder="e.g. CAF 3688"
                    className="mt-2 w-full rounded-xl border border-white/20 bg-slate-950 px-4 py-3 font-mono text-base font-bold text-white outline-none focus:border-cyan-400"
                  />
                </div>
                <div>
                  <label className="block text-xs font-extrabold uppercase tracking-wider text-slate-300">
                    Owner / Department
                  </label>
                  <input
                    value={newOwnerInput}
                    onChange={(e) => setNewOwnerInput(e.target.value)}
                    placeholder="e.g. Dr. Perera — Robotics Lab"
                    className="mt-2 w-full rounded-xl border border-white/20 bg-slate-950 px-4 py-3 text-sm text-white outline-none focus:border-cyan-400"
                  />
                </div>
                <div>
                  <label className="block text-xs font-extrabold uppercase tracking-wider text-slate-300">
                    Pass Category
                  </label>
                  <select
                    value={newRoleInput}
                    onChange={(e) => setNewRoleInput(e.target.value)}
                    className="mt-2 w-full rounded-xl border border-white/20 bg-slate-950 px-4 py-3 text-sm font-bold text-white outline-none focus:border-cyan-400"
                  >
                    <option>Faculty Staff</option>
                    <option>Student Pass</option>
                    <option>Administration</option>
                    <option>Official Fleet</option>
                  </select>
                </div>
                <button
                  type="submit"
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-emerald-400 py-3.5 text-sm font-black text-slate-950 shadow-[0_0_24px_rgba(34,211,238,0.4)] transition hover:opacity-95"
                >
                  <Plus size={18} /> Add to Authorized Fleet
                </button>
              </form>
            </section>

            <section className="overflow-hidden rounded-2xl border border-white/15 bg-[#080E1C]">
              <div className="border-b border-white/15 px-6 py-4">
                <h2 className="text-base font-extrabold text-white">Authorized Fleet Directory ({whitelist.length})</h2>
                <p className="text-xs text-slate-300">Registered plates automatically unlock and clear alerts.</p>
              </div>
              <div className="divide-y divide-white/10">
                {whitelist.map((item) => (
                  <div key={item.plate} className="flex flex-wrap items-center justify-between gap-4 px-6 py-4">
                    <div className="flex items-center gap-4">
                      <SriLankanPlate plate={item.plate} size="md" />
                      <div>
                        <div className="text-sm font-bold text-white">{item.owner}</div>
                        <div className="mt-0.5 text-xs font-medium text-slate-300">
                          {item.role} · Added {item.addedAt}
                        </div>
                      </div>
                    </div>
                    <button
                      onClick={() => removePlateFromWhitelist(item.plate)}
                      className="inline-flex items-center gap-2 rounded-xl border border-rose-400/35 bg-rose-500/15 px-3.5 py-2 text-xs font-extrabold text-rose-200 hover:bg-rose-500/25"
                    >
                      <Trash2 size={15} /> Remove
                    </button>
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        <footer className="flex flex-col justify-between gap-2 border-t border-white/10 pt-4 text-xs font-medium text-slate-400 sm:flex-row">
          <span>SmartVehicle Vision Pro · Connected to {API_BASE}</span>
          <span className="flex items-center gap-2 font-mono text-emerald-300">
            <Wifi size={14} /> Real-Time Edge Telemetry Active
          </span>
        </footer>
      </main>

      {/* ==================== VEHICLE INSPECTION MODAL ==================== */}
      {inspectedEvent && (
        <div
          className="fixed inset-0 z-[75] flex items-center justify-center bg-black/80 p-4 backdrop-blur-md"
          onClick={() => setInspectedEvent(null)}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="w-full max-w-lg overflow-hidden rounded-2xl border border-white/20 bg-[#090F1E] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-white/15 bg-slate-950 px-6 py-4">
              <div className="flex items-center gap-2.5">
                <CarFront size={20} className="text-cyan-400" />
                <h3 className="text-base font-extrabold text-white">Capture Inspection · {inspectedEvent.id}</h3>
              </div>
              <button onClick={() => setInspectedEvent(null)} className="text-slate-300 hover:text-white">
                <X size={20} />
              </button>
            </div>

            <div className="space-y-5 p-6">
              <div className="flex flex-col items-center justify-center gap-4 rounded-2xl border border-white/15 bg-black/70 p-6">
                <PlateThumbnail src={inspectedEvent.crop_image} alt={inspectedEvent.plate} size="lg" />
                <SriLankanPlate plate={inspectedEvent.plate} size="lg" />
              </div>

              <div className="grid grid-cols-2 gap-3 text-sm">
                <div className="rounded-xl border border-white/10 bg-slate-900 p-3.5">
                  <span className="text-xs font-bold text-slate-400">Direction</span>
                  <div className="mt-1 font-extrabold text-white">{inspectedEvent.direction}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-slate-900 p-3.5">
                  <span className="text-xs font-bold text-slate-400">Capture Time</span>
                  <div className="mt-1 font-mono font-extrabold text-white">{inspectedEvent.time}</div>
                </div>
                <div className="rounded-xl border border-white/10 bg-slate-900 p-3.5">
                  <span className="text-xs font-bold text-slate-400">Camera / Edge</span>
                  <div className="mt-1 font-mono font-extrabold text-white">
                    {inspectedEvent.camera} ({inspectedEvent.device})
                  </div>
                </div>
                <div className="rounded-xl border border-white/10 bg-slate-900 p-3.5">
                  <span className="text-xs font-bold text-slate-400">OCR Confidence</span>
                  <div className="mt-1 font-mono font-extrabold text-cyan-300">
                    {inspectedEvent.confidence !== undefined
                      ? `${inspectedEvent.confidence.toFixed(1)}%`
                      : 'Not available'}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/15 pt-4">
                <StatusPill tone={inspectedEvent.registration === 'Registered' ? 'green' : 'red'}>
                  {inspectedEvent.registration}
                </StatusPill>
                <div className="flex gap-2.5">
                  {inspectedEvent.registration !== 'Registered' && (
                    <button
                      onClick={() => {
                        addPlateToWhitelist(inspectedEvent.plate, 'Authorized via Inspection', 'Campus Pass')
                        setInspectedEvent(null)
                      }}
                      className="inline-flex items-center gap-2 rounded-xl bg-emerald-400 px-4 py-2.5 text-xs font-black text-slate-950 hover:bg-emerald-300"
                    >
                      <Check size={16} /> Authorize Plate
                    </button>
                  )}
                  <button
                    onClick={() => setInspectedEvent(null)}
                    className="rounded-xl border border-white/20 px-4 py-2.5 text-xs font-bold text-white hover:bg-white/10"
                  >
                    Close
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== ALERT REVIEW MODAL ==================== */}
      {selectedAlert && (
        <div
          className="fixed inset-0 z-[75] flex items-center justify-center bg-black/80 p-4 backdrop-blur-md"
          onClick={() => setSelectedAlert(null)}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="w-full max-w-md rounded-2xl border border-white/20 bg-[#090F1E] p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between">
              <span className="flex h-12 w-12 items-center justify-center rounded-2xl border border-rose-400/40 bg-rose-500/20 text-rose-300">
                <ShieldAlert size={24} />
              </span>
              <button onClick={() => setSelectedAlert(null)} className="text-slate-400 hover:text-white">
                <X size={20} />
              </button>
            </div>
            <h3 className="mt-4 text-lg font-extrabold text-white">{selectedAlert.title}</h3>
            <div className="mt-3">
              <SriLankanPlate plate={selectedAlert.plate} size="md" />
            </div>
            <p className="mt-3 text-sm text-slate-300">{selectedAlert.description}</p>
            <div className="mt-4 space-y-2.5 rounded-xl border border-white/10 bg-slate-950 p-4 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Alert ID</span>
                <span className="font-mono font-bold text-white">{selectedAlert.id}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Reported Time</span>
                <span className="font-mono font-bold text-white">{selectedAlert.time}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Status</span>
                <span className="font-bold text-amber-300">{selectedAlert.status}</span>
              </div>
            </div>
            <div className="mt-6 flex flex-wrap justify-end gap-2.5">
              <button
                onClick={() => updateAlert(selectedAlert.id, 'Resolved')}
                className="inline-flex items-center gap-2 rounded-xl border border-white/20 px-4 py-2.5 text-xs font-extrabold text-white hover:bg-white/10"
              >
                <CheckCircle2 size={16} /> Resolve
              </button>
              <button
                onClick={() => updateAlert(selectedAlert.id, 'Acknowledged')}
                className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-xs font-black text-slate-950 hover:bg-cyan-300"
              >
                <Check size={16} /> Acknowledge
              </button>
            </div>
          </div>
        </div>
      )}

      {/* TOAST NOTIFICATION */}
      {toast && (
        <div
          role="status"
          className="fixed bottom-6 right-6 z-[85] flex max-w-md items-center gap-3 rounded-2xl border border-cyan-400/40 bg-[#091020] px-5 py-3.5 text-sm font-bold text-white shadow-[0_12px_35px_rgba(0,0,0,0.7)]"
        >
          <CheckCircle2 size={20} className="shrink-0 text-emerald-400" />
          <span>{toast}</span>
          <button onClick={() => setToast('')} className="ml-2 text-slate-400 hover:text-white">
            <X size={16} />
          </button>
        </div>
      )}
    </div>
  )
}