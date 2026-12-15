import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownLeft,
  ArrowUpRight,
  Bell,
  Building2,
  Camera,
  CarFront,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Cpu,
  Download,
  Eye,
  Gauge,
  LayoutDashboard,
  Lock,
  LogIn,
  LogOut,
  Maximize2,
  Minimize2,
  Plus,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Unlock,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'

import { APP_CONFIG } from './config'
import Login from './components/Login'
import {
  getCurrentUser,
  getToken,
  clearToken,
  getVehicleEvents,
  getVehicleHistory,
  getSecurityAlerts,
  getDashboardStats,
  getOccupancy,
  getVehicles,
  getPendingVehicles,
  registerVehicle,
  updateVehicleApproval,
  updateSecurityAlert,
} from './services/api'

// ============================================================================
// CENTRALIZED CONFIGURATION (Single Source of Truth: src/config.ts)
// ============================================================================
const DEFAULT_API_BASE = APP_CONFIG.apiBaseUrl
const DEFAULT_EDGE_BASE = APP_CONFIG.edgeBaseUrl
const EDGE_VIDEO_URL = APP_CONFIG.edgeVideoUrl
const POLL_INTERVAL_MS = APP_CONFIG.pollIntervalMs
const INSTITUTION_NAME = APP_CONFIG.institutionName
const INSTITUTION_NAME_SI = APP_CONFIG.institutionNameLocal
const INSTITUTION_UNIT = APP_CONFIG.institutionUnit
const MODEL_STACK_LABEL = APP_CONFIG.modelStackLabel
const CAMERA_GATES = APP_CONFIG.cameraGates
const DEFAULT_CAMERA_ID = CAMERA_GATES[0]?.id || 'CAM-01'

const EDGE_URL_STORAGE_KEY = 'uoc_edge_stream_url_v3'

type Direction = 'ENTRY' | 'EXIT' | 'UNKNOWN'
type AlertStatus = 'Open' | 'Acknowledged' | 'Resolved'
type PageId =
  | 'Overview'
  | 'Vehicle Events'
  | 'Security Alerts'
  | 'Vehicle History'
  | 'Analytics'
  | 'Settings'

type VehicleEvent = {
  id: string
  plate: string
  time: string
  shortTime: string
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

type BackendVehicle = {
  id: number
  registration_number: string
  vehicle_type: string
  approval_status: 'pending' | 'approved' | 'rejected'
}

type OccupancyVehicle = {
  vehicle_id: number | null
  registration_number: string
  vehicle_type: string
  approval_status: string
  authorized: boolean
  last_event: string
  last_event_time: string
}

type OccupancyResponse = {
  vehicles_inside: number
  authorized_vehicles_inside: number
  unauthorized_vehicles_inside: number
  vehicles: OccupancyVehicle[]
}

type EdgeTelemetry = {
  video_fps: number
  ai_fps: number
  ocr_ms: number
  ocr_queue: number
  source_name: string
  device: string
  status: string
  zone_mode: string
}

type WsStatus = 'connecting' | 'connected' | 'disconnected'

type BoolLookup = Record<string, boolean>
type StringLookup = Record<string, string>
type NumberLookup = Record<string, number>
type EventLookup = Record<string, VehicleEvent>
type NavButtonLookup = Record<string, HTMLButtonElement | null>

const navigation: { label: PageId; shortLabel: string; icon: typeof LayoutDashboard }[] = [
  { label: 'Overview', shortLabel: 'Gate Console', icon: LayoutDashboard },
  { label: 'Vehicle Events', shortLabel: 'Event Ledger', icon: CarFront },
  { label: 'Security Alerts', shortLabel: 'Alerts', icon: ShieldAlert },
  { label: 'Vehicle History', shortLabel: 'Plate Audit', icon: Clock3 },
  { label: 'Analytics', shortLabel: 'Analytics', icon: Activity },
  { label: 'Settings', shortLabel: 'Fleet & Config', icon: Settings },
]

let sharedAudioCtx: AudioContext | null = null

function normalizePlate(plate: string): string {
  return plate.replace(/[\s-]/g, '').toUpperCase()
}

function parseEdgeDirection(raw: unknown): Direction {
  const d = String(raw ?? '').toUpperCase()
  if (d.includes('IN') || d.includes('ENTRY')) return 'ENTRY'
  if (d.includes('OUT') || d.includes('EXIT')) return 'EXIT'
  return 'UNKNOWN'
}

function formatEdgeTimes(rawTs: unknown): { time: string; shortTime: string } {
  const str = String(rawTs ?? '').trim()
  if (str) {
    const parsed = new Date(str)
    if (!Number.isNaN(parsed.getTime())) {
      const time = parsed.toLocaleString('en-GB', {
        timeZone: 'Asia/Colombo',
        day: '2-digit',
        month: '2-digit',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      })
      const shortTime = parsed.toLocaleTimeString('en-GB', {
        timeZone: 'Asia/Colombo',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      })
      return { time, shortTime }
    }
    return {
      time: str,
      shortTime: str.length >= 8 ? str.slice(-8) : str,
    }
  }
  const nowShort = new Date().toLocaleTimeString('en-GB', {
    timeZone: 'Asia/Colombo',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
  return { time: nowShort, shortTime: nowShort }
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
    if (!sharedAudioCtx) sharedAudioCtx = new AudioCtx()
    if (sharedAudioCtx.state === 'suspended') sharedAudioCtx.resume().catch(() => {})
    const ctx = sharedAudioCtx
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'triangle'
    osc.frequency.setValueAtTime(784, ctx.currentTime)
    osc.frequency.exponentialRampToValueAtTime(523.25, ctx.currentTime + 0.2)
    gain.gain.setValueAtTime(0.08, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.24)
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + 0.25)
  } catch {
    // ignore autoplay restriction
  }
}

/** Crisp Light Soft-Surface Status Pill (White + Soft Gray + Charcoal + Electric Lime) */
function StatusPill({
  children,
  tone = 'gray',
  pulse = false,
}: {
  children: React.ReactNode
  tone?: 'lime' | 'solid-lime' | 'gray' | 'dark'
  pulse?: boolean
}) {
  const styles = {
    lime: 'bg-[#ECFCCB] text-[#365314] border-[#A3E635] shadow-sm',
    'solid-lime':
      'bg-[#A3E635] text-[#14171D] border-[#84CC16] shadow-[0_4px_14px_rgba(132,204,22,0.35)]',
    gray: 'bg-[#F1F5F9] text-[#334155] border-[#CBD5E1]',
    dark: 'bg-[#171A21] text-[#F8FAFC] border-[#334155] shadow-sm',
  }
  const dotColors = {
    lime: 'bg-[#65A30D]',
    'solid-lime': 'bg-[#14171D]',
    gray: 'bg-[#64748B]',
    dark: 'bg-[#A3E635]',
  }

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm font-extrabold uppercase tracking-wider ${styles[tone]}`}
    >
      {pulse && (
        <span className="relative flex h-2.5 w-2.5">
          <span
            className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-80 ${dotColors[tone]}`}
          />
          <span className={`relative inline-flex h-2.5 w-2.5 rounded-full ${dotColors[tone]}`} />
        </span>
      )}
      {children}
    </span>
  )
}

/** High-Contrast Sculpted Sri Lankan License Plate */
function SriLankanPlate({ plate, size = 'md' }: { plate: string; size?: 'sm' | 'md' | 'lg' }) {
  const clean = (plate || 'UNKNOWN').toUpperCase()

  const sizing = {
    sm: 'px-3.5 py-1.5 text-base rounded-xl gap-2.5',
    md: 'px-4 py-2 text-xl rounded-xl gap-3',
    lg: 'px-5 py-3 text-3xl rounded-2xl gap-3.5',
  }[size]

  return (
    <div
      className={`inline-flex items-center border-2 border-[#14171D] bg-white font-mono font-black tracking-wider text-[#14171D] shadow-[0_6px_14px_rgba(15,23,42,0.14)] ${sizing}`}
    >
      <span className="flex flex-col items-center justify-center border-r-2 border-[#CBD5E1] pr-2.5 text-xs font-black leading-none text-[#1C2028]">
        <span>LK</span>
        <span className="mt-1 h-1.5 w-4 rounded-full bg-[#84CC16]" />
      </span>
      <span className="tracking-[0.06em]">{clean}</span>
    </div>
  )
}

function PlateThumbnail({
  src,
  alt,
  size = 'md',
  darkFrame = false,
}: {
  src?: string | null
  alt: string
  size?: 'sm' | 'md' | 'lg' | 'xl'
  darkFrame?: boolean
}) {
  const dims = {
    sm: 'h-14 w-32',
    md: 'h-20 w-44',
    lg: 'h-28 w-56',
    xl: 'h-44 w-88',
  }[size]

  if (!src) {
    return (
      <div
        className={`${
          darkFrame ? 'neu-inset-dark text-[#64748B]' : 'neu-inset text-[#94A3B8]'
        } flex ${dims} shrink-0 items-center justify-center rounded-2xl`}
      >
        <CarFront size={size === 'xl' ? 46 : 30} />
      </div>
    )
  }

  return (
    <div
      className={`group relative ${dims} shrink-0 overflow-hidden rounded-2xl border-2 ${
        darkFrame
          ? 'border-[#A3E635]/45 bg-[#0F1218]'
          : 'border-[#CBD5E1] bg-[#14171D] shadow-md'
      }`}
    >
      <img
        src={src}
        alt={alt}
        className="h-full w-full object-contain p-1.5 transition duration-300 group-hover:scale-105"
      />
    </div>
  )
}

/** 2026 Colorful Soft Surface KPI Card (Lime / Mint / White / Charcoal Rhythm) */
function MetricTile({
  label,
  value,
  sublabel,
  icon: Icon,
  variant,
  onClick,
}: {
  label: string
  value: string
  sublabel: string
  icon: typeof CarFront
  variant: 'lime' | 'mint' | 'white' | 'dark'
  onClick?: () => void
}) {
  const styles = {
    lime: {
      card: 'neu-card-lime neu-card-lime-hover',
      label: 'text-[#1A2E05]/80',
      value: 'text-[#14171D]',
      sub: 'text-[#1A2E05]/85',
      iconWrap: 'bg-[#14171D] text-[#A3E635] shadow-md',
    },
    mint: {
      card: 'neu-card-mint neu-card-hover',
      label: 'text-[#3F6212]',
      value: 'text-[#14171D]',
      sub: 'text-[#4D7C0F]',
      iconWrap: 'bg-[#A3E635] text-[#14171D] shadow-md',
    },
    white: {
      card: 'neu-card neu-card-hover',
      label: 'text-[#64748B]',
      value: 'text-[#14171D]',
      sub: 'text-[#64748B]',
      iconWrap: 'neu-icon-well text-[#14171D]',
    },
    dark: {
      card: 'neu-card-dark neu-card-dark-hover',
      label: 'text-[#CBD5E1]',
      value: 'text-[#A3E635]',
      sub: 'text-[#94A3B8]',
      iconWrap: 'bg-[#A3E635]/15 border border-[#A3E635]/45 text-[#A3E635]',
    },
  }[variant]

  return (
    <div
      onClick={onClick}
      role={onClick ? 'button' : undefined}
      tabIndex={onClick ? 0 : undefined}
      onKeyDown={
        onClick
          ? (e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                onClick()
              }
            }
          : undefined
      }
      className={`${styles.card} uoc-fade-in flex items-center justify-between gap-4 rounded-3xl px-6 py-5 ${
        onClick ? 'cursor-pointer' : ''
      }`}
    >
      <div className="min-w-0">
        <p className={`text-sm font-extrabold uppercase tracking-[0.12em] sm:text-base ${styles.label}`}>
          {label}
        </p>
        <div className="mt-2 flex flex-wrap items-baseline gap-3">
          <span className={`font-mono text-5xl font-black tracking-tight ${styles.value}`}>
            {value}
          </span>
          <span className={`truncate text-sm font-bold sm:text-base ${styles.sub}`}>
            {sublabel}
          </span>
        </div>
      </div>
      <div
        className={`flex h-15 w-15 shrink-0 items-center justify-center rounded-2xl ${styles.iconWrap}`}
      >
        <Icon size={28} strokeWidth={2.3} />
      </div>
    </div>
  )
}

/** Spacious, High-Legibility Capture Row Card on Crisp White Surface */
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
      className="group flex w-full flex-wrap items-center gap-4 border-b border-[#E2E8F0] px-5 py-4.5 text-left transition duration-200 hover:bg-[#F4FCE3]/85 last:border-b-0 sm:flex-nowrap"
    >
      <PlateThumbnail src={event.crop_image} alt={event.plate} size="md" />

      <div className="min-w-0 flex-1 space-y-2.5">
        <SriLankanPlate plate={event.plate} size="md" />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-base font-semibold text-[#64748B]">
          <span className="inline-flex items-center gap-1.5 font-mono font-extrabold text-[#14171D]">
            <Clock3 size={16} className="text-[#65A30D]" />
            {event.shortTime}
          </span>
          <span className="text-[#CBD5E1]">|</span>
          <span className="truncate text-[#334155]">{event.camera}</span>
          {event.confidence !== undefined && (
            <>
              <span className="text-[#CBD5E1]">|</span>
              <span className="rounded-md bg-[#ECFCCB] px-2 py-0.5 font-mono text-sm font-black text-[#365314]">
                {event.confidence.toFixed(1)}% OCR
              </span>
            </>
          )}
        </div>
      </div>

      <div className="flex shrink-0 flex-col items-end gap-2.5">
        <StatusPill tone={isReg ? 'lime' : 'dark'}>
          {isReg ? 'Authorized' : 'Alert'}
        </StatusPill>
        <span className="inline-flex items-center gap-1 text-base font-extrabold text-[#4D7C0F] transition group-hover:translate-x-0.5 group-hover:text-[#14171D]">
          Inspect <ChevronRight size={18} />
        </span>
      </div>
    </button>
  )
}

// ============================================================================
// LIVE EDGE + BACKEND FEED HOOK (PLAIN-OBJECT LOOKUPS, ZERO NESTED GENERICS)
// ============================================================================
function useLiveVehicleFeed(
  soundEnabled: boolean,
  whitelistLookup: BoolLookup,
  enabled: boolean,
  edgeBaseUrl: string
) {
  const [events, setEvents] = useState<VehicleEvent[]>([])
  const [alerts, setAlerts] = useState<SecurityAlert[]>([])
  const [wsStatus, setWsStatus] = useState<WsStatus>('connecting')
  const [streamKey, setStreamKey] = useState(0)
  const [edgeTelemetry, setEdgeTelemetry] = useState<EdgeTelemetry | null>(null)

  const seenIdsRef = useRef<BoolLookup>({})
  const initializedRef = useRef(false)
  const soundRef = useRef(soundEnabled)
  const whitelistRef = useRef<BoolLookup>(whitelistLookup)
  const cropDictRef = useRef<StringLookup>({})
  const confDictRef = useRef<NumberLookup>({})
  const edgeEventsDictRef = useRef<EventLookup>({})
  const latestPlateRef = useRef<VehicleEvent | null>(null)
  const backendEventsRef = useRef<VehicleEvent[]>([])
  const deviceRef = useRef<string>('Edge AI Node')

  soundRef.current = soundEnabled
  whitelistRef.current = whitelistLookup

  const mergeAndPublishEvents = useCallback((backendList: VehicleEvent[]) => {
    const safeBackend = Array.isArray(backendList) ? backendList : []
    const existingIds: BoolLookup = {}
    const existingPlates: BoolLookup = {}

    for (const item of safeBackend) {
      existingIds[item.id] = true
      existingPlates[normalizePlate(item.plate)] = true
    }

    const merged: VehicleEvent[] = [...safeBackend]
    const edgeDict = edgeEventsDictRef.current || {}

    for (const [k, ev] of Object.entries(edgeDict)) {
      const normPlate = normalizePlate(ev.plate)
      if (!existingIds[k] && !existingPlates[normPlate]) {
        existingIds[k] = true
        merged.unshift(ev)
      }
    }

    if (latestPlateRef.current) {
      const lp = latestPlateRef.current
      if (!existingIds[lp.id] && !existingPlates[normalizePlate(lp.plate)]) {
        merged.unshift(lp)
      }
    }

    setEvents(merged.slice(0, 500))
  }, [])

  useEffect(() => {
    if (!enabled) {
      setWsStatus('disconnected')
      return
    }

    let cancelled = false
    const cleanEdgeBase = edgeBaseUrl.replace(/\/$/, '')

    async function pollEdgeState() {
      try {
        const res = await fetch(`${cleanEdgeBase}/api/state`, { cache: 'no-store' })
        if (!res.ok) throw new Error('Edge offline')
        const edgeData = await res.json()
        if (cancelled) return

        const dev = String(edgeData.pipeline?.device || deviceRef.current || 'Edge AI Node')
        if (edgeData.pipeline) {
          deviceRef.current = dev
          setEdgeTelemetry({
            video_fps: Number(edgeData.pipeline.video_fps || 0),
            ai_fps: Number(edgeData.pipeline.ai_fps || 0),
            ocr_ms: Number(edgeData.pipeline.ocr_ms || 0),
            ocr_queue: Number(edgeData.pipeline.ocr_queue || 0),
            source_name: String(edgeData.pipeline.source_name || ''),
            device: dev,
            status: String(edgeData.pipeline.status || 'ONLINE'),
            zone_mode: String(edgeData.zone?.mode || 'POLYGON'),
          })
        }

        if (Array.isArray(edgeData.recent_events)) {
          for (const item of edgeData.recent_events) {
            const rawPlate = String(item.plate_number || item.full_plate || '')
            const normMain = normalizePlate(rawPlate)
            const normFull = normalizePlate(String(item.full_plate || ''))
            if (item.crop_path) {
              const cropUrl = `${cleanEdgeBase}/crops/${item.crop_path}`
              if (normMain) cropDictRef.current[normMain] = cropUrl
              if (normFull) cropDictRef.current[normFull] = cropUrl
            }
            if (typeof item.ocr_conf === 'number') {
              if (normMain) confDictRef.current[normMain] = item.ocr_conf * 100
              if (normFull) confDictRef.current[normFull] = item.ocr_conf * 100
            }

            const pv = rawPlate.trim()
            if (pv && pv.toUpperCase() !== 'UNKNOWN') {
              const dir = parseEdgeDirection(item.direction ?? item.dir)
              const eid = String(
                item.id ||
                  (item.track_id
                    ? `edge-t${item.track_id}-${pv}`
                    : `edge-${pv}-${item.timestamp || ''}`)
              )
              const { time, shortTime } = formatEdgeTimes(item.timestamp)
              const isAuth = Boolean(item.authorized)
              edgeEventsDictRef.current[eid] = {
                id: eid,
                plate: pv,
                time,
                shortTime,
                camera: String(item.camera_id || item.camera || DEFAULT_CAMERA_ID),
                device: dev,
                confidence: typeof item.ocr_conf === 'number' ? item.ocr_conf * 100 : undefined,
                direction: dir,
                registration: isAuth ? 'Registered' : 'Not Registered',
                authorization: isAuth ? 'Authorized' : 'Unauthorized',
                crop_image: item.crop_path
                  ? `${cleanEdgeBase}/crops/${String(item.crop_path)}`
                  : cropDictRef.current[normalizePlate(pv)] ?? null,
              }
            }
          }
        }

        if (edgeData.latest_plate && typeof edgeData.latest_plate === 'object') {
          const lp = edgeData.latest_plate as Record<string, unknown>
          const lpPlate = String(lp.plate_number || lp.full_plate || '').trim()
          if (lpPlate && lpPlate.toUpperCase() !== 'UNKNOWN') {
            const dir = parseEdgeDirection(lp.direction ?? lp.dir)
            const { time, shortTime } = formatEdgeTimes(lp.timestamp)
            const isAuth = Boolean(lp.authorized)
            latestPlateRef.current = {
              id: `latest-${lpPlate}-${time}`,
              plate: lpPlate,
              time,
              shortTime,
              camera: String(lp.camera_id || lp.camera || DEFAULT_CAMERA_ID),
              device: dev,
              confidence: typeof lp.ocr_conf === 'number' ? lp.ocr_conf * 100 : undefined,
              direction: dir,
              registration: isAuth ? 'Registered' : 'Not Registered',
              authorization: isAuth ? 'Authorized' : 'Unauthorized',
              crop_image: lp.crop_path
                ? `${cleanEdgeBase}/crops/${String(lp.crop_path)}`
                : cropDictRef.current[normalizePlate(lpPlate)] ?? null,
            }
          }
        }

        setWsStatus((prev) => {
          if (prev !== 'connected') setStreamKey((k) => k + 1)
          return 'connected'
        })

        mergeAndPublishEvents(backendEventsRef.current)
      } catch {
        if (!cancelled) {
          setWsStatus('disconnected')
          setEdgeTelemetry(null)
        }
      }
    }

    async function pollBackendEvents() {
      try {
        const history = await getVehicleEvents()
        if (cancelled) return

        let hasNewUnauthorized = false
        const rawHistory = Array.isArray(history)
          ? history
          : history?.events ?? history?.items ?? []

        const mappedEvents: VehicleEvent[] = rawHistory.map(
          (log: {
            id: number
            registration_number: string
            direction: string
            camera_id: string
            authorized: boolean
            timestamp: string
            vehicle_id: number | null
          }) => {
            const idStr = String(log.id)
            const plateStr = String(log.registration_number || 'UNKNOWN')
            const norm = normalizePlate(plateStr)
            const isWhitelisted = Boolean(whitelistRef.current[norm])

            if (initializedRef.current && !seenIdsRef.current[idStr]) {
              if (!log.authorized && !isWhitelisted) {
                hasNewUnauthorized = true
              }
            }
            seenIdsRef.current[idStr] = true

            const parsedDate = log.timestamp ? new Date(log.timestamp) : new Date()
            const dt = !Number.isNaN(parsedDate.getTime()) ? parsedDate : new Date()

            return {
              id: idStr,
              plate: plateStr,
              time: dt.toLocaleString('en-GB', {
                timeZone: 'Asia/Colombo',
                day: '2-digit',
                month: '2-digit',
                year: 'numeric',
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit',
                hour12: false,
              }),
              shortTime: dt.toLocaleTimeString('en-GB', {
                timeZone: 'Asia/Colombo',
                hour: '2-digit',
                minute: '2-digit',
                second: '2-digit',
                hour12: false,
              }),
              camera: log.camera_id || DEFAULT_CAMERA_ID,
              device: deviceRef.current || 'Edge AI Node',
              confidence: confDictRef.current[norm],
              direction: parseEdgeDirection(log.direction),
              registration: log.authorized ? 'Registered' : 'Not Registered',
              authorization: log.authorized ? 'Authorized' : 'Unauthorized',
              crop_image: cropDictRef.current[norm] ?? null,
            }
          }
        )

        initializedRef.current = true
        if (hasNewUnauthorized && soundRef.current) playAlertChime()
        backendEventsRef.current = mappedEvents
        mergeAndPublishEvents(mappedEvents)
      } catch (err) {
        console.error('Failed to load database event history:', err)
      }
    }

    async function syncAll() {
      await pollEdgeState()
      await pollBackendEvents()
    }

    syncAll()
    const timer = window.setInterval(syncAll, Math.max(1500, POLL_INTERVAL_MS))

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [enabled, edgeBaseUrl, mergeAndPublishEvents])

  return {
    events,
    setAlerts,
    alerts,
    wsStatus,
    streamKey,
    edgeTelemetry,
    bumpStream: () => setStreamKey((k) => k + 1),
  }
}

export default function App() {
  const [currentUser, setCurrentUser] = useState<{ email: string; role: string } | null>(null)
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

  const [edgeBaseUrl, setEdgeBaseUrl] = useState<string>(() => {
    try {
      const saved = localStorage.getItem(EDGE_URL_STORAGE_KEY)
      return saved && (saved.startsWith('http') || saved.startsWith('/'))
        ? saved
        : DEFAULT_EDGE_BASE
    } catch {
      return DEFAULT_EDGE_BASE
    }
  })
  const [edgeUrlDraft, setEdgeUrlDraft] = useState(edgeBaseUrl)

  const [activePage, setActivePage] = useState<PageId>('Overview')
  const [search, setSearch] = useState('')
  const [directionFilter, setDirectionFilter] = useState('All directions')
  const [streamTab, setStreamTab] = useState<'SPLIT' | 'IN' | 'OUT' | 'ALL' | 'ALERTS'>('SPLIT')
  const [alertFilter, setAlertFilter] = useState('All alerts')
  const [selectedAlert, setSelectedAlert] = useState<SecurityAlert | null>(null)
  const [inspectedEvent, setInspectedEvent] = useState<VehicleEvent | null>(null)
  const [showOccupancyModal, setShowOccupancyModal] = useState(false)
  const [toast, setToast] = useState('')
  const [selectedCamera, setSelectedCamera] = useState(DEFAULT_CAMERA_ID)
  const [hudOverlay, setHudOverlay] = useState(true)
  const [feedFullscreen, setFeedFullscreen] = useState(false)
  const [videoError, setVideoError] = useState(false)
  const [videoLive, setVideoLive] = useState(false)
  const [soundEnabled, setSoundEnabled] = useState(true)
  const [gateState, setGateState] = useState<'AUTO' | 'ENTRY_OPEN' | 'EXIT_OPEN' | 'LOCKDOWN'>(
    'AUTO'
  )
  const [clock, setClock] = useState(() => new Date())
  const [backendStats, setBackendStats] = useState({
    vehicles_inside: 0,
    entries_today: 0,
    exits_today: 0,
  })

  // Connected Backend Fleet, Pending Approvals, Occupancy & Vehicle History State
  const [backendVehicles, setBackendVehicles] = useState<BackendVehicle[]>([])
  const [pendingVehicles, setPendingVehicles] = useState<BackendVehicle[]>([])
  const [occupancyData, setOccupancyData] = useState<OccupancyResponse | null>(null)
  const [vehicleActionBusy, setVehicleActionBusy] = useState(false)
  const [newPlateInput, setNewPlateInput] = useState('')
  const [newVehicleTypeInput, setNewVehicleTypeInput] = useState('car')

  const [dbHistory, setDbHistory] = useState<VehicleEvent[] | null>(null)
  const [dbHistoryPlate, setDbHistoryPlate] = useState('')
  const [dbHistoryLoading, setDbHistoryLoading] = useState(false)

  const toastTimerRef = useRef<number | null>(null)
  const navBtnRefs = useRef<NavButtonLookup>({})
  const [navPill, setNavPill] = useState({
    left: 0,
    top: 0,
    width: 0,
    height: 0,
    ready: false,
  })

  // Approved vehicles lookup synced from PostgreSQL /vehicles
  const whitelistLookup = useMemo(() => {
    const dict: BoolLookup = {}
    for (const v of backendVehicles) {
      if (v.approval_status === 'approved') {
        dict[normalizePlate(v.registration_number)] = true
      }
    }
    return dict
  }, [backendVehicles])

  const loadFleetData = useCallback(async () => {
    try {
      const [allRes, pendingRes] = await Promise.all([getVehicles(), getPendingVehicles()])
      setBackendVehicles(Array.isArray(allRes) ? allRes : [])
      setPendingVehicles(Array.isArray(pendingRes) ? pendingRes : [])
    } catch (error) {
      console.error('Failed to load backend vehicles:', error)
    }
  }, [])

  const loadStatsAndOccupancy = useCallback(async () => {
    try {
      const [statsRes, occRes] = await Promise.all([getDashboardStats(), getOccupancy()])
      setBackendStats({
        vehicles_inside: statsRes.vehicles_inside,
        entries_today: statsRes.entries_today,
        exits_today: statsRes.exits_today,
      })
      setOccupancyData(occRes)
    } catch (error) {
      console.error('Failed to load dashboard statistics / occupancy:', error)
    }
  }, [])

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      if (selectedAlert) setSelectedAlert(null)
      else if (inspectedEvent) setInspectedEvent(null)
      else if (showOccupancyModal) setShowOccupancyModal(false)
      else if (feedFullscreen) setFeedFullscreen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedAlert, inspectedEvent, showOccupancyModal, feedFullscreen])

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    }
  }, [])

  const {
    events: rawEvents,
    alerts,
    setAlerts,
    wsStatus,
    streamKey,
    edgeTelemetry,
    bumpStream,
  } = useLiveVehicleFeed(soundEnabled, whitelistLookup, currentUser !== null, edgeBaseUrl)

  useEffect(() => {
    if (!currentUser) return
    loadStatsAndOccupancy()
    const refreshTimer = window.setInterval(loadStatsAndOccupancy, 8000)
    return () => window.clearInterval(refreshTimer)
  }, [currentUser, loadStatsAndOccupancy])

  useEffect(() => {
    if (!currentUser) return
    loadFleetData()
    const refreshTimer = window.setInterval(loadFleetData, 10000)
    return () => window.clearInterval(refreshTimer)
  }, [currentUser, loadFleetData])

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

        const mappedAlerts: SecurityAlert[] = data.alerts.map(
          (alert: {
            id: number
            registration_number: string
            direction: string
            timestamp: string
            status: string
            message: string
          }) => ({
            id: String(alert.id),
            title: 'Unregistered vehicle detected at gate',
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
          })
        )

        setAlerts(mappedAlerts)
      } catch (error) {
        console.error('Failed to load security alerts:', error)
      }
    }

    loadSecurityAlerts()
    const refreshTimer = window.setInterval(loadSecurityAlerts, 4500)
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
      if (whitelistLookup[normalizePlate(ev.plate)]) {
        return {
          ...ev,
          registration: 'Registered' as const,
          authorization: 'Authorized' as const,
        }
      }
      return ev
    })
  }, [rawEvents, whitelistLookup])

  const metrics = useMemo(() => {
    const unresolved = alerts.filter((a) => a.status === 'Open').length
    return {
      entries: backendStats.entries_today,
      exits: backendStats.exits_today,
      inside: occupancyData?.vehicles_inside ?? backendStats.vehicles_inside,
      unresolved,
    }
  }, [backendStats, occupancyData, alerts])

  // Smooth 2D Spring Sliding Pill for the Top Navigation Bar
  useEffect(() => {
    if (authLoading || !currentUser) return
    const updatePill = () => {
      const btn = navBtnRefs.current[activePage]
      if (btn) {
        setNavPill({
          left: btn.offsetLeft,
          top: btn.offsetTop,
          width: btn.offsetWidth,
          height: btn.offsetHeight,
          ready: true,
        })
      }
    }
    const raf = window.requestAnimationFrame(updatePill)
    window.addEventListener('resize', updatePill)
    return () => {
      window.cancelAnimationFrame(raf)
      window.removeEventListener('resize', updatePill)
    }
  }, [activePage, metrics.unresolved, currentUser, authLoading])

  const showToast = useCallback((msg: string) => {
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    setToast(msg)
    toastTimerRef.current = window.setTimeout(() => setToast(''), 3400)
  }, [])

  function handleLogout() {
    clearToken()
    setCurrentUser(null)
  }

  function saveEdgeEndpoint(urlInput: string) {
    const cleaned = urlInput.trim().replace(/\/$/, '') || DEFAULT_EDGE_BASE
    setEdgeBaseUrl(cleaned)
    setEdgeUrlDraft(cleaned)
    setVideoError(false)
    bumpStream()
    try {
      localStorage.setItem(EDGE_URL_STORAGE_KEY, cleaned)
    } catch {
      // ignore
    }
    showToast(`Edge stream endpoint updated to ${cleaned}`)
  }

  // Register + Approve vehicle directly in PostgreSQL Backend
  async function addPlateToWhitelist(plate: string, vehicleType = 'car') {
    const formatted = plate.trim().toUpperCase()
    const cleanType = vehicleType.trim().toLowerCase() || 'car'
    if (!formatted) return

    setVehicleActionBusy(true)
    try {
      const existing = backendVehicles.find(
        (v) => normalizePlate(v.registration_number) === normalizePlate(formatted)
      )

      if (existing) {
        if (existing.approval_status === 'approved') {
          showToast(`${formatted} is already approved in Fleet Directory.`)
          return
        }
        if (existing.approval_status === 'pending') {
          await updateVehicleApproval(existing.id, 'approved')
          await Promise.all([loadFleetData(), loadStatsAndOccupancy()])
          showToast(`Approved pending vehicle ${formatted} in database.`)
          return
        }
        showToast(`${formatted} already exists with status "${existing.approval_status}".`)
        return
      }

      const created = await registerVehicle(formatted, cleanType)
      const createdId = created?.vehicle?.id
      if (createdId) {
        await updateVehicleApproval(createdId, 'approved')
      }
      await Promise.all([loadFleetData(), loadStatsAndOccupancy()])
      showToast(`Registered & authorized ${formatted} in PostgreSQL database.`)
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Failed to authorize vehicle.')
      await loadFleetData()
    } finally {
      setVehicleActionBusy(false)
    }
  }

  async function handleVehicleApproval(
    vehicleId: number,
    plate: string,
    status: 'approved' | 'rejected'
  ) {
    setVehicleActionBusy(true)
    try {
      await updateVehicleApproval(vehicleId, status)
      await Promise.all([loadFleetData(), loadStatsAndOccupancy()])
      showToast(`Vehicle ${plate} marked ${status} in database.`)
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Failed to update vehicle approval.')
    } finally {
      setVehicleActionBusy(false)
    }
  }

  async function handleDbHistorySearch(e?: React.FormEvent) {
    if (e) e.preventDefault()
    const query = search.trim().toUpperCase()
    if (!query) {
      setDbHistory(null)
      setDbHistoryPlate('')
      return
    }
    setDbHistoryLoading(true)
    try {
      const data = await getVehicleHistory(query)
      const rawList = Array.isArray(data?.history) ? data.history : []
      const mapped: VehicleEvent[] = rawList.map(
        (log: {
          id: number
          registration_number: string
          direction: string
          camera_id: string
          authorized: boolean
          timestamp: string
          vehicle_id: number | null
        }) => {
          const parsedDate = log.timestamp ? new Date(log.timestamp) : new Date()
          const dt = !Number.isNaN(parsedDate.getTime()) ? parsedDate : new Date()
          return {
            id: String(log.id),
            plate: String(log.registration_number || query),
            time: dt.toLocaleString('en-GB', {
              timeZone: 'Asia/Colombo',
              day: '2-digit',
              month: '2-digit',
              year: 'numeric',
              hour: '2-digit',
              minute: '2-digit',
              second: '2-digit',
              hour12: false,
            }),
            shortTime: dt.toLocaleTimeString('en-GB', {
              timeZone: 'Asia/Colombo',
              hour: '2-digit',
              minute: '2-digit',
              second: '2-digit',
              hour12: false,
            }),
            camera: log.camera_id || DEFAULT_CAMERA_ID,
            device: 'Database Archive',
            direction: parseEdgeDirection(log.direction),
            registration: log.authorized ? 'Registered' : 'Not Registered',
            authorization: log.authorized ? 'Authorized' : 'Unauthorized',
            crop_image: null,
          }
        }
      )
      setDbHistoryPlate(data?.registration_number || query)
      setDbHistory(mapped)
      showToast(
        `Loaded ${mapped.length} database history record(s) for ${data?.registration_number || query}.`
      )
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Failed to load vehicle history.')
    } finally {
      setDbHistoryLoading(false)
    }
  }

  const latestEvent = events[0] ?? null
  const inEvents = useMemo(() => events.filter((e) => e.direction === 'ENTRY'), [events])
  const outEvents = useMemo(() => events.filter((e) => e.direction === 'EXIT'), [events])
  const alertEvents = useMemo(
    () => events.filter((e) => e.registration === 'Not Registered'),
    [events]
  )

  const filteredEvents = useMemo(() => {
    const query = search.trim().toLowerCase()
    return events.filter((event) => {
      const matchesSearch =
        !query ||
        `${event.plate} ${event.id} ${event.camera} ${event.device}`.toLowerCase().includes(query)
      const matchesDirection =
        directionFilter === 'All directions' || event.direction === directionFilter
      return matchesSearch && matchesDirection
    })
  }, [events, search, directionFilter])

  const displayedHistoryEvents = dbHistory !== null ? dbHistory : filteredEvents

  const filteredAlerts = useMemo(() => {
    const query = search.trim().toLowerCase()
    return alerts.filter((alert) => {
      const matchesSearch =
        !query ||
        `${alert.title} ${alert.description} ${alert.plate} ${alert.id}`
          .toLowerCase()
          .includes(query)
      const matchesStatus = alertFilter === 'All alerts' || alert.status === alertFilter
      return matchesSearch && matchesStatus
    })
  }, [alerts, search, alertFilter])

  async function updateAlert(id: string, status: AlertStatus) {
    try {
      const backendStatus = status === 'Acknowledged' ? 'acknowledged' : 'resolved'
      await updateSecurityAlert(Number(id), backendStatus)
      setAlerts((current) =>
        current.map((alert) => (alert.id === id ? { ...alert, status } : alert))
      )
      setSelectedAlert(null)
      showToast(`Security alert #${id} marked ${status.toLowerCase()}.`)
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Failed to update alert.')
    }
  }

  function exportEvents() {
    const header =
      'Event ID,Plate,Time,Camera,Device,Direction,Registration Status,Authorization,Confidence'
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
    link.download = `anpr-ledger-${new Date().toISOString().slice(0, 10)}.csv`
    link.click()
    URL.revokeObjectURL(url)
    showToast(`Exported ${filteredEvents.length} records to CSV.`)
  }

  function triggerGateAction(
    mode: 'AUTO' | 'ENTRY_OPEN' | 'EXIT_OPEN' | 'LOCKDOWN',
    label: string
  ) {
    setGateState(mode)
    showToast(`Gate Controller: ${label}`)
  }

  const resolvedVideoSrc =
    edgeBaseUrl === DEFAULT_EDGE_BASE
      ? EDGE_VIDEO_URL
      : `${edgeBaseUrl.replace(/\/$/, '')}/video_feed`

  const isEdgeLive = wsStatus === 'connected' || (videoLive && !videoError)
  const liveTone = isEdgeLive ? 'solid-lime' : wsStatus === 'connecting' ? 'gray' : 'dark'
  const liveLabel = isEdgeLive ? 'EDGE LIVE' : wsStatus === 'connecting' ? 'SYNCING' : 'EDGE OFFLINE'

  if (authLoading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-5 bg-[#EBEFF4] text-[#14171D]">
        <div className="neu-card-lime neu-lime-breath flex h-20 w-20 items-center justify-center rounded-3xl text-[#14171D]">
          <ShieldCheck size={42} className="animate-pulse" />
        </div>
        <span className="font-mono text-lg font-black uppercase tracking-[0.2em] text-[#14171D]">
          Verifying {INSTITUTION_NAME} Session...
        </span>
      </div>
    )
  }

  if (!currentUser) {
    return <Login onLogin={(user) => setCurrentUser(user)} />
  }

  return (
    <div className="min-h-screen w-full bg-[#EBEFF4] text-[#14171D] selection:bg-[#A3E635] selection:text-[#14171D]">
      {/* ==================== 2026 CRISP WHITE + LIME + CHARCOAL HEADER ==================== */}
      <header className="sticky top-0 z-40 border-b border-white/80 bg-white/90 shadow-[0_10px_30px_rgba(148,163,184,0.22)] backdrop-blur-xl">
        {/* Vibrant Lime-Charcoal Top Rail */}
        <div className="h-1.5 w-full bg-gradient-to-r from-[#14171D] via-[#A3E635] to-[#14171D]" />

        <div className="w-full space-y-4 px-5 py-4 lg:px-7">
          {/* TIER 1: COMMANDING BILINGUAL INSTITUTION HEADER + LIVE CONTROLS */}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-4">
              <div className="neu-card-lime neu-lime-breath flex h-15 w-15 shrink-0 items-center justify-center rounded-2xl text-[#14171D] transition-transform duration-300 hover:scale-105">
                <ShieldCheck size={32} strokeWidth={2.4} />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-3">
                  <h1 className="text-2xl font-black tracking-tight text-[#14171D] sm:text-3xl lg:text-[2.1rem] lg:leading-tight">
                    {INSTITUTION_NAME}
                  </h1>
                  <span className="rounded-xl bg-[#14171D] px-3.5 py-1 text-sm font-extrabold tracking-wide text-[#A3E635] shadow-sm">
                    {INSTITUTION_NAME_SI}
                  </span>
                </div>
                <p className="mt-0.5 text-sm font-semibold text-[#64748B] sm:text-base">
                  {INSTITUTION_UNIT}
                </p>
              </div>
            </div>

            {/* Live Status & Controls */}
            <div className="flex flex-wrap items-center gap-3">
              <div className="neu-inset hidden items-center gap-2.5 rounded-2xl px-4 py-2.5 font-mono text-base font-black text-[#14171D] sm:flex">
                <Clock3 size={19} className="text-[#65A30D]" />
                {clock.toLocaleTimeString([], { hour12: false })}
              </div>

              <button
                onClick={() => {
                  setSoundEnabled((s) => {
                    const next = !s
                    showToast(next ? 'Alert audio enabled.' : 'Alert audio muted.')
                    return next
                  })
                }}
                title={soundEnabled ? 'Mute alert audio' : 'Enable alert audio'}
                className={`flex h-12 w-12 items-center justify-center rounded-2xl transition ${
                  soundEnabled
                    ? 'neu-btn-lime text-[#14171D]'
                    : 'neu-btn text-[#64748B]'
                }`}
              >
                {soundEnabled ? <Volume2 size={21} /> : <VolumeX size={21} />}
              </button>

              <button
                onClick={() => setActivePage('Security Alerts')}
                aria-label="Open Security Alerts"
                className="neu-btn relative flex h-12 w-12 items-center justify-center rounded-2xl text-[#14171D]"
              >
                <Bell size={21} />
                {metrics.unresolved > 0 && (
                  <span className="absolute -right-1.5 -top-1.5 flex h-6 min-w-6 items-center justify-center rounded-full bg-[#14171D] px-1.5 font-mono text-xs font-black text-[#A3E635] ring-2 ring-white">
                    {metrics.unresolved}
                  </span>
                )}
              </button>

              <StatusPill tone={liveTone} pulse={isEdgeLive}>
                {liveLabel}
              </StatusPill>

              <button
                onClick={handleLogout}
                title={`Signed in as ${currentUser.email}`}
                className="neu-btn-dark inline-flex items-center gap-2 rounded-2xl px-4 py-2.5 text-base font-extrabold"
              >
                <LogOut size={18} className="text-[#A3E635]" />
                <span className="hidden xl:inline">Sign Out</span>
              </button>
            </div>
          </div>

          {/* TIER 2: LARGE ANIMATED SPRING-PILL GATE CONSOLE NAVIGATION BAR */}
          <nav
            aria-label="Primary Gate Navigation"
            className="neu-nav-dock flex flex-wrap items-center gap-2 rounded-2xl p-2"
          >
            {navPill.ready && (
              <span
                aria-hidden="true"
                className="neu-nav-slider"
                style={{
                  transform: `translate3d(${navPill.left}px, ${navPill.top}px, 0)`,
                  width: `${navPill.width}px`,
                  height: `${navPill.height}px`,
                }}
              />
            )}

            {navigation.map(({ label, shortLabel, icon: Icon }) => {
              const active = activePage === label
              return (
                <button
                  key={label}
                  ref={(el) => {
                    navBtnRefs.current[label] = el
                  }}
                  onClick={() => {
                    setActivePage(label)
                    setSearch('')
                    setDbHistory(null)
                    setDbHistoryPlate('')
                  }}
                  className={`neu-nav-item flex flex-1 items-center justify-center gap-2.5 whitespace-nowrap rounded-2xl px-5 py-3 text-base font-extrabold sm:flex-initial lg:px-6 lg:text-[1.05rem] ${
                    active
                      ? `neu-nav-item-active text-white ${!navPill.ready ? 'bg-[#171A21]' : ''}`
                      : 'text-[#334155]'
                  }`}
                >
                  <Icon
                    size={21}
                    strokeWidth={active ? 2.5 : 2.1}
                    className={`neu-nav-icon ${active ? 'text-[#A3E635]' : 'text-[#65A30D]'}`}
                  />
                  <span>{shortLabel}</span>
                  {label === 'Security Alerts' && metrics.unresolved > 0 && (
                    <span
                      className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-black transition-colors ${
                        active
                          ? 'bg-[#A3E635] text-[#14171D]'
                          : 'bg-[#14171D] text-[#A3E635]'
                      }`}
                    >
                      {metrics.unresolved}
                    </span>
                  )}
                  {label === 'Settings' && pendingVehicles.length > 0 && (
                    <span
                      className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-black transition-colors ${
                        active
                          ? 'bg-[#A3E635] text-[#14171D]'
                          : 'bg-[#14171D] text-[#A3E635]'
                      }`}
                    >
                      {pendingVehicles.length}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>
        </div>
      </header>

      {/* ==================== 100% FULL-WIDTH WORKSPACE ==================== */}
      <main className="w-full space-y-5 px-5 py-5 lg:px-7">
        {/* ==================== OVERVIEW / GATE CONSOLE ==================== */}
        {activePage === 'Overview' && (
          <>
            {/* 4 VIBRANT COLOR-MIXED KPI TILES (LIME + MINT + WHITE + CHARCOAL) */}
            <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricTile
                label="Vehicles Inside"
                value={String(metrics.inside)}
                sublabel={
                  occupancyData
                    ? `${occupancyData.authorized_vehicles_inside} auth · ${occupancyData.unauthorized_vehicles_inside} unauth`
                    : 'Active on campus'
                }
                icon={Building2}
                variant="lime"
                onClick={() => setShowOccupancyModal(true)}
              />
              <MetricTile
                label="Entries Today"
                value={String(metrics.entries)}
                sublabel="Inbound crossings"
                icon={ArrowDownLeft}
                variant="mint"
              />
              <MetricTile
                label="Exits Today"
                value={String(metrics.exits)}
                sublabel="Outbound crossings"
                icon={ArrowUpRight}
                variant="white"
              />
              <MetricTile
                label="Open Alerts"
                value={String(metrics.unresolved)}
                sublabel="Unregistered plates"
                icon={ShieldAlert}
                variant="dark"
                onClick={() => setActivePage('Security Alerts')}
              />
            </section>

            {/* MAIN 2-COLUMN COMMAND GRID: GENEROUS WIDE RIGHT SIDEBAR (51.5% / 48.5%) */}
            <div className="grid items-start gap-5 xl:grid-cols-[1.06fr_1fr]">
              {/* LEFT: LIVE OPTICAL CCTV STAGE */}
              <section
                className={`neu-card uoc-fade-in overflow-hidden rounded-3xl ${
                  feedFullscreen ? 'fixed inset-4 z-50 flex flex-col' : ''
                }`}
              >
                {/* Camera Header Bar */}
                <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E8F0] bg-white px-6 py-5">
                  <div className="flex items-center gap-4">
                    <div className="flex h-13 w-13 shrink-0 items-center justify-center rounded-2xl bg-[#14171D] text-[#A3E635] shadow-md">
                      <Camera size={25} />
                    </div>
                    <div>
                      <h2 className="text-xl font-black tracking-tight text-[#14171D]">
                        Live Optical ANPR Gate Feed
                      </h2>
                      <p className="mt-0.5 text-sm font-semibold text-[#64748B] sm:text-base">
                        {edgeTelemetry
                          ? `${edgeTelemetry.device} · Zone: ${edgeTelemetry.zone_mode.toUpperCase()}`
                          : `${MODEL_STACK_LABEL} · Real-Time Gate Surveillance`}
                      </p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <select
                      value={selectedCamera}
                      onChange={(e) => setSelectedCamera(e.target.value)}
                      className="neu-inset rounded-2xl px-4 py-2.5 text-base font-bold text-[#14171D] outline-none focus:ring-2 focus:ring-[#A3E635]"
                    >
                      {CAMERA_GATES.map((gate) => (
                        <option key={gate.id} value={gate.id}>
                          {gate.id} · {gate.name}
                        </option>
                      ))}
                    </select>

                    <button
                      onClick={() => setHudOverlay((h) => !h)}
                      className={`${
                        hudOverlay ? 'neu-btn-lime' : 'neu-btn text-[#334155]'
                      } rounded-2xl px-4 py-2.5 text-base font-extrabold`}
                    >
                      HUD {hudOverlay ? 'ON' : 'OFF'}
                    </button>

                    <button
                      onClick={exportEvents}
                      className="neu-btn inline-flex items-center gap-2 rounded-2xl px-4 py-2.5 text-base font-extrabold text-[#14171D]"
                    >
                      <Download size={18} className="text-[#65A30D]" /> CSV
                    </button>

                    <button
                      onClick={() => setFeedFullscreen((f) => !f)}
                      title={feedFullscreen ? 'Exit fullscreen' : 'Fullscreen feed'}
                      className="neu-btn-dark flex h-11 w-11 items-center justify-center rounded-2xl"
                    >
                      {feedFullscreen ? (
                        <Minimize2 size={20} className="text-[#A3E635]" />
                      ) : (
                        <Maximize2 size={20} className="text-[#A3E635]" />
                      )}
                    </button>
                  </div>
                </div>

                {/* High-Contrast Charcoal Telemetry Bar */}
                <div className="flex flex-wrap items-center justify-between gap-3 bg-[#171A21] px-6 py-3 font-mono text-sm font-semibold text-[#CBD5E1] sm:text-base">
                  <div className="flex flex-wrap items-center gap-4">
                    <span className="inline-flex items-center gap-2 text-white">
                      <Cpu size={18} className="text-[#A3E635]" />
                      {edgeTelemetry ? edgeTelemetry.device : 'Edge Node Standby'}
                    </span>
                    <span className="inline-flex items-center gap-2">
                      <Gauge size={18} className="text-[#A3E635]" />
                      Video:{' '}
                      <strong className="text-white">
                        {edgeTelemetry ? `${edgeTelemetry.video_fps.toFixed(1)} FPS` : '--'}
                      </strong>
                      <span className="text-[#475569]">|</span>
                      AI:{' '}
                      <strong className="text-[#A3E635]">
                        {edgeTelemetry ? `${edgeTelemetry.ai_fps.toFixed(1)} FPS` : '--'}
                      </strong>
                    </span>
                    {edgeTelemetry && (
                      <span>
                        OCR:{' '}
                        <strong className="text-[#A3E635]">
                          {edgeTelemetry.ocr_ms.toFixed(0)}ms
                        </strong>
                      </span>
                    )}
                  </div>
                  <span className="text-sm text-[#94A3B8]">{resolvedVideoSrc}</span>
                </div>

                {/* VIDEO VIEWPORT */}
                <div
                  className={`relative flex w-full items-center justify-center bg-[#0F1218] ${
                    feedFullscreen ? 'flex-1' : 'aspect-video min-h-[480px] xl:min-h-[600px]'
                  }`}
                >
                  {!videoError ? (
                    <>
                      <img
                        key={resolvedVideoSrc + '-' + streamKey}
                        src={`${resolvedVideoSrc}?k=${streamKey}`}
                        alt={`${INSTITUTION_NAME} Live ANPR Feed`}
                        onLoad={() => setVideoLive(true)}
                        onError={() => {
                          setVideoLive(false)
                          setVideoError(true)
                        }}
                        className="h-full w-full object-contain"
                      />
                      {hudOverlay && (
                        <div className="pointer-events-none absolute left-5 top-5 flex items-center gap-3 rounded-2xl border border-[#A3E635]/50 bg-[#14171D]/88 px-4 py-2.5 font-mono text-base font-bold text-white shadow-xl backdrop-blur-md">
                          <span className="h-3 w-3 animate-pulse rounded-full bg-[#A3E635]" />
                          <span className="text-[#A3E635]">LIVE</span>
                          <span className="text-[#64748B]">·</span>
                          <span>{selectedCamera}</span>
                          <span className="text-[#64748B]">·</span>
                          <span className="text-[#E2E8F0]">
                            {clock.toLocaleTimeString([], { hour12: false })}
                          </span>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="flex flex-col items-center gap-5 p-10 text-center">
                      <div className="flex h-18 w-18 items-center justify-center rounded-3xl border border-[#A3E635]/40 bg-[#1C2028] text-[#A3E635] shadow-lg">
                        <WifiOff size={36} />
                      </div>
                      <p className="text-2xl font-black text-white">
                        {videoError ? 'Edge Video Stream Interrupted' : 'Waiting for Edge AI Server'}
                      </p>
                      <p className="max-w-lg text-base leading-relaxed text-[#CBD5E1]">
                        Start the Edge ANPR service to connect live CCTV bounding boxes and plate
                        crops (<code className="font-mono text-sm text-[#A3E635]">{resolvedVideoSrc}</code>).
                      </p>
                      <button
                        onClick={() => {
                          setVideoError(false)
                          bumpStream()
                        }}
                        className="neu-btn-lime inline-flex items-center gap-2.5 rounded-2xl px-6 py-3 text-base font-black"
                      >
                        <RefreshCw size={19} /> Reconnect Stream
                      </button>
                    </div>
                  )}
                </div>

                {/* Barrier Controls Bar */}
                <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[#E2E8F0] bg-[#F6F8FB] px-6 py-4">
                  <div className="flex items-center gap-3.5">
                    <span className="text-base font-extrabold uppercase tracking-wide text-[#475569]">
                      Gate Barrier:
                    </span>
                    <StatusPill
                      tone={
                        gateState === 'LOCKDOWN'
                          ? 'dark'
                          : gateState === 'AUTO'
                            ? 'gray'
                            : 'solid-lime'
                      }
                      pulse={gateState === 'LOCKDOWN'}
                    >
                      {gateState.replace('_', ' ')}
                    </StatusPill>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      onClick={() => triggerGateAction('ENTRY_OPEN', 'Entry Barrier Opened')}
                      className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-2.5 text-base font-black"
                    >
                      <Unlock size={18} /> Open Entry
                    </button>
                    <button
                      onClick={() => triggerGateAction('EXIT_OPEN', 'Exit Barrier Opened')}
                      className="neu-btn inline-flex items-center gap-2 rounded-2xl px-5 py-2.5 text-base font-extrabold text-[#14171D]"
                    >
                      <Unlock size={18} className="text-[#65A30D]" /> Open Exit
                    </button>
                    <button
                      onClick={() =>
                        triggerGateAction(
                          gateState === 'LOCKDOWN' ? 'AUTO' : 'LOCKDOWN',
                          gateState === 'LOCKDOWN'
                            ? 'Restored Automatic AI Control'
                            : 'EMERGENCY LOCKDOWN ACTIVATED'
                        )
                      }
                      className={`${
                        gateState === 'LOCKDOWN' ? 'neu-btn-lime' : 'neu-btn-dark'
                      } inline-flex items-center gap-2 rounded-2xl px-5 py-2.5 text-base font-extrabold`}
                    >
                      <Lock size={18} className={gateState === 'LOCKDOWN' ? '' : 'text-[#A3E635]'} />
                      {gateState === 'LOCKDOWN' ? 'Release Lockdown' : 'Lockdown'}
                    </button>
                  </div>
                </div>
              </section>

              {/* RIGHT: BIGGER, WIDER, COLOR-BALANCED SOFT SURFACE CAPTURE SIDEBAR */}
              <div className="flex flex-col gap-5">
                {/* LATEST GATE CAPTURE (DARK CHARCOAL + LIME HERO CARD — POPS INSTANTLY) */}
                <section className="neu-card-dark uoc-fade-in rounded-3xl p-6 text-white">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                      <span className="h-3 w-3 animate-pulse rounded-full bg-[#A3E635]" />
                      <h3 className="text-lg font-black uppercase tracking-wider text-[#A3E635]">
                        Latest Gate Capture
                      </h3>
                    </div>
                    {latestEvent && (
                      <StatusPill
                        tone={
                          latestEvent.direction === 'ENTRY'
                            ? 'solid-lime'
                            : latestEvent.direction === 'EXIT'
                              ? 'gray'
                              : 'dark'
                        }
                      >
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
                      className="neu-inset-dark mt-5 flex cursor-pointer flex-wrap items-center gap-5 rounded-2xl p-5 transition hover:border-[#A3E635]/60 sm:flex-nowrap"
                    >
                      <PlateThumbnail
                        src={latestEvent.crop_image}
                        alt={latestEvent.plate}
                        size="lg"
                        darkFrame
                      />
                      <div className="min-w-0 flex-1 space-y-3.5">
                        <SriLankanPlate plate={latestEvent.plate} size="lg" />
                        <div className="flex flex-wrap items-center gap-3 text-base font-semibold text-[#CBD5E1]">
                          <span className="font-mono font-extrabold text-white">
                            {latestEvent.shortTime}
                          </span>
                          <span className="text-[#475569]">·</span>
                          <span>{latestEvent.camera}</span>
                        </div>
                        <div className="flex flex-wrap items-center gap-3">
                          <StatusPill
                            tone={latestEvent.registration === 'Registered' ? 'solid-lime' : 'dark'}
                          >
                            {latestEvent.registration}
                          </StatusPill>
                          {latestEvent.confidence !== undefined && (
                            <span className="font-mono text-base font-black text-[#A3E635]">
                              {latestEvent.confidence.toFixed(1)}% OCR
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="neu-inset-dark mt-5 rounded-2xl border border-dashed border-white/15 p-8 text-center text-lg font-semibold text-[#94A3B8]">
                      Waiting for vehicle detection at campus gate...
                    </div>
                  )}
                </section>

                {/* BIG SCULPTED STREAM FILTER TABS */}
                <div className="neu-inset grid grid-cols-5 gap-2 rounded-2xl p-2">
                  {(
                    [
                      { id: 'SPLIT', label: 'IN + OUT' },
                      { id: 'IN', label: `IN (${inEvents.length})` },
                      { id: 'OUT', label: `OUT (${outEvents.length})` },
                      { id: 'ALL', label: `All (${events.length})` },
                      { id: 'ALERTS', label: `Alerts (${alertEvents.length})` },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      onClick={() => setStreamTab(tab.id)}
                      className={`rounded-xl px-2.5 py-3 text-sm font-extrabold transition duration-200 sm:text-base ${
                        streamTab === tab.id
                          ? 'bg-[#A3E635] text-[#14171D] shadow-[0_6px_16px_rgba(132,204,22,0.38)]'
                          : 'text-[#334155] hover:bg-white/80 hover:text-[#14171D]'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                {/* BIG STACKED IN / OUT PANELS */}
                {streamTab === 'SPLIT' ? (
                  <div className="space-y-5">
                    {/* IN — CAMPUS ENTRY (FRESH LIME-MINT HEADER + CRISP WHITE FEED) */}
                    <section className="neu-card flex h-[410px] flex-col overflow-hidden rounded-3xl">
                      <div className="flex items-center justify-between border-b border-[#BEF264] bg-gradient-to-r from-[#ECFCCB] via-[#E4FAAD] to-[#D9F99D] px-6 py-4">
                        <div className="flex items-center gap-3">
                          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#14171D] text-[#A3E635]">
                            <LogIn size={20} />
                          </span>
                          <h3 className="text-lg font-black uppercase tracking-wide text-[#14171D]">
                            IN · Campus Entry
                          </h3>
                        </div>
                        <span className="rounded-xl bg-[#14171D] px-3.5 py-1 font-mono text-base font-black text-[#A3E635]">
                          {inEvents.length}
                        </span>
                      </div>
                      <div className="flex-1 overflow-y-auto bg-white">
                        {inEvents.length === 0 ? (
                          <div className="flex h-full items-center justify-center p-8 text-lg font-semibold text-[#64748B]">
                            No inbound vehicles recorded yet.
                          </div>
                        ) : (
                          inEvents.map((event) => (
                            <CaptureRowCard
                              key={event.id}
                              event={event}
                              onSelect={setInspectedEvent}
                            />
                          ))
                        )}
                      </div>
                    </section>

                    {/* OUT — CAMPUS EXIT (CHARCOAL HEADER + LIME ACCENT + CRISP WHITE FEED) */}
                    <section className="neu-card flex h-[410px] flex-col overflow-hidden rounded-3xl">
                      <div className="flex items-center justify-between bg-[#171A21] px-6 py-4 text-white">
                        <div className="flex items-center gap-3">
                          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#A3E635] text-[#14171D]">
                            <LogOut size={20} />
                          </span>
                          <h3 className="text-lg font-black uppercase tracking-wide text-white">
                            OUT · Campus Exit
                          </h3>
                        </div>
                        <span className="rounded-xl bg-[#A3E635] px-3.5 py-1 font-mono text-base font-black text-[#14171D]">
                          {outEvents.length}
                        </span>
                      </div>
                      <div className="flex-1 overflow-y-auto bg-white">
                        {outEvents.length === 0 ? (
                          <div className="flex h-full items-center justify-center p-8 text-lg font-semibold text-[#64748B]">
                            No outbound vehicles recorded yet.
                          </div>
                        ) : (
                          outEvents.map((event) => (
                            <CaptureRowCard
                              key={event.id}
                              event={event}
                              onSelect={setInspectedEvent}
                            />
                          ))
                        )}
                      </div>
                    </section>
                  </div>
                ) : (
                  <section className="neu-card flex h-[840px] flex-col overflow-hidden rounded-3xl">
                    <div className="flex items-center justify-between bg-[#171A21] px-6 py-4 text-white">
                      <h3 className="text-lg font-black uppercase tracking-wide text-[#A3E635]">
                        {streamTab === 'IN'
                          ? 'IN · Full Campus Entry Feed'
                          : streamTab === 'OUT'
                            ? 'OUT · Full Campus Exit Feed'
                            : streamTab === 'ALL'
                              ? 'All Chronological Gate Captures'
                              : 'Unregistered Security Alerts'}
                      </h3>
                      <span className="rounded-xl bg-[#A3E635] px-3.5 py-1 font-mono text-base font-black text-[#14171D]">
                        {
                          (streamTab === 'IN'
                            ? inEvents
                            : streamTab === 'OUT'
                              ? outEvents
                              : streamTab === 'ALL'
                                ? events
                                : alertEvents
                          ).length
                        }{' '}
                        records
                      </span>
                    </div>
                    <div className="flex-1 overflow-y-auto bg-white">
                      {(streamTab === 'IN'
                        ? inEvents
                        : streamTab === 'OUT'
                          ? outEvents
                          : streamTab === 'ALL'
                            ? events
                            : alertEvents
                      ).length === 0 ? (
                        <div className="flex h-full items-center justify-center p-8 text-lg font-semibold text-[#64748B]">
                          No captures in this view yet.
                        </div>
                      ) : (
                        (streamTab === 'IN'
                          ? inEvents
                          : streamTab === 'OUT'
                            ? outEvents
                            : streamTab === 'ALL'
                              ? events
                              : alertEvents
                        ).map((event) => (
                          <CaptureRowCard
                            key={event.id}
                            event={event}
                            onSelect={setInspectedEvent}
                          />
                        ))
                      )}
                    </div>
                  </section>
                )}
              </div>
            </div>
          </>
        )}

        {/* ==================== VEHICLE EVENTS LEDGER ==================== */}
        {activePage === 'Vehicle Events' && (
          <section className="neu-card uoc-fade-in overflow-hidden rounded-3xl">
            <div className="flex flex-col gap-4 border-b border-[#E2E8F0] bg-white p-7 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-2xl font-black text-[#14171D]">Campus Gate Event Ledger</h2>
                <p className="mt-1 text-base text-[#64748B]">
                  Click any row to inspect plate crop or authorize vehicle.
                </p>
              </div>
              <div className="flex flex-wrap gap-3">
                <div className="relative">
                  <Search
                    size={19}
                    className="absolute left-4 top-1/2 -translate-y-1/2 text-[#65A30D]"
                  />
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search plate, ID, gate..."
                    className="neu-inset w-full rounded-2xl py-3 pl-11 pr-4 text-base font-bold text-[#14171D] outline-none placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635] sm:w-80"
                  />
                </div>
                <select
                  value={directionFilter}
                  onChange={(e) => setDirectionFilter(e.target.value)}
                  className="neu-inset rounded-2xl px-4 py-3 text-base font-bold text-[#14171D] outline-none"
                >
                  <option>All directions</option>
                  <option>ENTRY</option>
                  <option>EXIT</option>
                  <option>UNKNOWN</option>
                </select>
                <button
                  onClick={exportEvents}
                  className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-black"
                >
                  <Download size={18} /> Export CSV
                </button>
              </div>
            </div>

            <div className="overflow-x-auto bg-white">
              <table className="w-full min-w-[1040px] text-left">
                <thead className="bg-[#171A21] text-sm font-extrabold uppercase tracking-wider text-[#A3E635]">
                  <tr>
                    {[
                      'Plate Crop',
                      'Event / Timestamp',
                      'License Plate',
                      'Gate / Node',
                      'OCR Conf',
                      'Direction',
                      'Status',
                      'Action',
                    ].map((label) => (
                      <th key={label} className="px-6 py-4.5">
                        {label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {filteredEvents.map((event) => (
                    <tr
                      key={event.id}
                      onClick={() => setInspectedEvent(event)}
                      className="cursor-pointer transition hover:bg-[#F4FCE3]"
                    >
                      <td className="px-6 py-4">
                        <PlateThumbnail src={event.crop_image} alt={event.plate} size="sm" />
                      </td>
                      <td className="px-6 py-4">
                        <div className="font-mono text-base font-black text-[#14171D]">
                          #{event.id}
                        </div>
                        <div className="mt-0.5 text-sm font-medium text-[#64748B]">
                          {event.time}
                        </div>
                      </td>
                      <td className="px-6 py-4">
                        <SriLankanPlate plate={event.plate} size="sm" />
                      </td>
                      <td className="px-6 py-4">
                        <div className="text-base font-bold text-[#14171D]">{event.camera}</div>
                        <div className="mt-0.5 font-mono text-sm text-[#64748B]">
                          {event.device}
                        </div>
                      </td>
                      <td className="px-6 py-4 font-mono text-lg font-black text-[#4D7C0F]">
                        {event.confidence !== undefined
                          ? `${event.confidence.toFixed(1)}%`
                          : 'DB Sync'}
                      </td>
                      <td className="px-6 py-4">
                        <StatusPill
                          tone={
                            event.direction === 'ENTRY'
                              ? 'solid-lime'
                              : event.direction === 'EXIT'
                                ? 'gray'
                                : 'dark'
                          }
                        >
                          {event.direction}
                        </StatusPill>
                      </td>
                      <td className="px-6 py-4">
                        <StatusPill
                          tone={event.registration === 'Registered' ? 'lime' : 'dark'}
                        >
                          {event.registration}
                        </StatusPill>
                      </td>
                      <td className="px-6 py-4">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            setInspectedEvent(event)
                          }}
                          className="neu-btn rounded-xl px-4 py-2 text-base font-extrabold text-[#14171D]"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {filteredEvents.length === 0 && (
                <div className="p-14 text-center text-lg font-semibold text-[#64748B]">
                  No vehicle events match your filters.
                </div>
              )}
            </div>
          </section>
        )}

        {/* ==================== SECURITY ALERTS ==================== */}
        {activePage === 'Security Alerts' && (
          <section className="neu-card uoc-fade-in overflow-hidden rounded-3xl">
            <div className="flex flex-col gap-4 border-b border-[#E2E8F0] bg-white p-7 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-2xl font-black text-[#14171D]">Campus Security Alert Triage</h2>
                <p className="mt-1 text-base text-[#64748B]">
                  Review unregistered entries or authorize vehicles directly in PostgreSQL.
                </p>
              </div>
              <div className="flex flex-wrap gap-3">
                <input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search alerts..."
                  className="neu-inset rounded-2xl px-4 py-3 text-base font-bold text-[#14171D] outline-none placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635]"
                />
                <select
                  value={alertFilter}
                  onChange={(e) => setAlertFilter(e.target.value)}
                  className="neu-inset rounded-2xl px-4 py-3 text-base font-bold text-[#14171D] outline-none"
                >
                  <option>All alerts</option>
                  <option>Open</option>
                  <option>Acknowledged</option>
                  <option>Resolved</option>
                </select>
              </div>
            </div>

            <div className="divide-y divide-[#E2E8F0] bg-white">
              {filteredAlerts.map((alert) => {
                const nowAuthorized = Boolean(whitelistLookup[normalizePlate(alert.plate)])
                return (
                  <div
                    key={alert.id}
                    className="flex flex-col gap-4 p-6 transition hover:bg-[#F4FCE3]/80 sm:flex-row sm:items-center"
                  >
                    <span
                      className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl shadow-sm ${
                        nowAuthorized
                          ? 'bg-[#A3E635] text-[#14171D]'
                          : 'bg-[#171A21] text-[#A3E635]'
                      }`}
                    >
                      {nowAuthorized ? <ShieldCheck size={26} /> : <AlertTriangle size={26} />}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-3">
                        <SriLankanPlate plate={alert.plate} size="sm" />
                        <h3 className="text-lg font-black text-[#14171D]">{alert.title}</h3>
                        <StatusPill tone={nowAuthorized ? 'lime' : 'dark'}>
                          {nowAuthorized ? 'Whitelisted' : `${alert.severity} Priority`}
                        </StatusPill>
                      </div>
                      <p className="mt-2 text-base font-medium text-[#334155]">
                        {alert.description}
                      </p>
                      <p className="mt-1 font-mono text-sm font-bold text-[#64748B]">
                        Alert #{alert.id} · {alert.time} · Status: {alert.status}
                      </p>
                    </div>
                    <div className="flex items-center gap-3">
                      {!nowAuthorized && (
                        <button
                          disabled={vehicleActionBusy}
                          onClick={() => addPlateToWhitelist(alert.plate, 'car')}
                          className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-black disabled:opacity-60"
                        >
                          <Check size={18} /> Whitelist
                        </button>
                      )}
                      <button
                        onClick={() => setSelectedAlert(alert)}
                        className="neu-btn-dark inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-extrabold"
                      >
                        <Eye size={18} className="text-[#A3E635]" /> Review
                      </button>
                    </div>
                  </div>
                )
              })}
              {filteredAlerts.length === 0 && (
                <div className="p-14 text-center text-lg font-semibold text-[#64748B]">
                  No security alerts match your filters.
                </div>
              )}
            </div>
          </section>
        )}

        {/* ==================== VEHICLE HISTORY / PLATE AUDIT ==================== */}
        {activePage === 'Vehicle History' && (
          <section className="neu-card uoc-fade-in rounded-3xl p-7">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div>
                <h2 className="text-2xl font-black text-[#14171D]">
                  License Plate Audit &amp; Movement Trail
                </h2>
                <p className="mt-1 text-base text-[#64748B]">
                  Filter recent logs live or query complete PostgreSQL history by exact plate.
                </p>
              </div>
              <form
                onSubmit={handleDbHistorySearch}
                className="flex w-full flex-wrap items-center gap-2.5 sm:w-auto"
              >
                <div className="relative flex-1 sm:w-80">
                  <Search
                    size={20}
                    className="absolute left-4 top-1/2 -translate-y-1/2 text-[#65A30D]"
                  />
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Enter plate number..."
                    className="neu-inset w-full rounded-2xl py-3.5 pl-12 pr-4 text-base font-bold text-[#14171D] outline-none placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635]"
                  />
                </div>
                <button
                  type="submit"
                  disabled={dbHistoryLoading}
                  className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-3.5 text-base font-black disabled:opacity-60"
                >
                  <Search size={18} /> {dbHistoryLoading ? 'Searching...' : 'Search DB'}
                </button>
                {dbHistory !== null && (
                  <button
                    type="button"
                    onClick={() => {
                      setDbHistory(null)
                      setDbHistoryPlate('')
                      setSearch('')
                    }}
                    className="neu-btn rounded-2xl px-4 py-3.5 text-base font-extrabold text-[#14171D]"
                  >
                    Clear
                  </button>
                )}
              </form>
            </div>

            {dbHistory !== null && (
              <div className="neu-card-mint mt-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3.5">
                <span className="text-base font-extrabold text-[#14171D]">
                  Database History for <span className="font-mono">{dbHistoryPlate}</span> ·{' '}
                  {dbHistory.length} total event(s)
                </span>
                <StatusPill tone="lime">PostgreSQL Archive</StatusPill>
              </div>
            )}

            {displayedHistoryEvents.length === 0 ? (
              <div className="neu-inset mt-7 rounded-2xl p-14 text-center text-lg font-semibold text-[#64748B]">
                No matching license plate records found.
              </div>
            ) : (
              <div className="mt-7 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {displayedHistoryEvents.map((event) => (
                  <div
                    key={event.id}
                    onClick={() => setInspectedEvent(event)}
                    className="neu-card neu-card-hover flex cursor-pointer items-center justify-between gap-4 rounded-2xl p-5"
                  >
                    <div className="flex items-center gap-4">
                      <PlateThumbnail src={event.crop_image} alt={event.plate} size="sm" />
                      <div>
                        <SriLankanPlate plate={event.plate} size="sm" />
                        <div className="mt-2 font-mono text-base font-extrabold text-[#14171D]">
                          #{event.id} · {event.shortTime}
                        </div>
                        <div className="text-sm font-semibold text-[#64748B]">{event.camera}</div>
                      </div>
                    </div>
                    <div className="flex flex-col items-end gap-2">
                      <StatusPill
                        tone={
                          event.direction === 'ENTRY'
                            ? 'solid-lime'
                            : event.direction === 'EXIT'
                              ? 'gray'
                              : 'dark'
                        }
                      >
                        {event.direction}
                      </StatusPill>
                      <StatusPill
                        tone={event.registration === 'Registered' ? 'lime' : 'dark'}
                      >
                        {event.registration}
                      </StatusPill>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* ==================== ANALYTICS ==================== */}
        {activePage === 'Analytics' && (
          <div className="uoc-fade-in grid gap-5 xl:grid-cols-3">
            <section className="neu-card rounded-3xl p-7">
              <h3 className="text-xl font-black text-[#14171D]">Gate Flow Distribution</h3>
              <p className="mt-1 text-base text-[#64748B]">Inbound vs Outbound vehicle ratio</p>
              {(() => {
                const total = Math.max(metrics.entries + metrics.exits, 1)
                const entryPct = Math.round((metrics.entries / total) * 100)
                const exitPct = 100 - entryPct
                const circumference = 2 * Math.PI * 52
                const entryDash = (entryPct / 100) * circumference

                return (
                  <div className="mt-7 flex flex-col items-center">
                    <div className="neu-inset relative flex h-52 w-52 items-center justify-center rounded-full p-3">
                      <svg className="h-full w-full -rotate-90" viewBox="0 0 120 120">
                        <circle
                          cx="60"
                          cy="60"
                          r="52"
                          fill="none"
                          stroke="#171A21"
                          strokeWidth="12"
                        />
                        <circle
                          cx="60"
                          cy="60"
                          r="52"
                          fill="none"
                          stroke="#A3E635"
                          strokeWidth="12"
                          strokeDasharray={`${entryDash} ${circumference}`}
                          strokeLinecap="round"
                        />
                      </svg>
                      <div className="absolute text-center">
                        <div className="font-mono text-4xl font-black text-[#14171D]">
                          {metrics.entries + metrics.exits}
                        </div>
                        <div className="text-sm font-extrabold uppercase tracking-wider text-[#4D7C0F]">
                          Crossings
                        </div>
                      </div>
                    </div>

                    <div className="mt-7 grid w-full grid-cols-2 gap-4">
                      <div className="neu-card-mint rounded-2xl p-4">
                        <div className="text-base font-extrabold text-[#365314]">Entries (IN)</div>
                        <div className="mt-1 font-mono text-3xl font-black text-[#14171D]">
                          {metrics.entries}{' '}
                          <span className="text-base font-bold text-[#4D7C0F]">({entryPct}%)</span>
                        </div>
                      </div>
                      <div className="neu-card-dark rounded-2xl p-4 text-white">
                        <div className="text-base font-extrabold text-[#A3E635]">Exits (OUT)</div>
                        <div className="mt-1 font-mono text-3xl font-black text-white">
                          {metrics.exits}{' '}
                          <span className="text-base font-bold text-[#94A3B8]">({exitPct}%)</span>
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })()}
            </section>

            <section className="neu-card rounded-3xl p-7">
              <h3 className="text-xl font-black text-[#14171D]">OCR Precision Breakdown</h3>
              <p className="mt-1 text-base text-[#64748B]">
                Across {events.filter((e) => e.confidence !== undefined).length} live edge captures
              </p>
              <div className="mt-8 space-y-7">
                {[
                  {
                    label: 'High Precision (80%+)',
                    count: events.filter((e) => e.confidence !== undefined && e.confidence >= 80)
                      .length,
                    color: 'bg-[#A3E635]',
                  },
                  {
                    label: 'Standard Precision (50–79.9%)',
                    count: events.filter(
                      (e) =>
                        e.confidence !== undefined && e.confidence >= 50 && e.confidence < 80
                    ).length,
                    color: 'bg-[#171A21]',
                  },
                  {
                    label: 'Steep Angle / Low Light (<50%)',
                    count: events.filter((e) => e.confidence !== undefined && e.confidence < 50)
                      .length,
                    color: 'bg-[#94A3B8]',
                  },
                ].map((item) => (
                  <div key={item.label}>
                    <div className="mb-2.5 flex items-center justify-between text-base font-extrabold">
                      <span className="text-[#14171D]">{item.label}</span>
                      <span className="font-mono text-lg text-[#4D7C0F]">{item.count}</span>
                    </div>
                    <div className="neu-inset h-4 overflow-hidden rounded-full p-0.5">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${item.color}`}
                        style={{
                          width:
                            events.length > 0 ? `${(item.count / events.length) * 100}%` : '0%',
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="neu-card-dark rounded-3xl p-7 text-white">
              <h3 className="text-xl font-black text-white">Frequent Campus Vehicles</h3>
              <p className="mt-1 text-base text-[#94A3B8]">Most recurring plates in active log</p>
              <div className="mt-6 space-y-3.5">
                {(() => {
                  const counts: NumberLookup = {}
                  events.forEach((e) => {
                    counts[e.plate] = (counts[e.plate] || 0) + 1
                  })
                  const top = Object.entries(counts)
                    .sort((a, b) => b[1] - a[1])
                    .slice(0, 6)
                  if (top.length === 0) {
                    return (
                      <div className="py-12 text-center text-lg text-[#94A3B8]">
                        Waiting for vehicle detections...
                      </div>
                    )
                  }
                  return top.map(([plate, count]) => (
                    <div
                      key={plate}
                      className="neu-inset-dark flex items-center justify-between rounded-2xl px-4 py-3.5"
                    >
                      <SriLankanPlate plate={plate} size="sm" />
                      <span className="rounded-xl bg-[#A3E635] px-3.5 py-1.5 font-mono text-base font-black text-[#14171D]">
                        {count}x
                      </span>
                    </div>
                  ))
                })()}
              </div>
            </section>
          </div>
        )}

        {/* ==================== FLEET & EDGE CONFIG SETTINGS ==================== */}
        {activePage === 'Settings' && (
          <div className="uoc-fade-in grid gap-5 lg:grid-cols-[480px_1fr]">
            <div className="space-y-5">
              <section className="neu-card rounded-3xl p-7">
                <div className="flex items-center gap-3.5">
                  <span className="flex h-13 w-13 items-center justify-center rounded-2xl bg-[#14171D] text-[#A3E635]">
                    <SlidersHorizontal size={22} />
                  </span>
                  <div>
                    <h2 className="text-xl font-black text-[#14171D]">Authorize Vehicle</h2>
                    <p className="text-base text-[#64748B]">
                      Register &amp; approve plate directly in PostgreSQL
                    </p>
                  </div>
                </div>

                <form
                  className="mt-6 space-y-5"
                  onSubmit={async (e) => {
                    e.preventDefault()
                    if (!newPlateInput.trim()) return
                    await addPlateToWhitelist(newPlateInput, newVehicleTypeInput)
                    setNewPlateInput('')
                  }}
                >
                  <div>
                    <label className="block text-sm font-extrabold uppercase tracking-wider text-[#334155]">
                      Registration Plate Number
                    </label>
                    <input
                      value={newPlateInput}
                      onChange={(e) => setNewPlateInput(e.target.value.toUpperCase())}
                      placeholder="Enter registration number"
                      className="neu-inset mt-2 w-full rounded-2xl px-4 py-3.5 font-mono text-base font-bold text-[#14171D] outline-none placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635]"
                    />
                  </div>
                  <div>
                    <label className="block text-sm font-extrabold uppercase tracking-wider text-[#334155]">
                      Vehicle Type
                    </label>
                    <select
                      value={newVehicleTypeInput}
                      onChange={(e) => setNewVehicleTypeInput(e.target.value)}
                      className="neu-inset mt-2 w-full rounded-2xl px-4 py-3.5 text-base font-bold text-[#14171D] outline-none focus:ring-2 focus:ring-[#A3E635]"
                    >
                      <option value="car">Car</option>
                      <option value="motorcycle">Motorcycle</option>
                      <option value="van">Van</option>
                      <option value="suv">SUV</option>
                      <option value="bus">Bus</option>
                      <option value="truck">Truck</option>
                      <option value="three-wheeler">Three-Wheeler</option>
                    </select>
                  </div>
                  <button
                    type="submit"
                    disabled={vehicleActionBusy}
                    className="neu-btn-lime flex w-full items-center justify-center gap-2.5 rounded-2xl py-4 text-lg font-black disabled:opacity-60"
                  >
                    <Plus size={20} strokeWidth={2.6} />{' '}
                    {vehicleActionBusy ? 'Saving...' : 'Register & Authorize Vehicle'}
                  </button>
                </form>
              </section>

              <section className="neu-card-dark rounded-3xl p-7 text-white">
                <h3 className="text-lg font-black text-white">Edge Stream Endpoint</h3>
                <p className="mt-1 text-base text-[#94A3B8]">
                  Default from <code className="font-mono text-[#A3E635]">VITE_EDGE_BASE</code> or{' '}
                  <code className="font-mono text-[#A3E635]">/edge</code>.
                </p>
                <div className="mt-4 flex gap-3">
                  <input
                    value={edgeUrlDraft}
                    onChange={(e) => setEdgeUrlDraft(e.target.value)}
                    placeholder={DEFAULT_EDGE_BASE}
                    className="neu-inset-dark flex-1 rounded-2xl px-4 py-3 font-mono text-base text-white outline-none focus:border-[#A3E635]/60"
                  />
                  <button
                    type="button"
                    onClick={() => saveEdgeEndpoint(edgeUrlDraft)}
                    className="neu-btn-lime rounded-2xl px-6 py-3 text-base font-black"
                  >
                    Apply
                  </button>
                </div>
              </section>
            </div>

            <div className="space-y-5">
              {/* PENDING VEHICLE APPROVALS QUEUE (GET /vehicles/pending + PATCH /vehicles/{id}/approval) */}
              <section className="neu-card overflow-hidden rounded-3xl">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E8F0] bg-[#F4FCE3] px-7 py-5">
                  <div>
                    <h2 className="text-xl font-black text-[#14171D]">
                      Pending Vehicle Approvals ({pendingVehicles.length})
                    </h2>
                    <p className="mt-1 text-base text-[#4D7C0F]">
                      Approve or reject incoming student &amp; staff vehicle registrations.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={loadFleetData}
                    className="neu-btn inline-flex items-center gap-2 rounded-2xl px-4 py-2.5 text-sm font-extrabold text-[#14171D]"
                  >
                    <RefreshCw size={16} /> Refresh
                  </button>
                </div>
                <div className="divide-y divide-[#E2E8F0] bg-white">
                  {pendingVehicles.length === 0 ? (
                    <div className="p-8 text-center text-base font-semibold text-[#64748B]">
                      No pending vehicle approval requests.
                    </div>
                  ) : (
                    pendingVehicles.map((item) => (
                      <div
                        key={item.id}
                        className="flex flex-wrap items-center justify-between gap-4 px-7 py-5 hover:bg-[#F4FCE3]/60"
                      >
                        <div className="flex items-center gap-4">
                          <SriLankanPlate plate={item.registration_number} size="md" />
                          <div>
                            <div className="text-lg font-bold capitalize text-[#14171D]">
                              {item.vehicle_type}
                            </div>
                            <div className="mt-0.5 font-mono text-sm font-semibold text-[#64748B]">
                              Vehicle ID #{item.id} · Pending Review
                            </div>
                          </div>
                        </div>
                        <div className="flex items-center gap-2.5">
                          <button
                            disabled={vehicleActionBusy}
                            onClick={() =>
                              handleVehicleApproval(
                                item.id,
                                item.registration_number,
                                'approved'
                              )
                            }
                            className="neu-btn-lime inline-flex items-center gap-1.5 rounded-2xl px-4 py-2.5 text-base font-black disabled:opacity-60"
                          >
                            <Check size={17} /> Approve
                          </button>
                          <button
                            disabled={vehicleActionBusy}
                            onClick={() =>
                              handleVehicleApproval(
                                item.id,
                                item.registration_number,
                                'rejected'
                              )
                            }
                            className="neu-btn-dark inline-flex items-center gap-1.5 rounded-2xl px-4 py-2.5 text-base font-bold disabled:opacity-60"
                          >
                            <X size={17} className="text-[#A3E635]" /> Reject
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </section>

              {/* REGISTERED FLEET DIRECTORY (GET /vehicles) */}
              <section className="neu-card overflow-hidden rounded-3xl">
                <div className="border-b border-[#E2E8F0] bg-white px-7 py-5">
                  <h2 className="text-xl font-black text-[#14171D]">
                    Registered Fleet Directory ({backendVehicles.length})
                  </h2>
                  <p className="mt-1 text-base text-[#64748B]">
                    Live PostgreSQL vehicles table — approved vehicles are automatically authorized
                    at gates.
                  </p>
                </div>
                <div className="divide-y divide-[#E2E8F0] bg-white">
                  {backendVehicles.length === 0 ? (
                    <div className="p-14 text-center text-lg text-[#64748B]">
                      No vehicles registered in database yet.
                    </div>
                  ) : (
                    backendVehicles.map((item) => (
                      <div
                        key={item.id}
                        className="flex flex-wrap items-center justify-between gap-4 px-7 py-5 hover:bg-[#F4FCE3]/60"
                      >
                        <div className="flex items-center gap-4">
                          <SriLankanPlate plate={item.registration_number} size="md" />
                          <div>
                            <div className="text-lg font-bold capitalize text-[#14171D]">
                              {item.vehicle_type}
                            </div>
                            <div className="mt-0.5 font-mono text-sm font-semibold text-[#64748B]">
                              Database ID #{item.id}
                            </div>
                          </div>
                        </div>
                        <StatusPill
                          tone={
                            item.approval_status === 'approved'
                              ? 'lime'
                              : item.approval_status === 'pending'
                                ? 'gray'
                                : 'dark'
                          }
                        >
                          {item.approval_status}
                        </StatusPill>
                      </div>
                    ))
                  )}
                </div>
              </section>
            </div>
          </div>
        )}

        <footer className="flex flex-col justify-between gap-2 border-t border-[#CBD5E1] pt-4 text-base font-semibold text-[#64748B] sm:flex-row">
          <span>
            {INSTITUTION_NAME_SI} · {INSTITUTION_NAME} · API {DEFAULT_API_BASE} · Edge {edgeBaseUrl}
          </span>
          <span className="flex items-center gap-2 font-mono font-extrabold text-[#365314]">
            <Wifi size={17} className="text-[#65A30D]" /> {currentUser.email}
          </span>
        </footer>
      </main>

      {/* ==================== VEHICLES INSIDE CAMPUS MODAL (GET /occupancy) ==================== */}
      {showOccupancyModal && (
        <div
          className="fixed inset-0 z-[75] flex items-center justify-center bg-[#14171D]/65 p-4 backdrop-blur-md"
          onClick={() => setShowOccupancyModal(false)}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="neu-card w-full max-w-2xl overflow-hidden rounded-3xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between bg-[#171A21] px-7 py-5 text-white">
              <div className="flex items-center gap-3">
                <Building2 size={23} className="text-[#A3E635]" />
                <h3 className="text-lg font-black">
                  Vehicles Currently Inside Campus ({occupancyData?.vehicles_inside ?? 0})
                </h3>
              </div>
              <button
                onClick={() => setShowOccupancyModal(false)}
                className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/10 text-white transition hover:bg-[#A3E635] hover:text-[#14171D]"
              >
                <X size={21} />
              </button>
            </div>

            <div className="max-h-[70vh] overflow-y-auto bg-white p-6">
              {!occupancyData || occupancyData.vehicles.length === 0 ? (
                <div className="p-10 text-center text-lg font-semibold text-[#64748B]">
                  No vehicles are currently inside campus.
                </div>
              ) : (
                <div className="divide-y divide-[#E2E8F0]">
                  {occupancyData.vehicles.map((v) => {
                    const { time } = formatEdgeTimes(v.last_event_time)
                    return (
                      <div
                        key={v.registration_number}
                        className="flex flex-wrap items-center justify-between gap-4 py-4"
                      >
                        <div className="flex items-center gap-4">
                          <SriLankanPlate plate={v.registration_number} size="sm" />
                          <div>
                            <div className="text-base font-bold capitalize text-[#14171D]">
                              {v.vehicle_type}
                            </div>
                            <div className="font-mono text-sm text-[#64748B]">Entered: {time}</div>
                          </div>
                        </div>
                        <StatusPill tone={v.authorized ? 'lime' : 'dark'}>
                          {v.authorized ? 'Authorized' : 'Unauthorized'}
                        </StatusPill>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ==================== VEHICLE INSPECTION MODAL ==================== */}
      {inspectedEvent && (
        <div
          className="fixed inset-0 z-[75] flex items-center justify-center bg-[#14171D]/65 p-4 backdrop-blur-md"
          onClick={() => setInspectedEvent(null)}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="neu-card w-full max-w-2xl overflow-hidden rounded-3xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between bg-[#171A21] px-7 py-5 text-white">
              <div className="flex items-center gap-3">
                <CarFront size={23} className="text-[#A3E635]" />
                <h3 className="text-lg font-black">
                  Gate Capture Inspection · #{inspectedEvent.id}
                </h3>
              </div>
              <button
                onClick={() => setInspectedEvent(null)}
                className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/10 text-white transition hover:bg-[#A3E635] hover:text-[#14171D]"
              >
                <X size={21} />
              </button>
            </div>

            <div className="space-y-6 bg-white p-7">
              <div className="neu-inset flex flex-col items-center justify-center gap-5 rounded-2xl p-6">
                <PlateThumbnail
                  src={inspectedEvent.crop_image}
                  alt={inspectedEvent.plate}
                  size="xl"
                />
                <SriLankanPlate plate={inspectedEvent.plate} size="lg" />
              </div>

              <div className="grid grid-cols-2 gap-4 text-base">
                <div className="neu-inset rounded-2xl p-4">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-[#64748B]">
                    Direction
                  </span>
                  <div className="mt-1 text-lg font-black text-[#14171D]">
                    {inspectedEvent.direction}
                  </div>
                </div>
                <div className="neu-inset rounded-2xl p-4">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-[#64748B]">
                    Timestamp
                  </span>
                  <div className="mt-1 font-mono text-base font-bold text-[#14171D]">
                    {inspectedEvent.time}
                  </div>
                </div>
                <div className="neu-inset rounded-2xl p-4">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-[#64748B]">
                    Camera Gate
                  </span>
                  <div className="mt-1 font-mono text-base font-bold text-[#14171D]">
                    {inspectedEvent.camera}
                  </div>
                </div>
                <div className="neu-card-mint rounded-2xl p-4">
                  <span className="text-xs font-extrabold uppercase tracking-wider text-[#3F6212]">
                    OCR Confidence
                  </span>
                  <div className="mt-1 font-mono text-lg font-black text-[#14171D]">
                    {inspectedEvent.confidence !== undefined
                      ? `${inspectedEvent.confidence.toFixed(1)}%`
                      : 'DB Sync'}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#E2E8F0] pt-5">
                <StatusPill
                  tone={inspectedEvent.registration === 'Registered' ? 'lime' : 'dark'}
                >
                  {inspectedEvent.registration}
                </StatusPill>
                <div className="flex gap-3">
                  {inspectedEvent.registration !== 'Registered' && (
                    <button
                      disabled={vehicleActionBusy}
                      onClick={async () => {
                        await addPlateToWhitelist(inspectedEvent.plate, 'car')
                        setInspectedEvent(null)
                      }}
                      className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-black disabled:opacity-60"
                    >
                      <Check size={18} /> Authorize Plate
                    </button>
                  )}
                  <button
                    onClick={() => setInspectedEvent(null)}
                    className="neu-btn-dark rounded-2xl px-5 py-3 text-base font-extrabold"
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
          className="fixed inset-0 z-[75] flex items-center justify-center bg-[#14171D]/65 p-4 backdrop-blur-md"
          onClick={() => setSelectedAlert(null)}
        >
          <div
            role="dialog"
            aria-modal="true"
            className="neu-card w-full max-w-lg rounded-3xl p-7"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between">
              <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#14171D] text-[#A3E635] shadow-md">
                <ShieldAlert size={26} />
              </span>
              <button
                onClick={() => setSelectedAlert(null)}
                className="neu-btn flex h-10 w-10 items-center justify-center rounded-xl text-[#14171D]"
              >
                <X size={21} />
              </button>
            </div>
            <h3 className="mt-5 text-xl font-black text-[#14171D]">{selectedAlert.title}</h3>
            <div className="mt-4">
              <SriLankanPlate plate={selectedAlert.plate} size="md" />
            </div>
            <p className="mt-4 text-base font-medium text-[#334155]">
              {selectedAlert.description}
            </p>
            <div className="neu-inset mt-5 space-y-2.5 rounded-2xl p-5 text-base">
              <div className="flex justify-between">
                <span className="text-[#64748B]">Alert ID</span>
                <span className="font-mono font-bold text-[#14171D]">#{selectedAlert.id}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#64748B]">Reported Time</span>
                <span className="font-mono font-bold text-[#14171D]">{selectedAlert.time}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-[#64748B]">Status</span>
                <span className="font-extrabold text-[#4D7C0F]">{selectedAlert.status}</span>
              </div>
            </div>
            <div className="mt-6 flex justify-end gap-3">
              <button
                onClick={() => updateAlert(selectedAlert.id, 'Resolved')}
                className="neu-btn-dark inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-extrabold"
              >
                <CheckCircle2 size={18} className="text-[#A3E635]" /> Resolve
              </button>
              <button
                onClick={() => updateAlert(selectedAlert.id, 'Acknowledged')}
                className="neu-btn-lime inline-flex items-center gap-2 rounded-2xl px-5 py-3 text-base font-black"
              >
                <Check size={18} /> Acknowledge
              </button>
            </div>
          </div>
        </div>
      )}

      {/* TOAST */}
      {toast && (
        <div
          role="status"
          className="neu-card-dark fixed bottom-6 right-6 z-[85] flex max-w-md items-center gap-3.5 rounded-2xl border border-[#A3E635]/60 px-6 py-4 text-base font-bold text-white"
        >
          <CheckCircle2 size={22} className="shrink-0 text-[#A3E635]" />
          <span>{toast}</span>
          <button onClick={() => setToast('')} className="ml-2 text-[#94A3B8] hover:text-white">
            <X size={20} />
          </button>
        </div>
      )}
    </div>
  )
}