import { useEffect, useState, type FormEvent } from 'react'
import {
  ArrowRight,
  CarFront,
  CheckCircle2,
  Cpu,
  Eye,
  EyeOff,
  LockKeyhole,
  Mail,
  ScanLine,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { APP_CONFIG } from '../config'
import { login, getCurrentUser, clearToken, checkBackendHealth } from '../services/api'

type LoginProps = {
  onLogin: (user: { email: string; role: string }) => void
}

export default function Login({ onLogin }: LoginProps) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [plateIdx, setPlateIdx] = useState(0)
  const [apiHealth, setApiHealth] = useState<{
    checked: boolean
    online: boolean
    latencyMs: number | null
  }>({ checked: false, online: false, latencyMs: null })

  const showcasePlates = APP_CONFIG.showcasePlates

  useEffect(() => {
    if (showcasePlates.length <= 1) return
    const timer = window.setInterval(() => {
      setPlateIdx((prev) => (prev + 1) % showcasePlates.length)
    }, 3200)
    return () => window.clearInterval(timer)
  }, [showcasePlates.length])

  useEffect(() => {
    let active = true
    async function probe() {
      const result = await checkBackendHealth()
      if (active) {
        setApiHealth({ checked: true, online: result.online, latencyMs: result.latencyMs })
      }
    }
    probe()
    const interval = window.setInterval(probe, 10000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [])

  const activePlate = showcasePlates[plateIdx % showcasePlates.length]

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setLoading(true)
    setError('')

    try {
      await login(email.trim(), password)
      const user = await getCurrentUser()

      if (user.role !== 'admin') {
        clearToken()
        throw new Error('Access denied. Administrator privileges required.')
      }

      onLogin(user)
    } catch (err) {
      clearToken()
      setError(err instanceof Error ? err.message : 'Login failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-[#EBEFF4] px-4 py-8 text-[#14171D] sm:px-6 lg:px-10">
      {/* Crisp Electric Lime Top Accent Rail */}
      <div className="fixed inset-x-0 top-0 z-30 h-1.5 bg-gradient-to-r from-[#14171D] via-[#A3E635] to-[#14171D]" />

      {/* Soft Ambient Mint-Lime + White Orbs */}
      <div className="pointer-events-none fixed -left-24 -top-24 h-96 w-96 rounded-full bg-[#A3E635]/20 blur-3xl" />
      <div className="pointer-events-none fixed -bottom-28 -right-20 h-[28rem] w-[28rem] rounded-full bg-[#BEF264]/25 blur-3xl" />

      <div className="uoc-fade-in relative z-10 grid w-full max-w-6xl items-stretch gap-7 lg:grid-cols-[1.08fr_1fr]">
        {/* ==================== LEFT PANEL: ANIMATED EDGE AI SHOWCASE ==================== */}
        <section className="neu-card-dark relative flex flex-col justify-between overflow-hidden rounded-[2rem] p-7 text-white sm:p-9">
          {/* Subtle Tech Grid Background */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 opacity-[0.07]"
            style={{
              backgroundImage:
                'radial-gradient(circle at 1px 1px, #A3E635 1px, transparent 0)',
              backgroundSize: '24px 24px',
            }}
          />

          {/* Top Bilingual Institution Identity */}
          <div className="relative z-10">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3.5">
                <div className="neu-lime-breath flex h-14 w-14 items-center justify-center rounded-2xl bg-[#A3E635] text-[#14171D] shadow-lg">
                  <ShieldCheck size={30} strokeWidth={2.4} />
                </div>
                <span className="inline-flex items-center gap-2 rounded-full border border-[#A3E635]/40 bg-[#A3E635]/15 px-3.5 py-1.5 font-mono text-xs font-extrabold uppercase tracking-widest text-[#BEF264]">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      apiHealth.online
                        ? 'animate-pulse bg-[#A3E635]'
                        : apiHealth.checked
                          ? 'bg-red-400'
                          : 'animate-pulse bg-[#9CA3AF]'
                    }`}
                  />
                  {APP_CONFIG.pipelineTag} ·{' '}
                  {apiHealth.online
                    ? 'API ONLINE'
                    : apiHealth.checked
                      ? 'API OFFLINE'
                      : 'CHECKING'}
                </span>
              </div>

              <span className="neu-inset-dark rounded-xl px-3.5 py-1.5 font-mono text-xs font-bold text-[#9CA3AF]">
                {APP_CONFIG.modelStackLabel}
              </span>
            </div>

            <div className="mt-7 space-y-2">
              <p className="text-xl font-extrabold tracking-wide text-[#A3E635] sm:text-2xl">
                {APP_CONFIG.institutionNameLocal}
              </p>
              <h1 className="text-3xl font-black tracking-tight text-white sm:text-4xl lg:text-[2.6rem] lg:leading-[1.12]">
                {APP_CONFIG.institutionName}
              </h1>
              <p className="pt-1 text-base font-medium text-[#CBD5E1]">
                {APP_CONFIG.institutionUnit}
              </p>
            </div>
          </div>

          {/* CENTER: ANIMATED OPTICAL PLATE SCANNER PREVIEW */}
          <div className="relative z-10 my-8">
            <div className="neu-inset-dark relative overflow-hidden rounded-3xl border border-white/10 p-6 sm:p-7">
              <div className="mb-5 flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-2 font-mono text-xs font-extrabold uppercase tracking-widest text-[#A3E635]">
                  <ScanLine size={16} className="animate-pulse" />
                  Optical Plate Verification
                </span>
                <span className="rounded-lg bg-[#A3E635]/15 px-2.5 py-1 font-mono text-xs font-black text-[#BEF264]">
                  {apiHealth.online ? 'SYSTEM READY' : 'STANDBY'}
                </span>
              </div>

              {/* Animated Floating Plate with Laser Scan Beam & Bounding Box */}
              <div className="plate-float relative mx-auto my-2 flex max-w-md flex-col items-center justify-center rounded-2xl border border-[#A3E635]/25 bg-[#1B1F27] px-5 py-7">
                <span className="corner-pulse pointer-events-none absolute left-3 top-3 h-5 w-5 rounded-tl-lg border-l-[3px] border-t-[3px] border-[#A3E635]" />
                <span className="corner-pulse pointer-events-none absolute right-3 top-3 h-5 w-5 rounded-tr-lg border-r-[3px] border-t-[3px] border-[#A3E635]" />
                <span className="corner-pulse pointer-events-none absolute bottom-3 left-3 h-5 w-5 rounded-bl-lg border-b-[3px] border-l-[3px] border-[#A3E635]" />
                <span className="corner-pulse pointer-events-none absolute bottom-3 right-3 h-5 w-5 rounded-br-lg border-b-[3px] border-r-[3px] border-[#A3E635]" />

                <div
                  aria-hidden="true"
                  className="scan-laser-line pointer-events-none absolute inset-x-4 z-20 h-[3px] rounded-full bg-gradient-to-r from-transparent via-[#A3E635] to-transparent shadow-[0_0_18px_4px_rgba(163,230,53,0.75)]"
                />

                <div
                  key={activePlate.plate}
                  className="plate-swap-in relative z-10 inline-flex items-center gap-3.5 rounded-2xl border-[3px] border-[#14171D] bg-[#F8FAFC] px-5 py-3.5 font-mono text-2xl font-black tracking-[0.09em] text-[#14171D] shadow-[0_14px_28px_rgba(0,0,0,0.45)] sm:px-7 sm:text-4xl"
                >
                  <span className="flex flex-col items-center justify-center border-r-2 border-[#CBD5E1] pr-3 text-xs font-black leading-tight text-[#1F242D]">
                    <span>{activePlate.province}</span>
                    <span className="mt-1 h-1.5 w-4 rounded-full bg-[#84CC16]" />
                  </span>
                  <span>{activePlate.plate}</span>
                </div>

                <div
                  key={`${activePlate.plate}-meta`}
                  className="plate-swap-in mt-5 flex flex-wrap items-center justify-center gap-2.5 text-xs font-extrabold uppercase tracking-wider"
                >
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#A3E635] px-3 py-1 text-[#14171D]">
                    <CheckCircle2 size={14} /> Gate Mode · {activePlate.direction}
                  </span>
                  <span className="rounded-full border border-white/15 bg-white/5 px-3 py-1 text-[#E2E8F0]">
                    {activePlate.gate}
                  </span>
                </div>
              </div>

              {/* Interactive Gate Selector Dots */}
              <div className="mt-5 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-sm font-semibold text-[#CBD5E1]">
                  <CarFront size={17} className="text-[#A3E635]" />
                  <span>{activePlate.category}</span>
                </div>
                <div className="flex items-center gap-2">
                  {showcasePlates.map((item, idx) => (
                    <button
                      key={`${item.gate}-${idx}`}
                      type="button"
                      onClick={() => setPlateIdx(idx)}
                      aria-label={`Preview gate ${item.gate}`}
                      className={`h-2.5 rounded-full transition-all duration-300 ${
                        idx === plateIdx
                          ? 'w-8 bg-[#A3E635]'
                          : 'w-2.5 bg-white/25 hover:bg-white/50'
                      }`}
                    />
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Live Telemetry Strip (Dynamic, Zero Hardcoded Metrics) */}
          <div className="relative z-10 grid grid-cols-3 gap-3">
            {[
              { label: 'Configured Gates', value: `${APP_CONFIG.cameraGates.length} Active` },
              {
                label: 'API Ping',
                value:
                  apiHealth.online && apiHealth.latencyMs !== null
                    ? `${apiHealth.latencyMs}ms`
                    : apiHealth.checked
                      ? 'Offline'
                      : '...',
              },
              { label: 'Security', value: APP_CONFIG.authProtocolLabel },
            ].map((stat) => (
              <div
                key={stat.label}
                className="neu-inset-dark rounded-2xl px-4 py-3 text-center"
              >
                <div className="font-mono text-base font-black text-[#A3E635] sm:text-lg">
                  {stat.value}
                </div>
                <div className="mt-0.5 text-xs font-bold uppercase tracking-wider text-[#9CA3AF]">
                  {stat.label}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* ==================== RIGHT PANEL: WHITE SOFT-SURFACE LOGIN ==================== */}
        <section className="neu-card flex flex-col justify-center rounded-[2rem] p-7 sm:p-10 lg:p-12">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E8F0] pb-6">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#ECFCCB] px-3.5 py-1 text-xs font-extrabold uppercase tracking-wider text-[#3F6212]">
                <Sparkles size={14} className="text-[#65A30D]" />
                Security Officer Portal
              </span>
              <h2 className="mt-3 text-3xl font-black tracking-tight text-[#14171D]">
                Welcome Back
              </h2>
              <p className="mt-1 text-base font-medium text-[#64748B]">
                Sign in to monitor live campus gates &amp; vehicle access.
              </p>
            </div>
          </div>

          <form onSubmit={handleSubmit} className="mt-7 space-y-6">
            <div>
              <label
                htmlFor="login-email"
                className="mb-2.5 block text-sm font-extrabold uppercase tracking-wider text-[#334155]"
              >
                Institutional Email
              </label>
              <div className="relative">
                <span className="neu-icon-well absolute left-3 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-xl text-[#14171D]">
                  <Mail size={19} className="text-[#65A30D]" />
                </span>
                <input
                  id="login-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder={APP_CONFIG.adminEmailPlaceholder}
                  required
                  autoComplete="username"
                  className="neu-inset w-full rounded-2xl py-4 pl-16 pr-4 text-base font-bold text-[#14171D] outline-none transition placeholder:font-medium placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635]"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="login-password"
                className="mb-2.5 block text-sm font-extrabold uppercase tracking-wider text-[#334155]"
              >
                Administrator Password
              </label>
              <div className="relative">
                <span className="neu-icon-well absolute left-3 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-xl text-[#14171D]">
                  <LockKeyhole size={19} className="text-[#65A30D]" />
                </span>
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  required
                  autoComplete="current-password"
                  className="neu-inset w-full rounded-2xl py-4 pl-16 pr-14 text-base font-bold text-[#14171D] outline-none transition placeholder:font-medium placeholder:text-[#94A3B8] focus:ring-2 focus:ring-[#A3E635]"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute right-4 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-[#64748B] transition hover:bg-white/80 hover:text-[#14171D]"
                >
                  {showPassword ? <EyeOff size={21} /> : <Eye size={21} />}
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="flex items-center gap-3 rounded-2xl border-2 border-[#14171D] bg-[#14171D] px-5 py-4 text-base font-bold text-white shadow-md"
              >
                <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-[#A3E635]" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="neu-btn-lime flex w-full items-center justify-center gap-3 rounded-2xl py-4.5 text-lg font-black tracking-wide disabled:cursor-not-allowed disabled:opacity-55"
            >
              <span>{loading ? 'Verifying Credentials...' : 'Access Gate Console'}</span>
              {!loading && <ArrowRight size={22} strokeWidth={2.6} />}
            </button>
          </form>

          {/* Security Footer */}
          <div className="neu-card-mint mt-8 flex items-center gap-3.5 rounded-2xl px-5 py-4">
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-[#14171D] text-[#A3E635]">
              <Cpu size={20} />
            </div>
            <div className="text-sm leading-snug">
              <div className="font-extrabold text-[#14171D]">
                {APP_CONFIG.institutionNameLocal} · {APP_CONFIG.institutionName}
              </div>
              <div className="mt-0.5 font-medium text-[#4B5563]">
                Protected by encrypted JWT authentication for authorized administrators.
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}