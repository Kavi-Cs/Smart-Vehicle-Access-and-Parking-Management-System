import { useState, type FormEvent } from 'react'
import { ShieldCheck, LockKeyhole, Mail } from 'lucide-react'
import { login, getCurrentUser, clearToken } from '../services/api'

type LoginProps = {
  onLogin: (user: { email: string; role: string }) => void
}

export default function Login({ onLogin }: LoginProps) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    setLoading(true)
    setError('')

    try {
      await login(email, password)

      const user = await getCurrentUser()

      if (user.role !== 'admin') {
        clearToken()
        throw new Error('Access denied. Administrator privileges required.')
      }

      onLogin(user)
    } catch (err) {
      clearToken()
      setError(
        err instanceof Error ? err.message : 'Login failed. Please try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#080d18] px-4 text-slate-100">
      <div className="w-full max-w-md">
        <div className="mb-8 text-center">
          <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-cyan-400 text-slate-950">
            <ShieldCheck size={34} />
          </div>

          <h1 className="mt-5 text-2xl font-bold text-white">
            SmartVehicle
          </h1>

          <p className="mt-2 text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
            Security Operations
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-7 shadow-2xl">
          <h2 className="text-xl font-semibold text-white">
            Administrator Login
          </h2>

          <p className="mt-2 text-sm text-slate-400">
            Sign in to access the vehicle security dashboard.
          </p>

          <form onSubmit={handleSubmit} className="mt-7 space-y-5">
            <div>
              <label className="mb-2 block text-xs font-medium text-slate-300">
                Email address
              </label>

              <div className="relative">
                <Mail
                  size={17}
                  className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
                />

                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Enter your email"
                  required
                  autoComplete="username"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-3 pl-10 pr-3 text-sm text-white outline-none placeholder:text-slate-600 focus:border-cyan-400"
                />
              </div>
            </div>

            <div>
              <label className="mb-2 block text-xs font-medium text-slate-300">
                Password
              </label>

              <div className="relative">
                <LockKeyhole
                  size={17}
                  className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
                />

                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  required
                  autoComplete="current-password"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-3 pl-10 pr-3 text-sm text-white outline-none placeholder:text-slate-600 focus:border-cyan-400"
                />
              </div>
            </div>

            {error && (
              <div className="rounded-lg border border-rose-400/20 bg-rose-400/10 p-3 text-xs text-rose-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-lg bg-cyan-400 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? 'Signing in...' : 'Sign in'}
            </button>
          </form>

          <div className="mt-6 border-t border-slate-800 pt-5 text-center">
            <p className="text-[11px] text-slate-500">
              Restricted access · Authorized administrators only
            </p>
          </div>
        </div>

        <p className="mt-6 text-center text-[10px] text-slate-600">
          SmartVehicle Security System
        </p>
      </div>
    </div>
  )
}