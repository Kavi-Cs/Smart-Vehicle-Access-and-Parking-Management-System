import { APP_CONFIG } from '../config'

const API_BASE_URL = APP_CONFIG.apiBaseUrl
const TOKEN_STORAGE_KEY = 'access_token'
const DEFAULT_TIMEOUT_MS = 10000

// Store the authentication token after login
export function saveToken(token: string) {
  localStorage.setItem(TOKEN_STORAGE_KEY, token)
}

// Remove the token when logging out
export function clearToken() {
  localStorage.removeItem(TOKEN_STORAGE_KEY)
}

// Get the saved authentication token
export function getToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY)
}

// Safely parse JSON without crashing on empty or non-JSON gateway errors
async function parseJsonSafe(response: Response) {
  const text = await response.text()
  if (!text) return {}
  try {
    return JSON.parse(text)
  } catch {
    return { detail: text }
  }
}

// Shared authenticated/public request wrapper with timeout & 401 handling
async function apiRequest(
  path: string,
  options: RequestInit & { auth?: boolean; timeoutMs?: number; fallbackError?: string } = {}
) {
  const {
    auth = true,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fallbackError = 'Request failed',
    headers: customHeaders,
    ...fetchOptions
  } = options

  const headers: Record<string, string> = {
    ...(customHeaders as Record<string, string>),
  }

  if (auth) {
    const token = getToken()
    if (!token) {
      throw new Error('Please log in first')
    }
    headers.Authorization = `Bearer ${token}`
  }

  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...fetchOptions,
      headers,
      signal: controller.signal,
    })

    const data = await parseJsonSafe(response)

    if (!response.ok) {
      if (response.status === 401 && auth) {
        clearToken()
      }
      const message =
        typeof data?.detail === 'string'
          ? data.detail
          : Array.isArray(data?.detail)
            ? data.detail.map((item: { msg?: string }) => item?.msg).filter(Boolean).join(', ')
            : fallbackError
      throw new Error(message || fallbackError)
    }

    return data
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new Error('Server request timed out. Please check backend connectivity.')
    }
    throw error
  } finally {
    window.clearTimeout(timer)
  }
}

// Public backend health check (GET /)
export async function checkBackendHealth(timeoutMs = 3500): Promise<{
  online: boolean
  latencyMs: number | null
}> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)
  const startedAt = performance.now()

  try {
    const response = await fetch(`${API_BASE_URL}/`, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    })
    const latencyMs = Math.round(performance.now() - startedAt)
    return { online: response.ok, latencyMs }
  } catch {
    return { online: false, latencyMs: null }
  } finally {
    window.clearTimeout(timer)
  }
}

// Login to the backend
export async function login(email: string, password: string) {
  const data = await apiRequest('/auth/login', {
    method: 'POST',
    auth: false,
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ email, password }),
    fallbackError: 'Login failed',
  })

  if (data?.access_token) {
    saveToken(data.access_token)
  }

  return data
}

// Get the currently logged-in user's profile
export async function getCurrentUser() {
  return apiRequest('/auth/me', {
    fallbackError: 'Failed to retrieve user profile',
  })
}

// Get vehicle occupancy from the backend
export async function getOccupancy() {
  return apiRequest('/occupancy', {
    fallbackError: 'Failed to retrieve occupancy',
  })
}

// Get security alerts from the backend
export async function getSecurityAlerts() {
  return apiRequest('/security-alerts', {
    fallbackError: 'Failed to retrieve security alerts',
  })
}

// Update a security alert's status in the backend
export async function updateSecurityAlert(
  alertId: number,
  status: 'acknowledged' | 'resolved'
) {
  return apiRequest(`/security-alerts/${alertId}`, {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ status }),
    fallbackError: 'Failed to update security alert',
  })
}

// Get vehicle entry and exit events from the backend
export async function getVehicleEvents() {
  return apiRequest('/vehicle-events', {
    fallbackError: 'Failed to retrieve vehicle events',
  })
}

// Get the movement history of a specific vehicle
export async function getVehicleHistory(registrationNumber: string) {
  return apiRequest(
    `/vehicle-history/${encodeURIComponent(registrationNumber.trim().toUpperCase())}`,
    {
      fallbackError: 'Failed to retrieve vehicle history',
    }
  )
}

// List all registered vehicles (Admin)
export async function getVehicles() {
  return apiRequest('/vehicles', {
    fallbackError: 'Failed to retrieve vehicles',
  })
}

// Register a new vehicle in the backend
export async function registerVehicle(
  registrationNumber: string,
  vehicleType: string
) {
  return apiRequest('/vehicles', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      registration_number: registrationNumber.trim().toUpperCase(),
      vehicle_type: vehicleType.trim().toLowerCase(),
    }),
    fallbackError: 'Failed to register vehicle',
  })
}

// List pending vehicle registrations (Admin)
export async function getPendingVehicles() {
  return apiRequest('/vehicles/pending', {
    fallbackError: 'Failed to retrieve pending vehicles',
  })
}

// Approve or reject a pending vehicle registration (Admin)
export async function updateVehicleApproval(
  vehicleId: number,
  status: 'approved' | 'rejected'
) {
  return apiRequest(`/vehicles/${vehicleId}/approval`, {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ approval_status: status }),
    fallbackError: 'Failed to update vehicle approval',
  })
}

// Get dashboard statistics from the backend
export async function getDashboardStats() {
  return apiRequest('/dashboard/stats', {
    fallbackError: 'Failed to retrieve dashboard statistics',
  })
}