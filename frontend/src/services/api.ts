const API_BASE_URL = 'http://localhost:8000'

// Store the authentication token after login
export function saveToken(token: string) {
  localStorage.setItem('access_token', token)
}

// Remove the token when logging out
export function clearToken() {
  localStorage.removeItem('access_token')
}

// Get the saved authentication token
export function getToken() {
  return localStorage.getItem('access_token')
}

// Login to the backend
export async function login(email: string, password: string) {
  const response = await fetch(`${API_BASE_URL}/auth/login`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ email, password }),
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Login failed')
  }

  saveToken(data.access_token)

  return data
}

// Get vehicle occupancy from the backend
export async function getOccupancy() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/occupancy`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve occupancy')
  }

  return data
}

// Get the currently logged-in user's profile
export async function getCurrentUser() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/auth/me`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve user profile')
  }

  return data
}

// Get security alerts from the backend
export async function getSecurityAlerts() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/security-alerts`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve security alerts')
  }

  return data
}

// Update a security alert's status in the backend
export async function updateSecurityAlert(
  alertId: number,
  status: 'acknowledged' | 'resolved'
) {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/security-alerts/${alertId}`, {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ status }),
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to update security alert')
  }

  return data
}

// Get vehicle entry and exit events from the backend
export async function getVehicleEvents() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/vehicle-events`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve vehicle events')
  }

  return data
}

// Get the movement history of a specific vehicle
export async function getVehicleHistory(registrationNumber: string) {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(
    `${API_BASE_URL}/vehicle-history/${encodeURIComponent(registrationNumber)}`,
    {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  )

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve vehicle history')
  }

  return data
}

export async function getVehicles() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/vehicles`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve vehicles')
  }

  return data
}

export async function getPendingVehicles() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/vehicles/pending`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve pending vehicles')
  }

  return data
}

export async function updateVehicleApproval(
  vehicleId: number,
  status: 'approved' | 'rejected'
) {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(
    `${API_BASE_URL}/vehicles/${vehicleId}/approval`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ approval_status: status }),
    }
  )

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to update vehicle approval')
  }

  return data
}

// Get dashboard statistics from the backend
export async function getDashboardStats() {
  const token = getToken()

  if (!token) {
    throw new Error('Please log in first')
  }

  const response = await fetch(`${API_BASE_URL}/dashboard/stats`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.detail || 'Failed to retrieve dashboard statistics')
  }

  return data
}
