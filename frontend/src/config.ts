export type CameraGateConfig = {
  id: string
  name: string
}

export type ShowcasePlateConfig = {
  province: string
  plate: string
  gate: string
  category: string
  direction: 'ENTRY' | 'EXIT'
}

const env = import.meta.env

function cleanUrl(raw: unknown, fallback: string): string {
  const val = typeof raw === 'string' ? raw.trim() : ''
  return (val || fallback).replace(/\/$/, '')
}

function parseGates(raw: unknown): CameraGateConfig[] {
  const str =
    typeof raw === 'string' && raw.trim()
      ? raw
      : 'CAM-01:Main Gate,CAM-02:Secondary Gate'

  return str
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean)
    .map((pair) => {
      const [id, ...rest] = pair.split(':')
      return { id: id.trim(), name: rest.join(':').trim() || id.trim() }
    })
}

function parseShowcasePlates(
  raw: unknown,
  gates: CameraGateConfig[]
): ShowcasePlateConfig[] {
  const str = typeof raw === 'string' ? raw.trim() : ''
  if (str) {
    // Format: PROVINCE|PLATE|GATE|CATEGORY|DIRECTION;...
    const parsed = str
      .split(';')
      .map((entry) => entry.trim())
      .filter(Boolean)
      .map((entry) => {
        const [province, plate, gate, category, dir] = entry.split('|').map((s) => s.trim())
        return {
          province: province || 'LK',
          plate: plate || 'XXX-0000',
          gate: gate || gates[0]?.name || 'Campus Gate',
          category: category || 'Authorized Pass Format',
          direction: (dir?.toUpperCase() === 'EXIT' ? 'EXIT' : 'ENTRY') as 'ENTRY' | 'EXIT',
        }
      })
    if (parsed.length > 0) return parsed
  }

  // Neutral format masks generated dynamically from configured gates (zero hardcoded real plates)
  return gates.map((g, idx) => ({
    province: 'LK',
    plate: `AAA-000${idx + 1}`,
    gate: g.name,
    category: 'Optical Format Verification',
    direction: idx % 2 === 0 ? 'ENTRY' : 'EXIT',
  }))
}

const CAMERA_GATES = parseGates(env.VITE_CAMERA_GATES)

export const APP_CONFIG = {
  apiBaseUrl: cleanUrl(env.VITE_API_BASE, 'http://127.0.0.1:8000'),
  edgeBaseUrl: cleanUrl(env.VITE_EDGE_BASE, '/edge'),
  edgeVideoUrl:
    (env.VITE_EDGE_VIDEO_URL as string | undefined)?.trim() ||
    `${cleanUrl(env.VITE_EDGE_BASE, '/edge')}/video_feed`,
  pollIntervalMs: Math.max(1000, Number(env.VITE_POLL_INTERVAL_MS || 2500)),
  institutionName:
    (env.VITE_INSTITUTION_NAME as string | undefined)?.trim() || 'University of Colombo',
  institutionNameLocal:
    (env.VITE_INSTITUTION_NAME_SI as string | undefined)?.trim() || 'කොළඹ විශ්වවිද්‍යාලය',
  institutionUnit:
    (env.VITE_INSTITUTION_UNIT as string | undefined)?.trim() ||
    'Campus Security & Autonomous Gate Directorate',
  adminEmailPlaceholder:
    (env.VITE_ADMIN_EMAIL_PLACEHOLDER as string | undefined)?.trim() ||
    'administrator@institution.edu',
  pipelineTag: (env.VITE_PIPELINE_TAG as string | undefined)?.trim() || 'Edge AI ANPR',
  modelStackLabel: (env.VITE_MODEL_STACK_LABEL as string | undefined)?.trim() || 'YOLO + OCR',
  authProtocolLabel: (env.VITE_AUTH_PROTOCOL_LABEL as string | undefined)?.trim() || 'JWT + HTTPS',
  cameraGates: CAMERA_GATES,
  showcasePlates: parseShowcasePlates(env.VITE_SHOWCASE_PLATES, CAMERA_GATES),
} as const