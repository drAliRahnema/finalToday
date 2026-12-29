import type {
  ConfigInfo,
  DatasetItem,
  DatasetList,
  Evidence,
  Findings,
  HealthInfo,
  JobDetail,
  JobSummary,
  MethodInfo,
  ModelInfo,
  RunCreated,
  RunRequest,
} from '../types';

const API_BASE = String(import.meta.env.VITE_API_URL || '').replace(/\/$/, '');

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (typeof d === 'string') return d;
        if (d && typeof d === 'object' && 'msg' in d) {
          const rec = d as Record<string, unknown>;
          const loc = Array.isArray(rec.loc) ? rec.loc.join('.') : '';
          return `${loc ? `${loc}: ` : ''}${String(rec.msg)}`;
        }
        return JSON.stringify(d);
      })
      .join('; ');
  }
  if (detail && typeof detail === 'object') return JSON.stringify(detail);
  return '';
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
      ...init,
    });
  } catch (err) {
    throw new ApiError(err instanceof Error ? err.message : 'network error', 0);
  }
  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      const detail = formatDetail(body.detail);
      if (detail) message = detail;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new ApiError(message, res.status);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  base: API_BASE,
  health: () => request<HealthInfo>('/api/health'),
  config: () => request<ConfigInfo>('/api/config'),
  models: () => request<ModelInfo[]>('/api/models'),
  unloadModels: (modelId?: string) =>
    request<{ unloaded: string[]; loaded: string[] }>(
      `/api/models/unload${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''}`,
      { method: 'POST' },
    ),
  methods: (signal?: AbortSignal) => request<MethodInfo[]>('/api/methods', { signal }),
  datasets: (signal?: AbortSignal) => request<DatasetList>('/api/datasets', { signal }),
  datasetItem: (id: number) => request<DatasetItem>(`/api/datasets/${id}`),
  evidence: (signal: AbortSignal) => request<Evidence>('/api/evidence', { signal, cache: 'no-store' }),
  findings: (force = false) => request<Findings>(`/api/findings${force ? '?force=true' : ''}`),
  createRun: (body: RunRequest) =>
    request<RunCreated>('/api/runs', { method: 'POST', body: JSON.stringify(body) }),
  listRuns: (limit = 100, signal?: AbortSignal) => request<JobSummary[]>(`/api/runs?limit=${limit}`, { signal, cache: 'no-store' }),
  getRun: (id: string) => request<JobDetail>(`/api/runs/${id}`),
  cancelRun: (id: string) => request<{ action: string; job: JobDetail }>(`/api/runs/${id}/cancel`, { method: 'POST' }),
  deleteRun: (id: string) => request<{ action: string; id?: string }>(`/api/runs/${id}`, { method: 'DELETE' }),
  eventsUrl: (id: string) => `${API_BASE}/api/runs/${id}/events`,
};
