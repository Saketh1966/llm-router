import type {
  BenchmarkResult,
  MetricsSummary,
  ProviderStatus,
  RequestTrace,
  TenantStatus,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const msg = body?.error?.message || body?.detail || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getSummary: () => requestJson<MetricsSummary>('/api/v1/metrics/summary'),
  getTraces: (limit = 40) => requestJson<{ traces: RequestTrace[] }>(`/api/v1/traces?limit=${limit}`),
  getProviders: () => requestJson<{ providers: ProviderStatus[] }>('/api/v1/providers'),
  patchProvider: (
    id: string,
    body: {
      enabled?: boolean;
      simulate_failure_rate?: number;
      simulate_extra_latency_ms?: number;
      circuit_action?: 'reset' | 'trip';
    }
  ) =>
    requestJson<{ provider: ProviderStatus }>(`/api/v1/providers/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  clearCache: () => requestJson<{ cleared: number }>('/api/v1/cache', { method: 'DELETE' }),
  getTenants: () => requestJson<{ tenants: TenantStatus[] }>('/api/v1/tenants'),
  updateTenant: (
    tenantId: string,
    body: { rpm_limit: number; tpm_limit: number; daily_budget_usd: number }
  ) =>
    requestJson<{ status: string }>(`/api/v1/tenants/${encodeURIComponent(tenantId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  sendCompletion: (body: {
    model: string;
    routing_strategy: string;
    prompt: string;
    bypass_cache: boolean;
    redact_pii: boolean;
  }) =>
    requestJson<Record<string, unknown>>('/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer sk-demo-local',
      },
      body: JSON.stringify({
        model: body.model,
        routing_strategy: body.routing_strategy,
        bypass_cache: body.bypass_cache,
        redact_pii: body.redact_pii,
        messages: [{ role: 'user', content: body.prompt }],
      }),
    }),
  runBenchmark: (iterations = 50) =>
    requestJson<BenchmarkResult>('/api/v1/benchmarks/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ iterations, warmup_iterations: 5 }),
    }),
};
