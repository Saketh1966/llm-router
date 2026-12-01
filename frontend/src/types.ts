export interface TraceSpan {
  name: string;
  start_ms: number;
  duration_ms: number;
  status: 'ok' | 'skipped' | 'error' | 'hit';
  attributes: Record<string, unknown>;
}

export interface RequestTrace {
  request_id: string;
  timestamp: number;
  tenant_id: string;
  requested_model: string;
  selected_provider: string;
  selected_model: string;
  strategy: string;
  status_code: number;
  cache_hit: boolean;
  cache_layer: string;
  fallback_count: number;
  pii_redacted_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  baseline_cost_usd: number;
  gateway_overhead_ms: number;
  total_latency_ms: number;
  complexity_score: number;
  is_simulated: boolean;
  error_message?: string | null;
  spans: TraceSpan[];
}

export interface ProviderStatus {
  id: string;
  display_name: string;
  provider_type: string;
  model_name: string;
  tier: string;
  enabled: boolean;
  quality_score: number;
  ewma_latency_ms: number;
  input_cost_per_1m: number;
  output_cost_per_1m: number;
  max_context_tokens: number;
  has_api_key: boolean;
  circuit_state: 'closed' | 'open' | 'half_open';
  consecutive_failures: number;
  total_failures: number;
  total_successes: number;
  cooldown_remaining_s: number;
  simulate_failure_rate: number;
  simulate_extra_latency_ms: number;
}

export interface TenantStatus {
  tenant_id: string;
  rpm_limit: number;
  tpm_limit: number;
  daily_limit_usd: number;
  spent_usd: number;
  remaining_usd: number;
  utilization_pct: number;
  warning: boolean;
  exceeded: boolean;
}

export interface CacheStats {
  entries: number;
  max_entries: number;
  similarity_threshold: number;
  ttl_seconds: number;
  total_lookups: number;
  exact_hits: number;
  semantic_hits: number;
  hit_rate_pct: number;
  items: { preview: string; hits: number; model: string; ttl_remaining_s: number }[];
}

export interface MetricsSummary {
  total_requests: number;
  error_count: number;
  error_rate_pct: number;
  cache_hits: number;
  cache_hit_rate_pct: number;
  total_tokens: number;
  total_cost_usd: number;
  baseline_cost_usd: number;
  cost_saved_usd: number;
  pii_redacted_entities: number;
  fallback_count: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  avg_overhead_ms: number;
  by_provider: { provider: string; requests: number; errors: number; cost_usd: number; avg_latency_ms: number }[];
  latency_series: { id: string; latency_ms: number; overhead_ms: number; cost_usd: number; provider: string; cache_hit: boolean }[];
  cache: CacheStats;
}

export interface BenchmarkResult {
  iterations: number;
  is_simulated_upstream: boolean;
  gateway_overhead_p50_ms: number;
  gateway_overhead_p95_ms: number;
  end_to_end_miss_avg_ms: number;
  cache_hit_avg_ms: number;
  cache_speedup_factor: number;
  routed_cost_usd: number;
  baseline_cost_usd: number;
  cost_savings_pct: number;
}
