import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  Gauge,
  Moon,
  Play,
  RefreshCw,
  Shield,
  Sun,
  Trash2,
  Zap,
} from 'lucide-react';
import { api } from './api';
import type {
  BenchmarkResult,
  MetricsSummary,
  ProviderStatus,
  RequestTrace,
  TenantStatus,
} from './types';

type TabKey = 'overview' | 'playground' | 'providers' | 'traces' | 'governance' | 'benchmarks';

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [tab, setTab] = useState<TabKey>('overview');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [summary, setSummary] = useState<MetricsSummary | null>(null);
  const [providers, setProviders] = useState<ProviderStatus[]>([]);
  const [traces, setTraces] = useState<RequestTrace[]>([]);
  const [tenants, setTenants] = useState<TenantStatus[]>([]);
  const [selectedTrace, setSelectedTrace] = useState<RequestTrace | null>(null);

  // Playground state
  const [prompt, setPrompt] = useState(
    'Prove step-by-step why token bucket rate limiting handles traffic bursts better than fixed windows, and contact ops@acme.io if errors exceed 1%.'
  );
  const [strategy, setStrategy] = useState('balanced');
  const [modelOverride, setModelOverride] = useState('auto');
  const [bypassCache, setBypassCache] = useState(false);
  const [redactPii, setRedactPii] = useState(true);
  const [sending, setSending] = useState(false);
  const [playgroundRes, setPlaygroundRes] = useState<Record<string, unknown> | null>(null);

  // Benchmark state
  const [benchRunning, setBenchRunning] = useState(false);
  const [benchResult, setBenchResult] = useState<BenchmarkResult | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const refreshAll = useCallback(async () => {
    try {
      setError(null);
      const [s, p, t, tn] = await Promise.all([
        api.getSummary(),
        api.getProviders(),
        api.getTraces(40),
        api.getTenants(),
      ]);
      setSummary(s);
      setProviders(p.providers);
      setTraces(t.traces);
      setTenants(tn.tenants);
      if (!selectedTrace && t.traces.length > 0) {
        setSelectedTrace(t.traces[0]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to fetch gateway telemetry');
    } finally {
      setLoading(false);
    }
  }, [selectedTrace]);

  useEffect(() => {
    void refreshAll();
    const timer = window.setInterval(() => void refreshAll(), 5000);
    return () => window.clearInterval(timer);
  }, [refreshAll]);

  const handleSendPrompt = async () => {
    if (!prompt.trim()) return;
    setSending(true);
    setError(null);
    try {
      const res = await api.sendCompletion({
        model: modelOverride,
        routing_strategy: strategy,
        prompt,
        bypass_cache: bypassCache,
        redact_pii: redactPii,
      });
      setPlaygroundRes(res);
      await refreshAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed');
    } finally {
      setSending(false);
    }
  };

  const handleProviderPatch = async (
    id: string,
    patch: Parameters<typeof api.patchProvider>[1]
  ) => {
    try {
      setError(null);
      await api.patchProvider(id, patch);
      await refreshAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to update provider');
    }
  };

  const handleRunBenchmark = async () => {
    setBenchRunning(true);
    setError(null);
    try {
      const res = await api.runBenchmark(50);
      setBenchResult(res);
      await refreshAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Benchmark failed');
    } finally {
      setBenchRunning(false);
    }
  };

  const maxSeriesLat = Math.max(10, ...(summary?.latency_series.map((d) => d.latency_ms) ?? [10]));

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Zap size={19} />
          </div>
          <div>
            <h1>LLMRouter Gateway</h1>
            <p>Multi-objective routing, semantic cache, circuit breakers &amp; PII guard</p>
          </div>
        </div>
        <div className="controls-row">
          <span className="badge info mono">
            {providers.filter((p) => p.enabled && p.circuit_state !== 'open').length}/{providers.length} providers healthy
          </span>
          <button className="btn" onClick={() => void refreshAll()} title="Refresh telemetry">
            <RefreshCw size={14} /> Refresh
          </button>
          <button
            className="btn"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
            {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>
      </header>

      <nav className="tabs" role="tablist">
        {(
          [
            ['overview', 'Overview', Activity],
            ['playground', 'Routing Playground', Play],
            ['providers', 'Providers & Circuits', Cpu],
            ['traces', 'Request Traces', Database],
            ['governance', 'Cache & Budgets', Shield],
            ['benchmarks', 'Benchmarks', Gauge],
          ] as const
        ).map(([key, label, Icon]) => (
          <button
            key={key}
            role="tab"
            aria-selected={tab === key}
            className={`tab-btn ${tab === key ? 'active' : ''}`}
            onClick={() => setTab(key)}
          >
            <Icon size={14} /> {label}
          </button>
        ))}
      </nav>

      {error && <div className="alert-err">{error}</div>}

      {loading && !summary ? (
        <div className="card empty-state">Connecting to LLMRouter gateway...</div>
      ) : (
        <>
          {tab === 'overview' && summary && (
            <>
              <div className="kpi-grid">
                <div className="card">
                  <div className="kpi-label">Total Requests</div>
                  <div className="kpi-val">{summary.total_requests}</div>
                  <div className="kpi-sub">
                    {summary.error_count} errors ({summary.error_rate_pct}%) · {summary.fallback_count} fallbacks
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">Semantic Cache Hit Rate</div>
                  <div className="kpi-val">{summary.cache_hit_rate_pct}%</div>
                  <div className="kpi-sub">
                    {summary.cache_hits} hits · {summary.cache.entries} cached entries
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">P95 End-to-End Latency</div>
                  <div className="kpi-val">{summary.p95_latency_ms} ms</div>
                  <div className="kpi-sub">
                    Avg {summary.avg_latency_ms} ms · Gateway overhead {summary.avg_overhead_ms} ms
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">Cost Saved vs Reasoning Baseline</div>
                  <div className="kpi-val">${summary.cost_saved_usd.toFixed(5)}</div>
                  <div className="kpi-sub">
                    Spend ${summary.total_cost_usd.toFixed(5)} · {summary.pii_redacted_entities} PII redacted
                  </div>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="section-title">
                    <span>Recent Latency Stream (ms)</span>
                    <span className="badge info">Green = Cache Hit</span>
                  </div>
                  {summary.latency_series.length === 0 ? (
                    <div className="empty-state">
                      No requests recorded yet. Send a prompt in Routing Playground or run Benchmarks.
                    </div>
                  ) : (
                    <div className="bar-chart" aria-label="Latency stream chart">
                      {summary.latency_series.map((pt) => {
                        const h = Math.max(8, Math.round((pt.latency_ms / maxSeriesLat) * 100));
                        return (
                          <div
                            key={pt.id}
                            className={`bar-col ${pt.cache_hit ? 'hit' : ''}`}
                            style={{ height: `${h}%` }}
                            title={`${pt.provider} | ${pt.latency_ms}ms | overhead ${pt.overhead_ms}ms`}
                          />
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="card">
                  <div className="section-title">
                    <span>Traffic Distribution by Provider</span>
                  </div>
                  {summary.by_provider.length === 0 ? (
                    <div className="empty-state">No provider traffic recorded yet.</div>
                  ) : (
                    <table>
                      <thead>
                        <tr>
                          <th>Provider</th>
                          <th>Requests</th>
                          <th>Avg Latency</th>
                          <th>Cost (USD)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {summary.by_provider.map((row) => (
                          <tr key={row.provider}>
                            <td className="mono">{row.provider}</td>
                            <td className="mono">{row.requests}</td>
                            <td className="mono">{row.avg_latency_ms} ms</td>
                            <td className="mono">${row.cost_usd.toFixed(6)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>
            </>
          )}

          {tab === 'playground' && (
            <div className="grid-2">
              <div className="card">
                <div className="section-title">
                  <span>Live Gateway Request Builder</span>
                  <span className="badge info">OpenAI /v1/chat/completions</span>
                </div>
                <div style={{ display: 'grid', gap: 12 }}>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                    <label style={{ display: 'grid', gap: 4, fontSize: 12 }}>
                      Routing Strategy
                      <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                        <option value="balanced">balanced (Complexity + Cost + Latency)</option>
                        <option value="cost">cost (Minimize $/1M tokens)</option>
                        <option value="latency">latency (EWMA fastest)</option>
                        <option value="quality">quality (Highest tier)</option>
                      </select>
                    </label>
                    <label style={{ display: 'grid', gap: 4, fontSize: 12 }}>
                      Model Selector
                      <select value={modelOverride} onChange={(e) => setModelOverride(e.target.value)}>
                        <option value="auto">auto (Router decides)</option>
                        {providers.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.id} ({p.tier})
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <label style={{ display: 'grid', gap: 4, fontSize: 12 }}>
                    User Prompt
                    <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} />
                  </label>
                  <div className="controls-row">
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={redactPii}
                        onChange={(e) => setRedactPii(e.target.checked)}
                      />
                      Redact PII
                    </label>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={bypassCache}
                        onChange={(e) => setBypassCache(e.target.checked)}
                      />
                      Bypass semantic cache
                    </label>
                    <button className="btn primary" onClick={() => void handleSendPrompt()} disabled={sending}>
                      <Play size={14} /> {sending ? 'Dispatching...' : 'Send Request'}
                    </button>
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="section-title">
                  <span>Gateway Response &amp; Routing Telemetry</span>
                </div>
                {!playgroundRes ? (
                  <div className="empty-state">
                    Submit a prompt to inspect chosen model, complexity score, PII count, and cost savings.
                  </div>
                ) : (
                  <pre
                    className="mono"
                    style={{
                      margin: 0,
                      fontSize: 12,
                      whiteSpace: 'pre-wrap',
                      background: 'var(--surface-2)',
                      padding: 12,
                      borderRadius: 8,
                      maxHeight: 360,
                      overflow: 'auto',
                    }}
                  >
                    {JSON.stringify(playgroundRes, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          )}

          {tab === 'providers' && (
            <div className="card">
              <div className="section-title">
                <span>Provider Catalog, Circuit Breakers &amp; Fault Injection</span>
                <span className="badge warn">OfflineSim models marked as simulated</span>
              </div>
              <div style={{ overflowX: 'auto' }}>
                <table>
                  <thead>
                    <tr>
                      <th>Provider</th>
                      <th>Type / Tier</th>
                      <th>Circuit</th>
                      <th>EWMA Lat</th>
                      <th>Price / 1M (In/Out)</th>
                      <th>Fault Rate</th>
                      <th>Controls</th>
                    </tr>
                  </thead>
                  <tbody>
                    {providers.map((p) => (
                      <tr key={p.id}>
                        <td>
                          <div className="mono" style={{ fontWeight: 600 }}>{p.id}</div>
                          <div style={{ fontSize: 11, color: 'var(--muted)' }}>{p.display_name}</div>
                        </td>
                        <td>
                          <span className="badge info">{p.tier}</span>{' '}
                          <span style={{ fontSize: 12, color: 'var(--muted)' }}>{p.provider_type}</span>
                        </td>
                        <td>
                          <span
                            className={`badge ${
                              p.circuit_state === 'closed'
                                ? 'ok'
                                : p.circuit_state === 'half_open'
                                ? 'warn'
                                : 'err'
                            }`}
                          >
                            {p.circuit_state.toUpperCase()}
                          </span>
                        </td>
                        <td className="mono">{p.ewma_latency_ms} ms</td>
                        <td className="mono">
                          ${p.input_cost_per_1m.toFixed(2)} / ${p.output_cost_per_1m.toFixed(2)}
                        </td>
                        <td className="mono">{Math.round(p.simulate_failure_rate * 100)}%</td>
                        <td>
                          <div className="controls-row">
                            <button
                              className="btn"
                              onClick={() => void handleProviderPatch(p.id, { enabled: !p.enabled })}
                            >
                              {p.enabled ? 'Disable' : 'Enable'}
                            </button>
                            <button
                              className="btn"
                              onClick={() =>
                                void handleProviderPatch(p.id, {
                                  simulate_failure_rate: p.simulate_failure_rate > 0 ? 0.0 : 1.0,
                                })
                              }
                            >
                              {p.simulate_failure_rate > 0 ? 'Clear Fault' : 'Inject 100% Fault'}
                            </button>
                            <button
                              className="btn"
                              onClick={() =>
                                void handleProviderPatch(p.id, {
                                  circuit_action: p.circuit_state === 'open' ? 'reset' : 'trip',
                                })
                              }
                            >
                              {p.circuit_state === 'open' ? 'Reset CB' : 'Trip CB'}
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === 'traces' && (
            <div className="grid-2">
              <div className="card" style={{ overflowX: 'auto' }}>
                <div className="section-title">
                  <span>Recent Request Traces ({traces.length})</span>
                </div>
                {traces.length === 0 ? (
                  <div className="empty-state">No traces captured yet.</div>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Provider</th>
                        <th>Status</th>
                        <th>Cache</th>
                        <th>Latency</th>
                        <th>Cost</th>
                      </tr>
                    </thead>
                    <tbody>
                      {traces.map((tr) => (
                        <tr
                          key={tr.request_id}
                          className="clickable"
                          onClick={() => setSelectedTrace(tr)}
                        >
                          <td className="mono">{tr.request_id.slice(-8)}</td>
                          <td className="mono">{tr.selected_provider}</td>
                          <td>
                            <span className={`badge ${tr.status_code < 400 ? 'ok' : 'err'}`}>
                              {tr.status_code}
                            </span>
                          </td>
                          <td>{tr.cache_hit ? tr.cache_layer : 'miss'}</td>
                          <td className="mono">{tr.total_latency_ms} ms</td>
                          <td className="mono">${tr.cost_usd.toFixed(6)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div className="card">
                <div className="section-title">
                  <span>Span Waterfall</span>
                  {selectedTrace && <span className="mono" style={{ fontSize: 12 }}>{selectedTrace.request_id}</span>}
                </div>
                {!selectedTrace ? (
                  <div className="empty-state">Select a trace on the left to inspect its spans.</div>
                ) : (
                  <div>
                    <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 12 }}>
                      Strategy: <strong>{selectedTrace.strategy}</strong> · Complexity:{' '}
                      <strong>{selectedTrace.complexity_score}</strong> · PII Redacted:{' '}
                      <strong>{selectedTrace.pii_redacted_count}</strong> · Fallbacks:{' '}
                      <strong>{selectedTrace.fallback_count}</strong>
                    </div>
                    {selectedTrace.spans.map((sp, idx) => {
                      const total = Math.max(0.1, selectedTrace.total_latency_ms);
                      const leftPct = Math.min(95, (sp.start_ms / total) * 100);
                      const widthPct = Math.max(3, Math.min(100 - leftPct, (sp.duration_ms / total) * 100));
                      return (
                        <div className="span-row" key={`${sp.name}-${idx}`}>
                          <span className="mono">{sp.name}</span>
                          <div className="span-track">
                            <div
                              className={`span-fill ${sp.status === 'hit' ? 'hit' : sp.status === 'error' ? 'error' : ''}`}
                              style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                            />
                          </div>
                          <span className="mono">{sp.duration_ms}ms</span>
                          <span className={`badge ${sp.status === 'error' ? 'err' : sp.status === 'hit' ? 'ok' : 'info'}`}>
                            {sp.status}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {tab === 'governance' && summary && (
            <div className="grid-2">
              <div className="card">
                <div className="section-title">
                  <span>Semantic Cache Inspector</span>
                  <button
                    className="btn"
                    onClick={() => void api.clearCache().then(() => refreshAll())}
                  >
                    <Trash2 size={14} /> Flush Cache
                  </button>
                </div>
                <div style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 12 }}>
                  Exact hits: <strong>{summary.cache.exact_hits}</strong> · Semantic hits:{' '}
                  <strong>{summary.cache.semantic_hits}</strong> · Similarity threshold:{' '}
                  <strong>{summary.cache.similarity_threshold}</strong>
                </div>
                {summary.cache.items.length === 0 ? (
                  <div className="empty-state">Semantic cache is currently empty.</div>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th>Prompt Preview</th>
                        <th>Model</th>
                        <th>Hits</th>
                        <th>TTL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {summary.cache.items.map((item, idx) => (
                        <tr key={idx}>
                          <td>{item.preview}</td>
                          <td className="mono">{item.model}</td>
                          <td className="mono">{item.hits}</td>
                          <td className="mono">{item.ttl_remaining_s}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              <div className="card">
                <div className="section-title">
                  <span>Tenant Rate Limits &amp; Daily Budgets</span>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Tenant Key</th>
                      <th>RPM / TPM</th>
                      <th>Spend / Limit</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tenants.map((t) => (
                      <tr key={t.tenant_id}>
                        <td className="mono">{t.tenant_id}</td>
                        <td className="mono">
                          {t.rpm_limit} / {t.tpm_limit.toLocaleString()}
                        </td>
                        <td className="mono">
                          ${t.spent_usd.toFixed(5)} / ${t.daily_limit_usd.toFixed(2)} ({t.utilization_pct}%)
                        </td>
                        <td>
                          <span className={`badge ${t.exceeded ? 'err' : t.warning ? 'warn' : 'ok'}`}>
                            {t.exceeded ? 'EXCEEDED' : t.warning ? 'WARNING' : 'OK'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {tab === 'benchmarks' && (
            <div className="card">
              <div className="section-title">
                <span>Live Gateway Performance &amp; Cost-Savings Benchmark</span>
                <button
                  className="btn primary"
                  onClick={() => void handleRunBenchmark()}
                  disabled={benchRunning}
                >
                  <Gauge size={14} /> {benchRunning ? 'Running 50 iterations...' : 'Run Live Benchmark'}
                </button>
              </div>
              <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
                Executes 50 multi-complexity completion calls (bypassing cache) followed by repeated
                semantic cache hits against the local simulated upstream providers to measure real
                in-process gateway overhead and cost savings.
              </p>
              {!benchResult ? (
                <div className="empty-state">
                  Click &ldquo;Run Live Benchmark&rdquo; to execute a reproducible local measurement.
                </div>
              ) : (
                <div className="kpi-grid">
                  <div className="card">
                    <div className="kpi-label">Gateway Overhead P50 / P95</div>
                    <div className="kpi-val">
                      {benchResult.gateway_overhead_p50_ms} / {benchResult.gateway_overhead_p95_ms} ms
                    </div>
                    <div className="kpi-sub">{benchResult.iterations} measured iterations</div>
                  </div>
                  <div className="card">
                    <div className="kpi-label">Semantic Cache Speedup</div>
                    <div className="kpi-val">{benchResult.cache_speedup_factor}x</div>
                    <div className="kpi-sub">
                      Hit {benchResult.cache_hit_avg_ms} ms vs Miss {benchResult.end_to_end_miss_avg_ms} ms
                    </div>
                  </div>
                  <div className="card">
                    <div className="kpi-label">Routing Cost Savings</div>
                    <div className="kpi-val">{benchResult.cost_savings_pct}%</div>
                    <div className="kpi-sub">
                      Routed ${benchResult.routed_cost_usd} vs Baseline ${benchResult.baseline_cost_usd}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
