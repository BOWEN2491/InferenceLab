/** Evidence workspace binds claims and charts to explicit research scope and denominators. */

import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { EvidenceBundle, PairedMetric } from './evidence-data.ts';

const STUDIES = {
  benchmark: { name: 'Inference benchmarking', phase: 'Phase B', source: 'Measured GPU', n: '1,227',
    env: 'Cloud A40 · vLLM / SGLang · Qwen3',
    question: 'How do input size, output size, concurrency and cache affect model serving?',
    work: 'Matched and controlled benchmark workloads E01–E05 including R3.5.', metric: 'Successful formal real-model measurements.',
    control: 'Use each experiment’s own pairing and eligibility rules.',
    finding: 'The Phase B benchmark evidence tracks input, output, concurrency and prefix-cache conditions.',
    limit: 'Engine, model and workload scope differ by experiment. Repeated measurements are phase-specific.' },
  gateway: { name: 'Gateway performance', phase: 'C4', source: 'Measured GPU + CPU mechanism',
    n: '224', env: 'Pinned vLLM and Qwen3-4B on A40; separate Linux loopback mechanism fixture',
    question: 'Where does streaming latency accumulate when the gateway relays the first content?',
    work: 'Direct and proxied requests, plus a controlled localhost TCP_NODELAY reproduction.',
    metric: 'First upstream content to client; 224 successful formal GPU requests.',
    control: 'The controlled TCP mechanism reproduction holds the fixture fixed.',
    finding: 'TCP_NODELAY changed the controlled loopback first-content forwarding from about 41.7 ms to 0.033–0.039 ms.',
    limit: 'C4 and C5 GPU measurements do not form a matched causal TCP comparison.' },
  capacity: { name: 'Capacity and queueing', phase: 'C3', source: 'Measured CPU Mock', n: '3,240',
    env: 'Local two-slot CPU Mock pool',
    question: 'How does bounded FIFO admission behave around a measured saturation bracket?',
    work: 'Open-loop calibration, steady and overload/recovery windows. Bench replay uses recorded state changes.',
    metric: 'Scheduled arrivals, queue depth, and active or isolated lease counts.',
    control: 'Compare matched load definitions and keep calibration and holdout roles separate.',
    finding: 'The measured CPU Mock lossless/overloaded bracket was 20–26 requests/s.',
    limit: 'Simulation accuracy remains unaccepted. Captured aggregate state does not identify requests.' },
  routing: { name: 'Multi-replica routing', phase: 'C5', source: 'Measured GPU', n: '1,766',
    env: 'Dual independent A40 replicas · fixed vLLM/Qwen3-4B',
    question: 'Does token-aware routing improve outcomes against occupancy and rotation baselines?',
    work: 'Independent replicas, matched arrival schedules, nine paired GPU blocks and recovery probes.',
    metric: '1,766 successful holdout requests; 178 queue expiries and 72 warmups accounted separately.',
    control: 'Matched least-occupancy repeats establish the empirical null envelope.',
    finding: 'Routing superiority remained inconclusive across measured strata.',
    limit: 'A worker slot is gateway occupancy, with no GPU utilization inference.' },
  cache: { name: 'Cache affinity', phase: 'C6', source: 'Measured GPU', n: '1,098',
    env: 'Dual A40 · cache enabled · fixed vLLM/Qwen3-4B',
    question: 'Do bounded locality hints improve latency when worker cache evidence is available?',
    work: 'Six held-out blocks under uniform and hotspot skew, with matched least-occupancy controls.',
    metric: '1,098 holdout successes; 36 warmup requests separate.',
    control: 'The two baseline arms establish the frozen null envelope.',
    finding: 'Resident prefix qualification was observed. End-to-end affinity benefit remained inconclusive.',
    limit: 'Historic request rows may carry verified cached-token counts. Cache hints and full state history are outside coverage.' },
  reliability: { name: 'Reliability and recovery', phase: 'C1–C7', source: 'CPU Mock + measured GPU', n: 'Separate',
    env: 'CPU Mock lifecycle scripts; previous isolated GPU holdouts',
    question: 'Can the gateway quarantine work until trustworthy termination and generation recovery are observed?',
    work: 'Scripted disconnect, stop acceptance, worker drain and replacement, plus historic read-only evidence.',
    metric: 'Client outcome, execution termination and measurement validity are distinct.',
    control: 'Generation and lease identity gate release; stale evidence cannot settle a new generation.',
    finding: 'The CPU recording captures a quarantined slot until the replacement generation qualifies.',
    limit: 'Physical GPU cancellation latency remains unknown.' },
  telemetry: { name: 'Telemetry overhead', phase: 'C7', source: 'Measured CPU Mock', n: '57,599 / 57,600',
    env: 'Windows native · Python 3.12 · two CPU Mock workers',
    question: 'What changes when live telemetry is enabled under matched CPU load?',
    work: '48 valid runs, four arms, two loads and six matched blocks per load.',
    metric: 'Successful CPU Mock requests / scheduled arrivals. TTFC and E2E start at planned arrival.',
    control: 'A′−A max absolute difference. The full 95% paired bootstrap interval must clear the envelope.',
    finding: 'L1 sampled peak working set increased by approximately 2.20 MiB with a subscriber and scraper.',
    limit: 'The remaining contrasts were inconclusive. This Windows CPU result does not establish equivalence or predict GPU overhead.' },
} as const;
type Study = keyof typeof STUDIES;

const METRICS: Record<string, [string, string]> = {
  rss_peak_mib: ['Peak sampled working set', 'MiB'],
  ttfc_p95_ms: ['TTFC p95', 'ms'],
  e2e_p95_ms: ['E2E p95', 'ms'],
  throughput_rps: ['Window throughput', 'requests/s'],
  cpu_ms_per_sent: ['CPU time per sent request', 'ms'],
  ttfc_p50_ms: ['TTFC p50', 'ms'], ttfc_p99_ms: ['TTFC p99', 'ms'],
  e2e_p50_ms: ['E2E p50', 'ms'], e2e_p99_ms: ['E2E p99', 'ms'],
};

function IntervalChart({ metric, units }: { metric: PairedMetric; units: string }) {
  const contrast = ['B-A', 'C-A', 'C-B', 'A-prime-A'];
  const limit = Math.max(0.01, metric.empirical_null_abs_max,
    ...contrast.flatMap(key => (metric.contrasts[key].absolute?.ci95 ?? []).map(Math.abs))) * 1.17;
  const x = (value: number) => 114 + (value / limit + 1) * 244;
  const zero = x(0);
  return <svg className="interval-chart" viewBox="0 0 620 224" role="img"
    aria-label={'Paired 95 percent intervals with empirical null envelope, ' + units}>
    <rect x={x(-metric.empirical_null_abs_max)} y="24" width={x(metric.empirical_null_abs_max) - x(-metric.empirical_null_abs_max)}
      height="157" className="null-area"/>
    <line x1={zero} x2={zero} y1="22" y2="181" className="plot-cursor"/>
    {contrast.map((key, index) => {
      const item = metric.contrasts[key];
      const row = 47 + index * 38;
      const interval = item.absolute?.ci95;
      const color = item.clears_null_envelope ? 'var(--green)' : index === 3 ? 'var(--dim)' : 'var(--blue)';
      return <g key={key}>
        <line x1="114" x2="602" y1={row} y2={row} className="plot-grid"/>
        <text x="16" y={row + 5}>{key.replace('A-prime', 'A′').replace('-', ' − ')}</text>
        {interval && <g stroke={color} strokeWidth="2">
          <line x1={x(interval[0])} x2={x(interval[1])} y1={row} y2={row}/>
          <line x1={x(interval[0])} x2={x(interval[0])} y1={row - 4} y2={row + 4}/>
          <line x1={x(interval[1])} x2={x(interval[1])} y1={row - 4} y2={row + 4}/>
        </g>}
        {item.absolute && <circle cx={x(item.absolute.median)} cy={row} r="4.5" fill={color}/>}
      </g>;
    })}
    {[-limit, -limit / 2, 0, limit / 2, limit].map(value => <text key={value} x={x(value)} y="207" textAnchor="middle">
      {Math.abs(limit) < 0.1 ? value.toFixed(3) : value.toFixed(1)}
    </text>)}
  </svg>;
}

function TelemetryCase({ data }: { data: EvidenceBundle }) {
  const [load, setLoad] = useState('L1');
  const [metric, setMetric] = useState('rss_peak_mib');
  const current = data.c7.paired[load];
  const estimates = current.metrics[metric];
  const [label, unit] = METRICS[metric];
  const retention = data.c7.telemetry[load];
  const format = (value: number | undefined) => value === undefined ? '—' : value.toFixed(3);
  return <section className="panel analytical-panel" aria-label="Telemetry overhead case study">
    <div className="panel-title"><div><span className="section-label">MATCHED BLOCKS</span>
      <h2>{label}</h2></div>
      <div className="inline-controls">
        <select aria-label="Load point" value={load} onChange={event => setLoad(event.target.value)}>
          <option value="L1">L1 · 12.25 req/s</option><option value="L2">L2 · 21.44 req/s</option>
        </select>
        <select aria-label="Paired metric" value={metric} onChange={event => setMetric(event.target.value)}>
          {Object.entries(METRICS).map(([key, [title]]) => <option key={key} value={key}>{title}</option>)}
        </select>
      </div>
    </div>
    <p className="help chart-note">Median paired difference ({unit}) · n = {current.matched_blocks} matched blocks.
      Shaded area is the empirical A′−A envelope of ±{estimates.empirical_null_abs_max.toFixed(3)} {unit}.</p>
    <IntervalChart metric={estimates} units={unit}/>
    <table className="paired-table"><thead><tr><th>Contrast</th><th>Median ({unit})</th>
      <th>95% interval</th><th>Relative median</th><th>Null rule</th></tr></thead>
      <tbody>{Object.entries(estimates.contrasts).map(([key, item]) => <tr key={key}>
        <td className="mono">{key.replace('A-prime', 'A′').replace('-', ' − ')}</td>
        <td>{format(item.absolute?.median)}</td><td>{item.absolute?.ci95?.map(format).join(' to ') ?? '—'}</td>
        <td>{format(item.relative_percent?.median)}%</td>
        <td className={item.clears_null_envelope ? 'green' : 'quiet'}>{item.clears_null_envelope === null
          ? 'Null control' : item.clears_null_envelope ? 'Clears envelope' : 'Inconclusive'}</td>
      </tr>)}</tbody>
    </table>
    <p className="help chart-note">Windows CPU Mock · {data.c7.latency_pairs.toLocaleString()} successful latency pairs across all
      arms. C-arm retention peaked at {retention.peak_ring_entries.toLocaleString()} entries / {(retention.peak_ring_bytes / 1048576).toFixed(2)} MiB.
      The configured byte limit is 4 MiB.</p>
  </section>;
}

const REAL_COUNTS = [
  { phase: 'Phase B', success: 1227 }, { phase: 'C4', success: 224 },
  { phase: 'C5', success: 1766 }, { phase: 'C6', success: 1098 },
];

function ScopeChart() {
  return <section className="panel analytical-panel measure-chart">
    <div className="panel-title"><div><span className="section-label">EVIDENCE DENOMINATORS</span>
      <h2>Formal successful real-model measurements</h2></div><b className="mono green">4,315</b></div>
    <div className="bar-chart" role="img" aria-label="Formal successful measurements by phase: Phase B 1227, C4 224, C5 1766, C6 1098">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={REAL_COUNTS} margin={{ left: 6, right: 18, top: 14, bottom: 7 }}>
          <CartesianGrid stroke="var(--line)" vertical={false}/>
          <XAxis dataKey="phase" tick={{ fill: 'var(--muted)', fontSize: 12 }} stroke="var(--line)"/>
          <YAxis tick={{ fill: 'var(--muted)', fontSize: 12 }} stroke="var(--line)" allowDecimals={false}/>
          <Tooltip cursor={{ fill: 'var(--hover)' }} contentStyle={{ background: 'var(--panel)', borderColor: 'var(--line)' }}/>
          <Bar dataKey="success" name="Successful requests" fill="var(--blue)" isAnimationActive={false} radius={[4, 4, 0, 0]}/>
        </BarChart>
      </ResponsiveContainer>
    </div>
    <p className="help chart-note">Each count uses the applicable phase denominator. Warmups, calibration, Pilot and CPU Mock requests are tracked separately.</p>
  </section>;
}

export function Evidence({ bundle, error }: { bundle: EvidenceBundle | null; error: boolean }) {
  const [selected, setSelected] = useState<Study>('telemetry');
  const study = STUDIES[selected];
  const key = ({ telemetry: 'c7', gateway: 'c4', routing: 'c5', cache: 'c6', capacity: 'c3',
                 reliability: 'recorded', benchmark: '' })[selected];
  const source = bundle?.provenance[key];
  return <main id="main">
    <div className="page-heading"><div><div className="page-context">InferenceLab <span>/</span> Evidence</div>
      <h1>Evidence ledger</h1><p>Trace engineering claims to their workload, comparison rule and coverage.</p></div></div>
    <div className="evidence-metrics panel">
      <div><span>Successful real-model measurements</span><b>4,315</b><small>Phase B · C4 · C5 · C6</small></div>
      <div><span>Formal telemetry runs</span><b>{bundle?.c7.unique_valid_runs ?? '—'}</b><small>CPU Mock · 12 matched blocks</small></div>
      <div><span>Successful CPU Mock study requests</span><b>{bundle?.c7.counts.successful.toLocaleString() ?? '—'}</b>
        <small>{bundle?.c7.counts.scheduled.toLocaleString() ?? '—'} scheduled · {bundle?.c7.classifications.missed_arrival ?? '—'} missed arrival</small></div>
    </div>
    <div className="evidence-grid">
      <nav className="panel research-index" aria-label="Research questions">
        <div className="panel-title"><div><span className="section-label">INDEX</span><h2>Research questions</h2></div></div>
        {Object.entries(STUDIES).map(([key, group]) => <button key={key} aria-current={key === selected ? 'page' : undefined}
          onClick={() => setSelected(key as Study)}><span>{group.name}</span><small>{group.phase}</small></button>)}
      </nav>
      <div className="evidence-content">
        <section className="panel study-summary">
          <div className="panel-title"><div><span className="section-label">{study.phase} · {study.source.toUpperCase()}</span>
            <h2>{study.name}</h2></div><span className="entity-ref mono">{study.n}</span></div>
          <p className="research-question">{study.question}</p>
          <dl className="study-facts"><dt>Environment</dt><dd>{study.env}</dd><dt>Workload</dt><dd>{study.work}</dd>
            <dt>Measurement</dt><dd>{study.metric}</dd><dt>Comparison rule</dt><dd>{study.control}</dd></dl>
          <p className="study-finding">{study.finding}</p><p className="help">{study.limit}</p>
          {source && <details className="provenance"><summary>Source and coverage</summary>
            <dl><dt>Archive reference</dt><dd className="mono">{source.archive_id}</dd>
              <dt>Archive SHA-256</dt><dd className="mono wrap">{source.archive_sha256}</dd>
              <dt>Rows and coverage</dt><dd>{source.rows.toLocaleString()} · {source.coverage}</dd>
              <dt>Projection</dt><dd>{bundle?.transformation}</dd></dl>
          </details>}
        </section>
        {selected === 'telemetry' && bundle && <TelemetryCase data={bundle}/>}
        {selected === 'telemetry' && !bundle && <p className="panel empty-copy">{error ? 'Evidence bundle unavailable.' : 'Loading matched results…'}</p>}
        {selected === 'gateway' && bundle && <section className="panel analytical-panel mechanism"><div className="panel-title"><div>
          <span className="section-label">CONTROLLED LINUX MECHANISM</span><h2>TCP_NODELAY comparison</h2></div></div>
          <div>{[false, true].map(enabled => {
            const runs = bundle.tcp.filter(item => item.nodelay === enabled);
            const places = enabled ? 3 : 2;
            const medians = runs.map(item => item.upstream_to_client_median_ms).sort((a, b) => a - b);
            return <p key={String(enabled)}><b>{medians[0].toFixed(places)}–{medians.at(-1)!.toFixed(places)} ms</b>
              <span>{enabled ? 'With TCP_NODELAY' : 'Without TCP_NODELAY'} · {runs.length} runs</span></p>;
          })}</div>
          <p className="help">Range of run medians, first upstream content to client · {bundle.tcp[0].reused_samples} reused
            requests per run · Linux CPU loopback · {bundle.provenance.tcp.archive_id}.</p>
        </section>}
        <ScopeChart/>
      </div>
    </div>
  </main>;
}
