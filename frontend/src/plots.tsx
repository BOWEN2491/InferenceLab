/** Lightweight SVG plots for the live ledger and timing spans. */

import type { AggregatePoint } from './evidence-data.ts';

const SERIES = [
  ['queue', 'Queue', 'var(--amber)'], ['active', 'Active leases', 'var(--blue)'],
  ['quarantined', 'Quarantined', 'var(--red)'],
] as const;

export function LedgerPlot({ points, cursor }: { points: AggregatePoint[]; cursor?: number }) {
  if (!points.length) return <div className="plot-empty">Waiting for ledger observations</div>;
  const first = points[0].at;
  const duration = Math.max(0.01, points.at(-1)!.at - first);
  const peak = Math.max(2, ...points.map(point => Math.max(point.queue, point.active, point.quarantined)));
  const x = (at: number) => 34 + 666 * (at - first) / duration;
  const y = (value: number) => 81 - 63 * value / peak;
  return <div className="ledger-plot">
    <svg viewBox="0 0 720 111" role="img" aria-label="Observed queue, active and quarantined leases over time">
      {[0, peak / 2, peak].map(value => <g key={value}>
        <line x1="34" x2="700" y1={y(value)} y2={y(value)} className="plot-grid"/>
        <text x="24" y={y(value) + 4} textAnchor="end">{value}</text>
      </g>)}
      {SERIES.map(([field, title, color]) => <path key={title} fill="none" vectorEffect="non-scaling-stroke"
        stroke={color} strokeWidth="2" d={points.map((point, index) => index
          ? 'H ' + x(point.at) + ' V ' + y(point[field])
          : 'M ' + x(point.at) + ' ' + y(point[field])).join(' ')}/>)}
      {cursor !== undefined && <line x1={x(cursor)} x2={x(cursor)} y1="14" y2="89" className="plot-cursor"/>}
      <text x="34" y="105">0 s</text>
      <text x="700" y="105" textAnchor="end">{duration.toFixed(2)} s</text>
    </svg>
    <div className="chart-legend">{SERIES.map(([, title, color]) => <span key={title}>
      <i style={{ background: color }}/>{title}
    </span>)}</div>
  </div>;
}
