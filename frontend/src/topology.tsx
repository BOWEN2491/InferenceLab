/** The SVG maps the Gateway's actual path and uses only asserted ledger capacity and route events. */

import type { KeyboardEvent } from 'react';
import { displayRef } from './telemetry.ts';
import type { Ledger, WireEvent } from './telemetry.ts';

export function Topology({ ledger, route, selected, choose, moving }:
{ ledger: Ledger | null; route?: WireEvent; selected?: string; choose: (worker: string) => void; moving: boolean }) {
  const workers = ledger?.workers ?? [];
  const targets = workers.map((_, index) => workers.length === 1 ? 97 : 51 + index * 93);
  const icon = <path d="M1 12h15M11 6l6 6-6 6M0 1v22h23V1H0" fill="none" stroke="currentColor"
    strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round"/>;
  const button = (event: KeyboardEvent<SVGGElement>, worker: string) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      choose(worker);
    }
  };
  return <div className="topology-canvas">
    <svg viewBox="0 0 760 205" role="group" aria-label="Inference topology from admission to worker pool">
      <defs>
        <pattern id="dot-grid" width="17" height="17" patternUnits="userSpaceOnUse">
          <circle cx="1" cy="1" r="0.85" className="grid-dot"/>
        </pattern>
        <marker id="topology-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
          <path d="M0 0l7 3.5L0 7" className="arrow"/>
        </marker>
      </defs>
      <rect width="760" height="205" fill="url(#dot-grid)"/>
      <path d="M148 99h38 M309 99h39" className="connector" markerEnd="url(#topology-arrow)"/>
      {workers.map((worker, index) => {
        const target = route?.data.decision?.selected_worker === worker.worker;
        const path = 'M477 99 C530 99 522 ' + targets[index] + ' 563 ' + targets[index];
        return <g key={worker.worker}>
          <path d={path} className={'connector ' + (target ? 'target' : '')} markerEnd="url(#topology-arrow)"/>
          {target && moving && <path key={route?.cursor} d={path} className="flow-pulse"/>}
        </g>;
      })}
      <g className="top-node" transform="translate(24 66)">
        <rect width="123" height="67" rx="7"/><g transform="translate(12 14)" className="node-icon">{icon}</g>
        <text x="43" y="27" className="node-name">Admission</text>
        <text x="12" y="53" className="node-note">GATEWAY</text>
      </g>
      <g className="top-node queue-node" transform="translate(187 66)">
        <rect width="122" height="67" rx="7"/><path d="M13 19h16m-16 5h16m-16 5h16"
          stroke="currentColor" strokeWidth="1.6" strokeLinecap="round"/>
        <text x="40" y="27" className="node-name">Queue</text>
        <text x="12" y="53" className="node-note">{ledger ? ledger.queue.length + ' WAITING' : 'NOT RECORDED'}</text>
      </g>
      <g className="top-node router-node" transform="translate(349 66)">
        <rect width="128" height="67" rx="7"/><path d="M12 25h9m0 0 11-10m-11 10 11 10"
          stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" fill="none"/>
        <text x="41" y="27" className="node-name">Router</text>
        <text x="12" y="53" className="node-note">{route?.data.decision?.policy ?? 'NOT RECORDED'}</text>
      </g>
      {workers.map((worker, index) => <g key={worker.worker}
        className={'top-node worker-node ' + (worker.worker === selected ? 'selected' : '')}
        transform={'translate(565 ' + (targets[index] - 32) + ')'} tabIndex={0} role="button"
        aria-pressed={worker.worker === selected} aria-label={'Inspect worker ' + (index + 1)}
        onClick={() => choose(worker.worker)} onKeyDown={event => button(event, worker.worker)}>
        <rect width="170" height="64" rx="7"/>
        <circle cx="17" cy="20" r="4" className={'health-dot ' + worker.state}/>
        <text x="29" y="25" className="node-name">Worker {String(index + 1).padStart(2, '0')}</text>
        <text x="13" y="46" className="node-note">{worker.state.toUpperCase()} · {displayRef(worker.generation)}</text>
      </g>)}
      {!workers.length && <text x="652" y="105" textAnchor="middle" className="node-note">WORKERS NOT OBSERVED</text>}
    </svg>
  </div>;
}
