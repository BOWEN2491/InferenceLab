/** Bench composes source-scoped topology, event stream, trends and linked inspectors. */

import { useMemo, useState } from 'react';
import type { EvidenceBundle, GpuPhase } from './evidence-data.ts';
import { AggregateReplay, GpuReplay, ReplayControls, SimulationSummary, usePlayback } from './historical-replay.tsx';
import { EventList, Inspectors, eventWorker, milliseconds, nullable, pretty } from './inspectors.tsx';
import { useLiveTelemetry } from './live-telemetry.ts';
import { LedgerPlot } from './plots.tsx';
import { displayRef, projectRecording, relatedToRequest, requestWorker } from './telemetry.ts';
import type { Projection, WireEvent } from './telemetry.ts';
import { Topology } from './topology.tsx';

type Source = 'live' | 'recorded' | 'c3' | 'simulation' | GpuPhase;
const SOURCES: Record<Source, { label: string; kind: string; coverage: string; className: string }> = {
  live: { label: 'Live CPU Mock', kind: 'Synthetic fixture', coverage: 'Event-complete in observation window', className: 'blue' },
  recorded: { label: 'Recorded CPU Mock', kind: 'Synthetic fixture', coverage: 'Event-complete · scripted fault', className: 'amber' },
  c3: { label: 'C3 measured CPU Mock', kind: 'Historical fixture', coverage: 'Aggregate state only', className: 'amber' },
  simulation: { label: 'C3 simulation', kind: 'Simulated', coverage: 'Summary only', className: 'quiet' },
  c4: { label: 'C4 Gateway performance', kind: 'Measured GPU', coverage: 'Historical request spans', className: 'green' },
  c5: { label: 'C5 Multi-replica routing', kind: 'Measured GPU', coverage: 'Historical request spans', className: 'green' },
  c6: { label: 'C6 Cache affinity', kind: 'Measured GPU', coverage: 'Historical request spans', className: 'green' },
};

function CpuWorkspace({ state, retention, live }: { state: Projection; retention?: number | null; live: boolean }) {
  const [selection, setSelection] = useState<{ request?: string; worker?: string; cursor?: string }>({});
  const chooseWorker = (worker: string) => setSelection({ worker });
  const chooseRequest = (request: string) => setSelection({ request, worker: requestWorker(state, request) });
  const chooseEvent = (event: WireEvent) => setSelection(old => ({
    request: event.data.request ?? old.request,
    worker: eventWorker(state, event) ?? old.worker,
    cursor: event.cursor,
  }));
  const ledger = state.ledger;
  const capacity = ledger?.capacity;
  const counters = [
    { name: 'Queue depth', value: ledger?.queue.length, unit: 'waiting', className: 'amber' },
    { name: 'Active leases', value: capacity?.active, unit: 'reserved or dispatched', className: 'blue' },
    { name: 'Quarantined', value: capacity?.quarantined, unit: 'logical slots', className: 'red' },
    { name: 'Eligible free', value: capacity?.eligible_free, unit: 'can dispatch', className: 'green' },
    { name: 'Ineligible free', value: capacity?.ineligible_free, unit: 'cannot dispatch', className: 'quiet' },
  ];
  const route = state.history.findLast(item => item.data.decision);
  const sinceRoute = route && state.last !== null ? state.last - route.data.published_at : Infinity;
  const events = state.history.filter(item => item.event !== 'heartbeat' && item.event !== 'snapshot');
  const visible = events.slice(-8).reverse();
  const relatedEvents = selection.request
    ? visible.filter(item => relatedToRequest(item, selection.request!))
    : selection.worker ? visible.filter(item => eventWorker(state, item) === selection.worker) : [];
  const pending = ledger ? [...new Set([...ledger.queue, ...ledger.leases.map(lease => lease.request)])] : [];
  const requests = [...new Set([...pending, ...state.completed.map(item => item.request).reverse()])].slice(0, 10);
  const recent = state.completed.slice(-20);
  const measured = recent.filter(row => row.measurement_validity === 'valid');
  const ttfc = measured.filter(row => row.ttfc_s !== null);
  const e2e = measured.filter(row => row.e2e_s !== null);
  const average = (samples: typeof measured, field: 'ttfc_s' | 'e2e_s') => samples.length
    ? samples.reduce((sum, row) => sum + row[field]!, 0) / samples.length : null;
  const terminalCount = state.last === null ? null : events.filter(row => row.event === 'request_completed'
    && row.data.published_at > state.last! - 5).length;
  const completionWindow = state.last !== null && state.first !== null ? Math.min(5, state.last - state.first) : 0;
  const completionRate = terminalCount === null || completionWindow <= 0
    ? 'Not recorded' : (terminalCount / completionWindow).toFixed(1) + ' /s';
  return <>
    <section className="counter-strip panel" aria-label="Authoritative serving counters">
      {counters.map(item => <div key={item.name}>
        <span className="counter-name">{item.name}</span><strong className={item.className}>{item.value ?? '—'}</strong>
        <small>{item.value === undefined ? 'Not recorded' : item.unit}</small>
      </div>)}
    </section>
    <div className="bench-grid">
      <div className="bench-left">
        <section className="panel topology-panel">
          <div className="panel-title"><div><span className="section-label">SERVING PLANE</span>
            <h2>System topology</h2></div><span className="quiet mono">Ledger rev. {nullable(ledger?.revision)}</span></div>
          <Topology ledger={ledger} route={route} moving={sinceRoute <= 0.5} selected={selection.worker} choose={chooseWorker}/>
          <div className="topology-footer">
            <span><i className="small-dot blue"/>Route decision</span><span><i className="small-dot green"/>Qualified</span>
            <span><i className="small-dot red"/>Quarantined</span><span className="quiet">Logical gateway slots</span>
          </div>
        </section>
        <div className="bench-detail-grid">
          <section className="panel stream-panel" aria-label="Event timeline">
            <div className="panel-title"><div><span className="section-label">BOUNDED HISTORY</span><h2>Event timeline</h2></div>
              <span className="quiet mono">#{state.sequence}</span></div>
            <EventList rows={visible} origin={state.first ?? 0} active={selection.cursor ?? relatedEvents[0]?.cursor}
              choose={chooseEvent}/>
          </section>
          <section className="panel request-panel" aria-label="Recent requests">
            <div className="panel-title"><div><span className="section-label">CLIENT OBSERVATIONS</span><h2>Requests</h2></div></div>
            {!requests.length && <p className="empty-copy">No requests in the observation window.</p>}
            <div className="request-list">{requests.map(request => {
              const last = state.completed.find(item => item.request === request);
              const lease = ledger?.leases.find(item => item.request === request);
              const tone = last?.client_outcome === 'success' ? 'green' : last ? 'red' : 'amber';
              const linked = selection.worker && requestWorker(state, request) === selection.worker;
              return <button key={request} onClick={() => chooseRequest(request)}
                className={selection.request === request ? 'on' : linked ? 'linked' : ''}>
                <span className="mono">{displayRef(request)}</span>
                <span className={tone}>{last ? pretty(last.client_outcome) : ledger?.queue.includes(request) ? 'In queue' : pretty(lease?.state)}</span>
              </button>;
            })}</div>
          </section>
        </div>
        <section className="panel trend-panel">
          <div className="panel-title"><div><span className="section-label">OBSERVATION WINDOW</span><h2>Serving trends</h2></div>
            <span className="quiet">{live ? 'Live' : 'Recorded'}</span></div>
          <LedgerPlot points={state.trends}/>
          <div className="trend-summary"><span>Client completion rate <b>{completionRate}</b></span>
            <span>Gateway mean TTFC / E2E <b>{milliseconds(average(ttfc, 'ttfc_s'))} / {milliseconds(average(e2e, 'e2e_s'))}</b></span>
            <span>Event ring bytes <b>{retention == null ? 'Not recorded' : (retention * 100).toFixed(1) + '%'}</b></span>
          </div>
          <p className="help">Derived · terminal events divided by the observed window, up to 5 s. Timing means use up to 20 recent valid gateway records with each field.</p>
        </section>
      </div>
      <Inspectors state={state} {...selection} chooseRequest={chooseRequest} chooseEvent={chooseEvent}/>
    </div>
  </>;
}

export function Bench({ bundle, error }: { bundle: EvidenceBundle | null; error: boolean }) {
  const [source, setSource] = useState<Source>('live');
  const live = useLiveTelemetry(source === 'live');
  const config = SOURCES[source];
  const rows = bundle?.recording;
  const duration = (rows?.at(-1)?.data.published_at ?? 0) - (rows?.[0].data.published_at ?? 0);
  const playback = usePlayback(duration, source);
  const recorded = useMemo(() => rows ? projectRecording(rows, playback.time) : null, [rows, playback.time]);
  const observedWindow = live.state.last !== null && live.state.first !== null
    ? (live.state.last - live.state.first).toFixed(1) + ' s retained' : 'Waiting for snapshot';
  return <main id="main">
    <div className="page-heading">
      <div><div className="page-context">InferenceLab <span>/</span> Bench</div><h1>Serving Flight Recorder</h1>
        <p>Inspect routing, request lifecycles and worker recovery.</p></div>
      <div className="page-actions"><label className="source-select">Observation source
        <select aria-label="Observation source" value={source} onChange={event => setSource(event.target.value as Source)}>
          {Object.entries(SOURCES).map(([key, item]) => <option key={key} value={key}>{item.label}</option>)}
        </select></label>
        {source === 'live' && <button className="secondary" onClick={live.reconnect}>↻ Reconnect</button>}
      </div>
    </div>
    <div className="source-banner" aria-label="Source and coverage">
      <span className={config.className}><i className={'small-dot ' + config.className}/>{config.label}</span>
      <span>{config.kind}</span><span>{config.coverage}</span>
      <span className="source-window">{source === 'live' ? observedWindow :
        source === 'recorded' ? duration.toFixed(2) + ' s captured' : 'Archived observation window'}</span>
      <strong className={'connection ' + (source === 'live' ? live.connection.toLowerCase() : 'offline')}
        role="status">{source === 'live' ? live.connection : source === 'simulation' ? 'Summary' : 'Playback'}</strong>
    </div>
    {source === 'live' && <CpuWorkspace key="live" state={live.state} retention={live.retention} live/>}
    {source === 'recorded' && recorded && <>
      <ReplayControls duration={duration} playback={playback}/>
      <CpuWorkspace key="recorded" state={recorded} live={false}/>
    </>}
    {source === 'c3' && bundle && <AggregateReplay runs={bundle.c3}/>}
    {source === 'simulation' && bundle && <SimulationSummary bundle={bundle}/>}
    {(source === 'c4' || source === 'c5' || source === 'c6') && bundle && <GpuReplay key={source} phase={source} runs={bundle.gpu[source]}/>}
    {source !== 'live' && !bundle && <p className="panel empty-copy">{error ? 'Evidence bundle unavailable.' : 'Loading recorded evidence…'}</p>}
  </main>;
}
