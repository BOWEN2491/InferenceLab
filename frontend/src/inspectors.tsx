/** Bench inspectors show an observed event trail and the authority behind each displayed field. */

import { displayRef, relatedToRequest, requestWorker } from './telemetry.ts';
import type { Decision, Projection, WireEvent } from './telemetry.ts';

const LABELS: Record<string, string> = {
  snapshot: 'Snapshot', heartbeat: 'Heartbeat', queue_entered: 'Queue entry', queue_left: 'Queue exit',
  route_committed: 'Route committed · slot reserved', lease_dispatched: 'Lease dispatched',
  first_content: 'First content delivered', request_completed: 'Client terminal',
  lease_quarantined: 'Lease quarantined', lease_stopped_and_released: 'Stop proven · lease released',
  generation_replaced: 'Replacement qualified', generation_exited: 'Old generation exited',
  worker_draining: 'Worker draining', worker_qualified: 'Worker qualified',
  worker_health: 'Health changed', replacement_allowed: 'Replacement allowed', reservation_released: 'Reservation released',
};
export const eventLabel = (name: string) => LABELS[name] ?? name.replaceAll('_', ' ');
export const nullable = (value: string | number | null | undefined) => value ?? 'Not recorded';
export const pretty = (value: string | undefined | null) => value?.replaceAll('_', ' ') ?? 'Not recorded';
export const milliseconds = (value: number | null | undefined) => value == null ? 'Not recorded' : (1000 * value).toFixed(2) + ' ms';

export function eventWorker(state: Projection, event: WireEvent) {
  const { data } = event;
  return data.worker ?? data.decision?.selected_worker ?? (data.request ? requestWorker(state, data.request) : undefined);
}

export function EventList({ rows, origin, active, choose, empty = 'Events appear when the serving state changes.' }:
{ rows: WireEvent[]; origin: number; active?: string; choose: (event: WireEvent) => void; empty?: string }) {
  if (!rows.length) return <p className="empty-copy">{empty}</p>;
  return <ol className="event-list">{rows.map(row => <li key={row.cursor}>
    <button className={row.cursor === active ? 'on' : ''} onClick={() => choose(row)}>
      <span className={'event-dot ' + (row.event.includes('quarantined') ? 'danger' :
        row.event.includes('queue') ? 'pending' : row.event.includes('generation') ? 'good' : '')}/>
      <span className="event-name">{eventLabel(row.event)}</span>
      <span className="event-ref mono">{row.data.request ? displayRef(row.data.request) : ''}</span>
      <time className="mono">+{Math.max(0, row.data.published_at - origin).toFixed(3)} s</time>
    </button>
  </li>)}</ol>;
}

export function DecisionRecord({ decision }: { decision?: Decision }) {
  if (!decision) return <p className="empty-copy">No routing decision in the selected observation window.</p>;
  return <div className="decision">
    <dl><dt>Policy</dt><dd>{decision.policy}</dd><dt>Selected worker</dt>
      <dd className="mono">{displayRef(decision.selected_worker)}</dd><dt>Generation</dt>
      <dd className="mono">{displayRef(decision.generation)}</dd><dt>Slot</dt><dd>{decision.slot}</dd></dl>
    <table><thead><tr><th>Candidate</th><th>Eligibility</th><th>Policy score</th></tr></thead><tbody>
      {decision.candidates.map(item => <tr key={item.worker}>
        <td className="mono">{displayRef(item.worker)} {item.worker === decision.selected_worker && <small>Selected</small>}</td>
        <td>Eligible at selection</td><td className="mono">{item.score.join(' / ')}</td>
      </tr>)}
    </tbody></table>
    <p className="help">Selection reason, exclusions and tie-break details · Not recorded</p>
  </div>;
}

export function Inspectors({ state, request, worker, cursor, chooseEvent, chooseRequest }:
{ state: Projection; request?: string; worker?: string; cursor?: string;
  chooseEvent: (event: WireEvent) => void; chooseRequest: (request: string) => void }) {
  const selectedEvent = state.history.find(item => item.cursor === cursor);
  const visibleTimeline = state.history.filter(row => row.event !== 'heartbeat' && row.event !== 'snapshot');
  const events = request ? visibleTimeline.filter(event => relatedToRequest(event, request))
    : worker ? visibleTimeline.filter(event => eventWorker(state, event) === worker) : [];
  const record = state.completed.find(item => item.request === request);
  const currentWorker = state.ledger?.workers.find(item => item.worker === worker);
  const route = (request ? events : visibleTimeline).findLast(item => item.data.decision)?.data.decision;
  const selectedLease = state.ledger?.leases.find(lease => lease.request === request);
  const workerRequests = worker ? [...new Set([
    ...(state.ledger?.leases.filter(item => item.worker === worker).map(item => item.request) ?? []),
    ...events.flatMap(item => item.data.request ? [item.data.request] : []),
  ])].slice(-12) : [];
  return <aside className="panel inspector" aria-label="Inspector">
    <div className="panel-title"><div><span className="section-label">INSPECTOR</span>
      <h2>{request ? 'Request detail' : worker ? 'Worker detail' : 'Observation detail'}</h2></div>
      {(request || worker) && <span className="entity-ref mono">{displayRef(request || worker)}</span>}
    </div>
    {request ? <>
      <div className="triad">
        <div><span>Client outcome</span><strong className={record?.client_outcome === 'success' ? 'good-text' : ''}>{pretty(record?.client_outcome)}</strong></div>
        <div><span>Execution termination</span><strong>{pretty(record?.execution_termination)}</strong></div>
        <div><span>Measurement validity</span><strong>{pretty(record?.measurement_validity)}</strong></div>
      </div>
      <dl className="inspector-data">
        <dt>Gateway entry</dt><dd>{record?.e2e_s == null ? 'Not recorded' : 'E2E timing origin'}</dd>
        <dt>TTFC / E2E</dt><dd>{milliseconds(record?.ttfc_s)} / {milliseconds(record?.e2e_s)}</dd>
        <dt>HTTP status</dt><dd>{nullable(record?.http_status)}</dd>
        <dt>Worker / generation</dt><dd className="mono">{displayRef(requestWorker(state, request))} / {displayRef(route?.generation ?? selectedLease?.generation)}</dd>
        <dt>Current lease</dt><dd>{pretty(selectedLease?.state)}</dd>
      </dl>
    </> : worker && currentWorker ? <dl className="inspector-data">
      <dt>Generation</dt><dd className="mono">{displayRef(currentWorker.generation)}</dd>
      <dt>Qualified state</dt><dd>{pretty(currentWorker.state)}</dd>
      <dt>Dispatch-eligible free</dt><dd>{currentWorker.eligible_free}</dd>
      <dt>Ineligible free</dt><dd>{currentWorker.ineligible_free}</dd>
      <dt>Active / quarantined</dt><dd>{currentWorker.active} / {currentWorker.quarantined}</dd>
      <dt>Logical slots</dt><dd>{currentWorker.slots}</dd>
    </dl> : <p className="empty-copy">Select a worker, request or timeline event to inspect the reported facts.</p>}
    {workerRequests.length > 0 && !request && <div className="chip-list">
      {workerRequests.map(item => <button className="chip mono" key={item} onClick={() => chooseRequest(item)}>{displayRef(item)}</button>)}
    </div>}
    {(request || worker || selectedEvent) && <>
      <div className="subpanel-title">Lifecycle</div>
      <EventList rows={events.slice(-10)} origin={state.first ?? 0} active={cursor}
        choose={chooseEvent} empty={record
          ? 'Outcome available. This view contains no retained lifecycle events for the selected request.'
          : 'No lifecycle event in the current observation window.'}/>
      {selectedEvent && <p className="selected-event"><b>{eventLabel(selectedEvent.event)}</b>
        <span>Sequence {selectedEvent.data.sequence}</span>
        {selectedEvent.data.execution_termination && <span>{pretty(selectedEvent.data.execution_termination)}</span>}
        {!!selectedEvent.data.released_leases?.length && <span>Released leases · {selectedEvent.data.released_leases.length}</span>}
      </p>}
    </>}
    <div className="subpanel-title">Routing decision record</div>
    <DecisionRecord decision={route}/>
  </aside>;
}
