/** Authoritative wire assertions and deterministic projection for live and recorded CPU events. */

export type Health = 'unqualified' | 'ready' | 'unhealthy' | 'draining' | 'exited';
export type Connection = 'Connecting' | 'Live' | 'Idle' | 'Stale' | 'Disconnected' | 'Reconnecting' | 'Resynchronizing';
export interface Capacity {
  slots: number; active: number; quarantined: number; eligible_free: number; ineligible_free: number;
}
export interface Worker extends Capacity { worker: string; generation: string | null; state: Health }
export interface Lease { worker: string; generation: string | null; slot: number; request: string; state: string }
export interface Ledger { revision: number; capacity: Capacity; workers: Worker[]; leases: Lease[]; queue: string[] }
export interface Decision {
  policy: string; selected_worker: string; generation: string | null; slot: number;
  candidates: { worker: string; score: [number, number] }[];
}
export interface Outcome {
  request: string; client_outcome: string; http_status: number | null; execution_termination: string;
  measurement_validity: string; ttfc_s: number | null; e2e_s: number | null;
}
export interface Status { freshness: 'fresh' | 'stale'; activity: 'active' | 'idle' }
export interface EventData {
  epoch: string; sequence: number; published_at: number; status?: Status; ledger?: Ledger;
  recent?: Outcome[]; request?: string; worker?: string; decision?: Decision; resync_reason?: string | null;
  client_outcome?: string; http_status?: number | null; execution_termination?: string;
  measurement_validity?: string; ttfc_s?: number | null; e2e_s?: number | null;
  affected_requests?: string[]; released_leases?: string[]; delivered_at?: number;
}
export interface WireEvent { event: string; cursor: string; data: EventData }
export interface Trend { at: number; queue: number; active: number; quarantined: number }
export interface Projection {
  epoch: string | null; sequence: number; ledger: Ledger | null; status: Status | null;
  history: WireEvent[]; completed: Outcome[]; trends: Trend[]; first: number | null; last: number | null;
  gap: boolean; resetReason: string | null;
}

export const STREAM = '/api/v1/telemetry/stream';
export const HISTORY_LIMIT = 512;
const scalar = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const object = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object';

export function formatCursor(epoch: string, sequence: number) {
  return epoch + ':' + sequence;
}

export function decodeEvent(input: unknown): WireEvent {
  if (!object(input) || typeof input.event !== 'string' || !object(input.data)) {
    throw new Error('Malformed telemetry event');
  }
  const data = input.data;
  if (typeof data.epoch !== 'string' || !scalar(data.sequence) || !Number.isSafeInteger(data.sequence)
      || data.sequence < 0 || !scalar(data.published_at) || input.cursor !== formatCursor(data.epoch, data.sequence)) {
    throw new Error('Telemetry cursor does not match its event');
  }
  if (data.ledger !== undefined && (!object(data.ledger) || !object(data.ledger.capacity)
      || !Array.isArray(data.ledger.workers) || !Array.isArray(data.ledger.queue) || !Array.isArray(data.ledger.leases))) {
    throw new Error('Invalid ledger shape');
  }
  if (input.event === 'snapshot' && (!data.ledger || !object(data.status) || !Array.isArray(data.recent))) {
    throw new Error('Snapshot is missing required observations');
  }
  return input as unknown as WireEvent;
}

export const newProjection = (): Projection => ({
  epoch: null, sequence: 0, ledger: null, status: null, history: [], completed: [], trends: [],
  first: null, last: null, gap: false, resetReason: null,
});

function trend(ledger: Ledger, at: number): Trend {
  return { at, queue: ledger.queue.length, active: ledger.capacity.active, quarantined: ledger.capacity.quarantined };
}

/** Replace absolute ledger assertions. Reject deltas after a gap until a snapshot arrives. */
export function reduceEvent(previous: Projection, row: WireEvent): Projection {
  const { event, data } = row;
  if (event === 'snapshot') {
    if (previous.epoch === data.epoch && data.sequence < previous.sequence) return previous;
    return {
      ...newProjection(),
      epoch: data.epoch, sequence: data.sequence, ledger: data.ledger!, status: data.status!,
      completed: data.recent!.slice(-200), history: [row], trends: [trend(data.ledger!, data.published_at)],
      first: data.published_at, last: data.published_at, resetReason: data.resync_reason ?? null,
    };
  }
  if (previous.epoch === data.epoch && data.sequence <= previous.sequence) return previous;
  if (previous.gap || previous.epoch !== data.epoch || previous.sequence + 1 !== data.sequence) {
    return previous.gap ? previous : { ...previous, gap: true };
  }
  let completed = previous.completed;
  if (event === 'request_completed' && data.request && data.client_outcome && data.measurement_validity) {
    const record = {
      request: data.request, client_outcome: data.client_outcome, http_status: data.http_status ?? null,
      execution_termination: data.execution_termination ?? 'not recorded',
      measurement_validity: data.measurement_validity, ttfc_s: data.ttfc_s ?? null, e2e_s: data.e2e_s ?? null,
    };
    completed = [...completed.filter(item => item.request !== record.request), record].slice(-200);
  } else if (event === 'lease_stopped_and_released' && data.request && data.execution_termination) {
    completed = completed.map(item => item.request === data.request
      ? { ...item, execution_termination: data.execution_termination! } : item);
  }
  const history = [...previous.history.slice(1 - HISTORY_LIMIT), row];
  return {
    ...previous, sequence: data.sequence, ledger: data.ledger ?? previous.ledger,
    status: data.status ?? previous.status, first: history[0].data.published_at,
    history, completed, last: data.published_at,
    trends: data.ledger ? [...previous.trends.slice(-159), trend(data.ledger, data.published_at)] : previous.trends,
  };
}

/** Attach already-published events to the visible timeline without reapplying their ledger or outcomes. */
export function attachRetainedHistory(state: Projection, rows: WireEvent[]): Projection {
  if (state.gap) return state;
  const entries = new Map(state.history.map(row => [row.data.sequence, row]));
  let changed = false;
  for (const row of rows) {
    const sequence = row.data.sequence;
    const existing = entries.get(sequence);
    if (row.event === 'snapshot' || row.data.epoch !== state.epoch || sequence > state.sequence
        || (existing && existing.event !== 'snapshot')) continue;
    entries.set(sequence, row);
    changed = true;
  }
  if (!changed) return state;
  const history = [...entries.values()].sort((a, b) => a.data.sequence - b.data.sequence).slice(-HISTORY_LIMIT);
  return { ...state, history, first: history[0].data.published_at };
}

export function projectRecording(rows: WireEvent[], to: number): Projection {
  let state = newProjection();
  const origin = rows[0]?.data.published_at ?? 0;
  for (const row of rows) {
    if (row.data.published_at - origin > to) break;
    state = reduceEvent(state, row);
  }
  return state;
}

export function relatedToRequest(event: WireEvent, request: string) {
  const { data } = event;
  return data.request === request || data.affected_requests?.includes(request)
    || data.released_leases?.includes(request);
}

export function requestWorker(state: Projection, request: string) {
  return state.ledger?.leases.find(lease => lease.request === request)?.worker
    ?? state.history.findLast(event => event.data.request === request && event.data.decision)?.data.decision?.selected_worker;
}

export function connectionState(phase: Connection, state: Projection, elapsedSinceEventMs: number): Connection {
  if (phase === 'Live' || phase === 'Idle') {
    if (elapsedSinceEventMs >= 15_000 || state.status?.freshness === 'stale') return 'Stale';
    const ledger = state.ledger;
    return ledger ? (ledger.queue.length || ledger.leases.length ? 'Live' : 'Idle') : phase;
  }
  return phase;
}

export function displayRef(value: string | null | undefined) {
  return value == null ? 'Not recorded' : value.slice(0, 8);
}
