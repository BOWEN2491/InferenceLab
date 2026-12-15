/** Reducer contract tests exercise the shared Python-derived recording and synthetic cursor faults. */

import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { parseFrame, readRetainedHistory } from '../src/live-telemetry.ts';
import { attachRetainedHistory, connectionState, decodeEvent, formatCursor, newProjection,
  projectRecording, reduceEvent, relatedToRequest } from '../src/telemetry.ts';
import type { WireEvent } from '../src/telemetry.ts';

const raw = JSON.parse(readFileSync(new URL('./telemetry-golden.json', import.meta.url), 'utf-8'));
const rows: WireEvent[] = raw.events.map(decodeEvent);
const snapshot = rows[0];

test('Python-derived snapshot, forward SSE and replay have the same committed state', () => {
  const state = rows.reduce(reduceEvent, newProjection());
  assert.equal(state.gap, false);
  assert.deepEqual(state, projectRecording(rows, rows.at(-1)!.data.published_at));
  assert.equal(state.ledger!.capacity.quarantined, 0);
  assert.deepEqual(state.completed.map(row => row.client_outcome).sort(), ['disconnected', 'rejected', 'success']);
  const quarantined = rows.find(row => row.event === 'lease_quarantined')!;
  const atFault = projectRecording(rows, quarantined.data.published_at);
  assert.equal(atFault.ledger!.capacity.quarantined, 1);
  const exited = rows.find(row => row.event === 'generation_exited')!;
  assert.equal(projectRecording(rows, exited.data.published_at).ledger!.capacity.quarantined, 1);
  assert.equal(relatedToRequest(exited, quarantined.data.request!), true);
  assert.equal(connectionState('Live', state, 14_999), 'Idle');
  assert.equal(connectionState('Live', state, 15_000), 'Stale');
});

test('duplicate, gap and epoch change never invent progress', () => {
  const first = reduceEvent(newProjection(), snapshot);
  const updated = reduceEvent(first, rows[1]);
  assert.equal(reduceEvent(updated, rows[1]), updated);
  const gap = reduceEvent(updated, rows[3]);
  assert.equal(gap.gap, true);
  assert.equal(gap.sequence, updated.sequence);
  assert.equal(reduceEvent(gap, rows[2]), gap);
  const otherEpoch = '1'.repeat(32);
  const other = { ...snapshot, cursor: otherEpoch + ':' + snapshot.data.sequence,
    data: { ...snapshot.data, epoch: otherEpoch, resync_reason: 'epoch' } };
  const reset = reduceEvent(gap, other);
  assert.equal(reset.gap, false);
  assert.equal(reset.resetReason, 'epoch');
  assert.equal(reset.history.length, 1);
  assert.equal(reduceEvent(reset, rows[1]).gap, true);
});

test('named SSE tolerates CRLF and rejects inconsistent identities', () => {
  const { event, cursor, data } = snapshot;
  assert.deepEqual(parseFrame(['event: ' + event, 'id: ' + cursor, 'data: ' + JSON.stringify(data)].join('\r\n')), snapshot);
  assert.equal(parseFrame(': keepalive'), null);
  assert.throws(() => decodeEvent({ ...snapshot, cursor: 'mismatched' }), /cursor/);
});

test('replayed lifecycle events enrich a snapshot without changing the live ledger or outcomes', () => {
  const last = rows.at(-1)!;
  const current = { ...snapshot, cursor: last.cursor, data: { ...snapshot.data,
    sequence: last.data.sequence, published_at: last.data.published_at } };
  const first = reduceEvent(newProjection(), current);
  const recovered = attachRetainedHistory(first, rows);
  assert.equal(recovered.sequence, first.sequence);
  assert.equal(recovered.ledger, first.ledger);
  assert.equal(recovered.completed, first.completed);
  assert.equal(recovered.last, first.last);
  assert.ok(recovered.history.some(row => row.event === 'first_content'));
  assert.ok(recovered.history.some(row => row.event === 'request_completed'));
  assert.equal(recovered.history.at(-1)!.event, last.event);
  assert.equal(attachRetainedHistory(recovered, rows), recovered);
  const wrongEpoch = { ...rows[1], data: { ...rows[1].data, epoch: 'old-epoch' } };
  assert.equal(attachRetainedHistory(first, [wrongEpoch]), first);
});

test('expired history retries a shorter window, stopping exactly at the snapshot sequence', async () => {
  const epoch = snapshot.data.epoch;
  const current = { ...snapshot, cursor: formatCursor(epoch, 600), data: { ...snapshot.data, sequence: 600 } };
  const frame = (row: WireEvent) => ['event: ' + row.event, 'id: ' + row.cursor,
    'data: ' + JSON.stringify(row.data), '', ''].join('\n');
  const media = { headers: { 'content-type': 'text/event-stream' } };
  const requested: string[] = [];
  const read: typeof fetch = async (_, init) => {
    requested.push(new Headers(init?.headers).get('Last-Event-ID')!);
    if (requested.length === 1) {
      return new Response(frame({ ...current, data: { ...current.data, resync_reason: 'expired' } }), media);
    }
    const output = Array.from({ length: 65 }, (_, offset) => 537 + offset).map(sequence => frame({
      event: 'heartbeat', cursor: formatCursor(epoch, sequence),
      data: { epoch, sequence, published_at: sequence },
    })).join('');
    return new Response(output, media);
  };
  const recovered = await readRetainedHistory(current, new AbortController().signal, read);
  assert.deepEqual(requested, [formatCursor(epoch, 88), formatCursor(epoch, 536)]);
  assert.equal(recovered.length, 64);
  assert.equal(recovered.at(-1)!.data.sequence, 600);
});
