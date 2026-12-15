/** Same-origin read-only SSE transport, cursor recovery, and bounded browser-side liveness checks. */

import { useEffect, useRef, useState } from 'react';
import { attachRetainedHistory, connectionState, decodeEvent, formatCursor, HISTORY_LIMIT,
  newProjection, reduceEvent, STREAM } from './telemetry.ts';
import type { Connection, WireEvent } from './telemetry.ts';

export function parseFrame(frame: string): WireEvent | null {
  let event = '', cursor = '';
  const data = [];
  for (const line of frame.split(/\r?\n/)) {
    const separator = line.indexOf(':');
    if (separator <= 0) continue;
    const name = line.slice(0, separator);
    const value = line.slice(separator + 1).replace(/^ /, '');
    if (name === 'event') event = value;
    if (name === 'id') cursor = value;
    if (name === 'data') data.push(value);
  }
  return data.length && event && cursor ? decodeEvent({ event, cursor, data: JSON.parse(data.join('\n')) }) : null;
}

async function readEvents(response: Response, onEvent: (event: WireEvent) => boolean | void) {
  if (!response.ok || !response.body || !response.headers.get('content-type')?.startsWith('text/event-stream')) {
    throw new Error('Telemetry endpoint is unavailable');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let buffer = '';
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) return;
      buffer += decoder.decode(chunk.value, { stream: true });
      let end = /\r?\n\r?\n/.exec(buffer);
      while (end) {
        if (end.index > 262144) throw new Error('Telemetry frame exceeds the client limit');
        const row = parseFrame(buffer.slice(0, end.index));
        buffer = buffer.slice(end.index + end[0].length);
        if (row && onEvent(row) === false) return;
        end = /\r?\n\r?\n/.exec(buffer);
      }
      if (buffer.length > 262144) throw new Error('Telemetry frame exceeds the client limit');
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

/** Catch up through the snapshot cursor, then close the secondary read-only stream. */
export async function readRetainedHistory(snapshot: WireEvent, signal: AbortSignal, request = fetch) {
  const { epoch, sequence } = snapshot.data;
  for (const limit of [HISTORY_LIMIT, 64]) {
    const from = Math.max(0, sequence - limit);
    if (from === sequence) return [];
    let next = from + 1;
    let trySmallerWindow = false;
    const rows: WireEvent[] = [];
    const response = await request(STREAM, {
      headers: { Accept: 'text/event-stream', 'Last-Event-ID': formatCursor(epoch, from) },
      cache: 'no-store', signal,
    });
    await readEvents(response, row => {
      if (row.data.epoch !== epoch) return false;
      if (row.event === 'snapshot') {
        trySmallerWindow = row.data.resync_reason === 'expired' || row.data.resync_reason === 'gap';
        return false;
      }
      if (row.data.sequence !== next) return false;
      rows.push(row);
      next += 1;
      return next <= sequence;
    });
    if (next > sequence) return rows;
    if (!trySmallerWindow || from === 0) break;
  }
  return [];
}

export function useLiveTelemetry(enabled: boolean) {
  const projection = useRef(newProjection());
  const [state, setState] = useState(projection.current);
  const [phase, setPhase] = useState<Connection>('Connecting');
  const [revision, setRevision] = useState(0);
  const [now, setNow] = useState(0);
  const [latestArrival, setLatestArrival] = useState(0);
  const [retention, setRetention] = useState<number | null>(null);

  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let controller: AbortController;
    let retry = 0;
    let retryTimer = 0;
    let resetTimer = 0;
    let updateFrame = 0;
    let receivedAt = performance.now();
    let metricsController: AbortController | undefined;
    let historyController: AbortController | undefined;
    const update = () => {
      updateFrame = 0;
      setState(projection.current);
      setLatestArrival(receivedAt);
    };

    const restoreHistory = async (snapshot: WireEvent) => {
      historyController?.abort();
      const history = new AbortController();
      historyController = history;
      const timeout = window.setTimeout(() => history.abort(), 3000);
      try {
        const rows = await readRetainedHistory(snapshot, history.signal);
        if (!stopped && !history.signal.aborted && historyController === history) {
          const updated = attachRetainedHistory(projection.current, rows);
          if (updated !== projection.current) {
            projection.current = updated;
            if (!updateFrame) updateFrame = window.requestAnimationFrame(update);
          }
        }
      } catch {
        // Historical replay is best-effort; the primary stream remains live.
      } finally {
        window.clearTimeout(timeout);
      }
    };

    const connect = async () => {
      if (stopped) return;
      const current = projection.current;
      setPhase(current.gap ? 'Resynchronizing' : retry || current.epoch ? 'Reconnecting' : 'Connecting');
      const headers: Record<string, string> = { Accept: 'text/event-stream' };
      if (current.epoch && !current.gap) headers['Last-Event-ID'] = formatCursor(current.epoch, current.sequence);
      controller = new AbortController();
      receivedAt = performance.now();
      const connectTimeout = window.setTimeout(() => controller.abort(), 8_000);
      try {
        const response = await fetch(STREAM, { headers, cache: 'no-store', signal: controller.signal });
        window.clearTimeout(connectTimeout);
        await readEvents(response, event => {
          const previous = projection.current;
          const updated = reduceEvent(previous, event);
          projection.current = updated;
          if (updated.gap) {
            setPhase('Resynchronizing');
            throw new Error('Telemetry cursor requires a fresh snapshot');
          }
          receivedAt = performance.now();
          if (!updateFrame) updateFrame = window.requestAnimationFrame(update);
          if (event.event === 'snapshot' && updated !== previous) void restoreHistory(event);
          retry = 0;
          window.clearTimeout(resetTimer);
          if (event.event === 'snapshot' && event.data.resync_reason) {
            setPhase('Resynchronizing');
            resetTimer = window.setTimeout(() => setPhase('Live'), 500);
          } else {
            setPhase('Live');
          }
        });
      } catch {
        // No credentials or raw network errors cross into the workspace.
      } finally {
        window.clearTimeout(connectTimeout);
        if (!stopped) {
          retry += 1;
          if (!projection.current.gap) setPhase('Disconnected');
          retryTimer = window.setTimeout(connect, Math.min(5000, 500 * 2 ** Math.min(retry - 1, 4)));
        }
      }
    };

    const clock = window.setInterval(() => {
      const timestamp = performance.now();
      setNow(timestamp);
      if (timestamp - receivedAt >= 20_000) controller.abort();
    }, 500);
    const measure = async () => {
      metricsController?.abort();
      metricsController = new AbortController();
      try {
        const response = await fetch('/metrics', { cache: 'no-store', signal: metricsController.signal });
        if (!response.ok) return;
        const match = /^inferencelab_telemetry_retention_ratio\{limit="bytes"\} (\S+)/m.exec(await response.text());
        const ratio = match ? Number(match[1]) : NaN;
        if (!stopped) setRetention(Number.isFinite(ratio) ? ratio : null);
      } catch {
        if (!stopped) setRetention(null);
      }
    };
    const metricsTimer = window.setInterval(measure, 5000);
    void measure();
    void connect();
    return () => {
      stopped = true;
      controller.abort();
      metricsController?.abort();
      historyController?.abort();
      window.clearInterval(clock);
      window.clearInterval(metricsTimer);
      window.clearTimeout(retryTimer);
      window.clearTimeout(resetTimer);
      window.cancelAnimationFrame(updateFrame);
    };
  }, [enabled, revision]);

  const connection = connectionState(phase, state, Math.max(0, now - latestArrival));
  return { state, connection, retention, reconnect: () => setRevision(value => value + 1) };
}
