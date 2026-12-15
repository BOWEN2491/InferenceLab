/** Scope-aware historical views. Aggregate evidence and GPU spans have no live lease authority. */

import { useEffect, useState } from 'react';
import type { AggregateRun, EvidenceBundle, GpuPhase, GpuRun } from './evidence-data.ts';
import { LedgerPlot } from './plots.tsx';
import { milliseconds, nullable, pretty } from './inspectors.tsx';
import { displayRef } from './telemetry.ts';

export function usePlayback(duration: number, sourceKey: string) {
  const [time, seek] = useState(0);
  const [playing, play] = useState(false);
  const [speed, setSpeed] = useState(1);
  useEffect(() => { seek(0); play(false); }, [sourceKey]);
  useEffect(() => {
    if (!playing) return;
    let previous = performance.now();
    const timer = setInterval(() => {
      const now = performance.now();
      const elapsed = (now - previous) / 1000 * speed;
      previous = now;
      seek(value => Math.min(duration, value + elapsed));
    }, 40);
    return () => clearInterval(timer);
  }, [playing, duration, speed]);
  useEffect(() => { if (time >= duration) play(false); }, [duration, time]);
  return { time, seek, playing, speed, setSpeed, toggle() {
    if (!playing && time >= duration) seek(0);
    play(!playing);
  } };
}

export function ReplayControls({ duration, playback, children }:
{ duration: number; playback: ReturnType<typeof usePlayback>; children?: React.ReactNode }) {
  return <div className="replay-controls panel">
    <button className="primary small" onClick={playback.toggle} disabled={duration <= 0}>
      {playback.playing ? 'Ⅱ  Pause' : '▶  Play'}
    </button>
    <input aria-label="Replay position" type="range" min="0" max={Math.max(0.001, duration)} step="0.001"
      value={Math.min(playback.time, duration)} onChange={event => playback.seek(Number(event.target.value))}/>
    <time className="mono">{playback.time.toFixed(2)} / {duration.toFixed(2)} s</time>
    <select aria-label="Playback speed" value={playback.speed}
      onChange={event => playback.setSpeed(Number(event.target.value))}>
      {[0.5, 1, 2, 4].map(speed => <option key={speed} value={speed}>{speed}×</option>)}
    </select>
    {children}
  </div>;
}

function RunSelect({ runs, index, select }: { runs: { id: string }[]; index: number; select: (index: number) => void }) {
  return <select aria-label="Recorded run" value={index} onChange={event => select(Number(event.target.value))}>
    {runs.map((run, i) => <option key={i} value={i}>{run.id}</option>)}
  </select>;
}

export function AggregateReplay({ runs }: { runs: AggregateRun[] }) {
  const [index, setIndex] = useState(0);
  const run = runs[index];
  const duration = run.points.at(-1)?.at ?? 0;
  const playback = usePlayback(duration, String(index));
  const point = run.points.findLast(value => value.at <= playback.time);
  return <>
    <ReplayControls duration={duration} playback={playback}>
      <RunSelect runs={runs.map(item => ({ id: item.id + ' / ' + item.repetition }))} index={index} select={setIndex}/>
    </ReplayControls>
    <section className="panel analytical-panel">
      <div className="panel-title"><div><span className="section-label">C3 · MEASURED CPU MOCK</span>
        <h2>Aggregate state replay</h2></div><span className="quiet">Queue and lease counters</span></div>
      <LedgerPlot points={run.points} cursor={playback.time}/>
      <dl className="facts"><dt>Queue depth</dt><dd>{nullable(point?.queue)}</dd><dt>Active</dt><dd>{nullable(point?.active)}</dd>
        <dt>Quarantined</dt><dd>{nullable(point?.quarantined)}</dd><dt>Eligible capacity</dt><dd>Not recorded</dd></dl>
      <p className="help">Coverage · aggregate state changes. Individual routing decisions and lifecycle events are not recorded in this series.</p>
    </section>
  </>;
}

export function SimulationSummary({ bundle }: { bundle: EvidenceBundle }) {
  return <section className="panel analytical-panel">
    <div className="panel-title"><div><span className="section-label">C3 · SIMULATION</span>
      <h2>Held-out simulation summary</h2></div><span className="quiet">Summary only</span></div>
    <dl className="facts"><dt>Runs represented</dt><dd>{bundle.simulation.trials}</dd>
      <dt>Error comparisons</dt><dd>{bundle.simulation.errors}</dd>
      <dt>Observed bracket</dt><dd>{bundle.simulation.bracket?.join('–') ?? 'Not recorded'} requests/s</dd>
      <dt>Accuracy acceptance</dt><dd>Unaccepted</dd></dl>
    <p className="help">This source contains summary comparisons. A request timeline is unavailable.</p>
  </section>;
}

export function GpuReplay({ phase, runs }: { phase: GpuPhase; runs: GpuRun[] }) {
  const [index, setIndex] = useState(0);
  const [selected, setSelected] = useState<string>();
  const run = runs[index];
  const playback = usePlayback(run.duration, phase + ':' + index);
  const visible = run.requests.filter(row => row.at === null || row.at <= playback.time + 0.001);
  const detail = run.requests.find(row => row.ref === selected) ?? visible[0];
  return <>
    <ReplayControls duration={run.duration} playback={playback}>
      <RunSelect runs={runs} index={index} select={value => { setIndex(value); setSelected(undefined); }}/>
    </ReplayControls>
    <div className="bench-grid">
      <section className="panel historical-spans">
        <div className="panel-title"><div><span className="section-label">{phase.toUpperCase()} · MEASURED GPU</span>
          <h2>Request spans</h2></div><span className="quiet">{visible.length} / {run.requests.length} rows</span></div>
        <div className="span-heading"><span>REFERENCE</span><span>CAPTURED CLIENT WINDOW</span><span>OUTCOME</span></div>
        <div className="span-rows">{visible.map(row => <button key={row.ref} onClick={() => setSelected(row.ref)}
          className={'request-span ' + (row.ref === detail?.ref ? 'on' : '')}>
          <code>{row.ref.split('-').at(-1)}</code>
          <svg viewBox="0 0 200 15" aria-hidden="true" preserveAspectRatio="none">
            {row.at !== null && row.terminal !== null && <line className="span-line"
              x1={200 * row.at / Math.max(0.01, run.duration)} x2={Math.max(2, 200 * row.terminal / Math.max(0.01, run.duration))}
              y1="8" y2="8"/>}
            {row.first !== null && <circle className="span-point" r="2.8" cy="8" cx={200 * row.first / Math.max(0.01, run.duration)}/>}
          </svg>
          <span>{pretty(row.outcome)}</span>
        </button>)}</div>
      </section>
      <aside className="panel inspector">
        <div className="panel-title"><div><span className="section-label">HISTORICAL INSPECTOR</span>
          <h2>Request detail</h2></div></div>
        <p className="help">Captured request spans. Candidate sets, worker health and lease transitions are outside this source’s coverage.</p>
        {detail && <dl className="inspector-data">
          <dt>Public row reference</dt><dd className="mono">{detail.ref}</dd>
          <dt>Client outcome</dt><dd>{pretty(detail.outcome)}</dd>
          <dt>Execution termination</dt><dd>{pretty(detail.execution)}</dd>
          <dt>Measurement validity</dt><dd>{pretty(detail.validity)}</dd>
          <dt>Arrival / start</dt><dd>{milliseconds(detail.at)}</dd><dt>First content</dt><dd>{milliseconds(detail.first)}</dd>
          <dt>Terminal</dt><dd>{milliseconds(detail.terminal)}</dd><dt>Dispatch</dt><dd>{milliseconds(detail.dispatch)}</dd>
          <dt>Queue wait</dt><dd>{milliseconds(detail.queue)}</dd>
          <dt>Worker / generation</dt><dd>{displayRef(detail.worker)} / {displayRef(detail.generation)}</dd>
          <dt>Cached tokens</dt><dd>{nullable(detail.cached_tokens)}</dd>
          <dt>Phase</dt><dd>{detail.warmup === null ? 'Not recorded' : detail.warmup ? 'Warmup' : 'Measured'}</dd>
        </dl>}
      </aside>
    </div>
  </>;
}
