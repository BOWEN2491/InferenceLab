/** Public derivative types. GPU rows carry only observed request spans, never a serving ledger. */

import { decodeEvent } from './telemetry.ts';
import type { WireEvent } from './telemetry.ts';

export interface Provenance { archive_id: string; archive_sha256: string; rows: number; coverage: string }
export interface AggregatePoint { at: number; queue: number; active: number; quarantined: number }
export interface AggregateRun { id: string; repetition: number; points: AggregatePoint[] }
export interface GpuRequest {
  ref: string; at: number | null; first: number | null; terminal: number | null;
  outcome: string | null; execution: string | null; validity: string | null; warmup: boolean | null;
  status: number | null; cached_tokens: number | null; worker: string | null; generation: string | null;
  dispatch: number | null; queue: number | null;
}
export interface GpuRun { id: string; duration: number; requests: GpuRequest[]; policy?: string }
export type GpuPhase = 'c4' | 'c5' | 'c6';

interface Difference { n: number; median: number; ci95: [number, number] | null }
export interface Contrast {
  absolute: Difference | null; relative_percent: Difference | null; clears_null_envelope: boolean | null;
}
export interface PairedMetric { empirical_null_abs_max: number; contrasts: Record<string, Contrast> }
export interface EvidenceBundle {
  schema: number; transformation: string; recording: WireEvent[];
  gpu: Record<GpuPhase, GpuRun[]>; c3: AggregateRun[];
  tcp: { nodelay: boolean; reused_samples: number; upstream_to_client_median_ms: number }[];
  simulation: { bracket: number[] | null; retained: string; trials: number; errors: number };
  c7: {
    counts: { scheduled: number; successful: number; warmup_successful: number };
    classifications: Record<string, number>;
    unique_valid_runs: number; latency_pairs: number; comparison_count: number;
    code_sha256: string; manifest_sha256: string;
    paired: Record<string, { matched_blocks: number; metrics: Record<string, PairedMetric> }>;
    telemetry: Record<string, { peak_ring_entries: number; peak_ring_bytes: number }>;
  };
  provenance: Record<string, Provenance>;
}

export async function loadEvidence(signal: AbortSignal): Promise<EvidenceBundle> {
  const response = await fetch('/evidence/flight-recorder.json', { signal });
  if (!response.ok) throw new Error('Evidence bundle is unavailable');
  const data: EvidenceBundle = await response.json();
  if (data.schema !== 1 || !data.recording?.length || !data.c7?.paired) throw new Error('Unsupported evidence schema');
  return { ...data, recording: data.recording.map(decodeEvent) };
}
