# Flight Recorder telemetry contract

The CPU composition exposes same-origin, loopback GET for `/api/v1/telemetry/snapshot` and `/api/v1/telemetry/stream`. A read-only observer is off in the underlying CPU Demo unless enabled. The Flight Recorder composition enables it. Workload generation uses a separate CLI.

## Envelope and cursor

Every event has an `event` name, an SSE `id` in `epoch:sequence` form and a JSON `data` payload. A snapshot returns `epoch`, `sequence`, `published_at`, `status`, `ledger`, `recent` and optional `resync_reason`. Numeric timestamps use the server’s monotonic performance clock in seconds. They are meaningful within the epoch. Public archived recordings normalize them to elapsed time and remap opaque references.

- A new stream begins with a snapshot. A valid `Last-Event-ID` receives only subsequent matched events. Duplicate sequence IDs are safe for a consumer to discard. Any hole, invalid, future or expired cursor, or epoch change requires a fresh snapshot; server resets include the reason.
- Logging and publication are bounded to 2,048 entries or 4 MiB, including index memory. An event may use at most 16 KiB. Up to 200 completed records are retained. Up to eight concurrent subscribers have 256 queue notifications each. A blocked consumer with a full queue is isolated. A server can mark observation stale after 15 seconds without a successful pulse. The 5-second named heartbeat still arrives while idle.
- The browser caps its projected event timeline at 512, trends at 160 ledger points, and completed requests at 200. After a snapshot it uses a short cursor replay to populate recent lifecycle events that the server still retains. The replay updates the timeline without reapplying prior ledger state or outcomes. The browser uses its own receipt time for stream delivery freshness and labels UI-computed trends as derived.

## Facts

| Contract field | Authority and semantics |
| --- | --- |
| `ledger.revision` and `ledger.queue` | Control ledger and FIFO. Publication sequence also covers revisions that do not wake waiters, heartbeat, timing and outcomes. |
| `ledger.capacity` | Logical slots, active leases, quarantined leases, eligible and ineligible free slots. These partitions sum to the slot capacity. |
| `ledger.workers` and `ledger.leases` | Qualified generation, health/lifecycle, exact state and opaque references. Startup can be unqualified. Physical GPU utilization is outside this CPU contract. |
| `route_committed.decision` | Actual policy, pre-reservation eligible candidate list and policy scores, selected worker, slot and generation. Unrecorded exclusions and tie explanations remain unknown. |
| `queue_entered`, `queue_left`, `lease_dispatched` | Reported queue and dispatch facts. A route commit reserves a lease before dispatch. |
| `generation_exited` and `generation_replaced` | An old generation exit provides termination evidence for applicable owned work. Replacement qualifies a new generation and reports the old reservations released. |
| `first_content` and `request_completed` | Successful first ASGI content write and client terminal record. The terminal payload has client outcome, execution termination, measurement validity and available timing. |
| `lease_stopped_and_released` | Exact ticket stop evidence and release committed together through that path. Other termination evidence can precede release. |

Allowlist fields and epoch-local opaque aliases keep prompts, responses, raw identifiers, cache salts, paths, credentials and addresses out of the telemetry contract. Historical GPU replay has a separate partial request-span projection. It never feeds the live CPU event reducer.
