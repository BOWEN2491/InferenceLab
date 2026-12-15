# InferenceLab Engineering Guide

## Work scope and ownership

- Apply Minimum Necessary Work. Agree on the engineering goal, verification and boundaries before making changes. Keep unrelated work and evidence intact.
- Apply Semantic Discoverability. Name modules by responsibility and let the package supply context. Justify generic names or stage-numbered historical names in the project architecture map.
- Keep modules cohesive and dependencies pointed toward stable contracts. Control owns admission, dispatch and leases. The Gateway owns HTTP outcomes and timing. Telemetry projects those facts. The UI presents backend assertions.
- Document the current authority, inputs, outputs and important invariants in module headers. Keep implementation comments focused on behavior and why it is required.
- The CPU Demo, telemetry and frontend-serving paths must stay independent of real GPU supervisors, cloud controllers and heavyweight inference libraries. Keep observation and display free of operational mutations.

## Four documentation layers

1. README explains the project, quickstart, architecture, evidence and limits.
2. Architecture explains dependency direction, ownership, the repository map, protected interfaces and the source reading order. Technical contracts and measurement definitions have their own linked documents.
3. Module headers explain responsibilities, dependencies and authority.
4. Important implementation symbols document behavior, non-obvious design constraints and invariants.

Synchronize affected layers when a change crosses a boundary or changes a measurement definition. Refer to the authoritative source instead of copying experiment facts into multiple documents.

## Testing and evidence

- Verify through the normal entry point. For serving changes, preserve admission, cancellation, cleanup and other established caller behavior. For Flight Recorder changes, run the reducer contract and exercise the native browser path.
- Use repeatable workloads and pin or record relevant versions, seeds, units, definitions, populations and analysis rules. Report synthetic fixtures separately from real model inference. Include negative results and missing observations.
- Keep historical CLI behavior, seeds, measurement semantics, dependent source and seals intact. Refer to protected files in the architecture document before altering them. Raw requests, responses, traces and private operational evidence belong outside the repository.
- Review the actual diff, test and build statuses, source paths and reviewed evidence. Run the architecture checker. Record platform and environment limitations.

## Local file safety

- Delete only one explicitly authorized file at a known path per operation. Bulk or recursive deletion requires manual owner handling. Limit cleanup to the current temporary workspace. Never clear a drive or workspace root.
- Protect credentials and private data. Report scanner findings by category and filename only. Public artifacts use an explicit allowlist and require review before publication.
