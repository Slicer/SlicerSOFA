# 4. ADRs are never edited once committed

Status: Proposed

Supersedes [0001](0001-record-architecture-decisions.md).

## Context

ADR 0001 made only Accepted ADRs immutable. That leaves a Proposed ADR open
to silent rewrites: its measurements, options or reasoning can change after
others have read and cited it, and the history of the decision is lost.

## Decision

Record decisions as short ADRs in `docs/adr/`, numbered, with Status,
Context, Decision and Consequences, as 0001 set out. Once committed, an ADR's
body is never edited, whatever its status, Proposed included. A changed,
completed or reversed decision is a new ADR that names the one it
supersedes. The index in `docs/adr/README.md` records which ADRs are
superseded.

## Consequences

Every version of a decision stays readable as it was written. Finishing a
Proposed ADR, for example adding measurements, takes a new ADR rather than
an edit, as 0003 did for 0002. Small fixes accumulate as new files.
