# 1. Record architecture decisions

Status: Accepted

## Context

SlicerSOFA's decisions (SOFA pins, how dependencies are provided, how it is
built and tested) are scattered across commit messages, PRs and issues, so
they get re-argued. A record that is later rewritten is no better: the
reasoning that was read and cited is lost.

## Decision

Record decisions as short ADRs in `docs/adr/`, numbered, each with Status,
Context, Decision and Consequences. An ADR is published, as Accepted, when it
is merged. After that its body is never edited: a changed or reversed decision
is a new ADR that names the one it supersedes, and only the old one's Status
line changes, to Superseded by N. `docs/adr/README.md` indexes them.

## Consequences

The reason behind a decision is found next to the code, as it was written.
Writing one costs a few paragraphs, so trivial choices stay out. Revising a
decision costs a new file rather than an edit.
