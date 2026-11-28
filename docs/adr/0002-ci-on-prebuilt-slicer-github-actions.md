# 2. CI on a prebuilt Slicer with GitHub Actions

Status: Proposed

## Context

Nothing builds or tests SlicerSOFA except the Slicer extensions factory. A
change is first compiled at the nightly factory build, a day later, on
machines shared with every other extension, and a failure there shows up as
a truncated CDash log (see `AGENTS.md`). The SOFA superbuild is the long pole:
factory compile times of 43 to 94 minutes.

Slicer is moving extension builds to GitHub Actions (Slicer#9391, Slicer#9550).
A pre-upstream implementation publishes a prebuilt Slicer `main` build tree
(Linux: Qt 5.15.2) as a rolling `nightly` release, with a composite action,
`setup-slicer-build`, that restores it, and a reusable `extension-build.yml`.
That reusable workflow has a 120-minute timeout and a 1 GB compiler cache,
which a cold SOFA build does not fit.

## Options

- **A.** Call the reusable `extension-build.yml` once it accepts a longer
  timeout and a larger compiler cache. Least to maintain; blocked on upstream
  inputs.
- **B.** Our own job on `setup-slicer-build`: restore, configure, build, test,
  with our own ccache. Works today; we maintain about 150 lines of workflow.
- **C.** Status quo: the factory only.

## Decision

Pending the measurements below. The pilot implements B
(`.github/workflows/linux-build-pilot.yml`), Linux only, on its own branch.

## Consequences

- With A or B, a PR gets a Linux build and the ctest suite before merge.
  Linux only: macOS and Windows remain the factory's.
- The prebuilt tree is Slicer `main`, so this checks against Preview, not
  the stable release.
- B depends on an action and a release outside Slicer/Slicer until upstreamed;
  the action is pinned by commit, but the `nightly` release it restores rolls.
- A cold build (a SOFA pin bump, or an evicted cache) costs hours of runner
  time; GitHub-hosted runners are free for public repositories.

## Measurements

Pending: cold and warm runs of the pilot on `ubuntu-22.04` (4 vCPU, 16 GB).
