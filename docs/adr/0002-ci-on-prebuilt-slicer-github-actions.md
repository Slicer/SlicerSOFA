# 2. CI on a prebuilt Slicer with GitHub Actions

Status: Accepted

## Context

Nothing built or tested SlicerSOFA except the Slicer extensions factory. A
change was first compiled at the nightly factory build, a day later, on
machines shared with every other extension, and a failure there shows up as
a truncated CDash log (see `AGENTS.md`). The SOFA superbuild is the long pole:
factory compile times of 43 to 94 minutes.

Slicer is moving extension builds to GitHub Actions (Slicer#9391, Slicer#9550).
A pre-upstream implementation publishes a prebuilt Slicer `main` build tree
(Linux: Qt 5.15.2) as a rolling `nightly` release, with a composite action,
`setup-slicer-build`, that restores it, and a reusable `extension-build.yml`
with a 120-minute timeout and a 1 GB compiler cache. A cold SOFA build was
estimated at 2 to 3 hours on a hosted runner, which would not fit.

## Options

- **A.** Call the reusable `extension-build.yml`. Least to maintain.
- **B.** Our own job on `setup-slicer-build`: restore, configure, build and
  test, with our own ccache. About 200 lines of workflow to maintain.
- **C.** Status quo: the factory only.

## Measurements

B was run on a pilot branch on GitHub-hosted `ubuntu-22.04` (4 vCPU, 16 GB),
`-j4`, against Slicer 5.13 r35472 (nightly of Slicer commit 68b9374, Qt
5.15.2), SOFA pin 389df63, ccache 4.13. Seconds per phase, from the job's own
timers:

| Phase | Cold (run 46127647034) | Warm (run 46130388725) |
|---|---:|---:|
| Restore: free disk, packages, CMake, Slicer tree, Qt | 214 | 271 |
| Configure (outer superbuild) | 11 | 12 |
| Superbuild dependencies (Boost, Eigen3, GLEW, tinyxml2, pybind11) | 23 | 22 |
| SOFA: configure and build, with plugins and SofaPython3 | 1717 | 156 |
| Extension (inner build) | 6 | 6 |
| Tests: 10 registered, 10 passed | 19 | 19 |
| **Job total** | **1992 (33 min)** | **491 (8 min)** |

- ccache: 1.3% hits cold, **91% warm** (1223 of 1344). SOFA's CMake cache
  records `ccache` as its launcher, so the inner external project is cached.
  The compressed cache is **0.2 GB**.
- Peak memory 4.1 GB cold and 1.2 GB warm, with no swap; `-j4` has headroom.
  Disk use peaked at 42 GB of 146 GB after freeing disk space.
- SOFA's build ran 1406 ninja steps, so the cold number is a real full build.
  It is faster than the estimate and than the factory.

## Decision

B now, as a non-required check (`.github/workflows/linux-build-pilot.yml`):
on pushes to `preview` and `main`, on pull requests, weekly, and by hand.
Move to A once `extension-build.yml` is in Slicer/Slicer: the measured cold
job (33 min) fits its 120-minute timeout and the cache (0.2 GB) its 1 GB, so
the limits that ruled it out do not hold.

## Consequences

- A pull request gets a Linux build and all 10 tests in about 8 minutes, or
  about 35 minutes when the SuperBuild changes or the cache is cold.
- Linux and Slicer `main` (Qt 5.15) only. macOS, Windows and the stable
  release remain the factory's.
- Until upstreamed, the job depends on a fork's action (pinned by commit) and
  on its rolling `nightly` release; the weekly run catches that moving.
- The job does not package or load the extension. A also does those, so
  moving to A may surface failures this job cannot see.
