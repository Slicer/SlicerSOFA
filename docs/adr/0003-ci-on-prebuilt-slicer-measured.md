# 3. CI on a prebuilt Slicer with GitHub Actions, measured

Status: Proposed

Supersedes [0002](0002-ci-on-prebuilt-slicer-github-actions.md).

## Context

ADR 0002 proposed a Linux build-and-test job on a prebuilt Slicer tree and
left the choice open pending measurements. It rejected the reusable
`extension-build.yml` for now on the assumption that a cold SOFA build would
not fit its 120-minute timeout and 1 GB compiler cache. The pilot
(`.github/workflows/linux-build-pilot.yml`, option B) has now run.

## Measurements

GitHub-hosted `ubuntu-22.04` (4 vCPU, 16 GB), `-j4`, Slicer 5.13 r35472
(nightly of Slicer commit 68b9374, Qt 5.15.2), SOFA pin 389df63, ccache 4.13.
Seconds per phase, from the job's own timers:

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
  It is faster than the estimate (2–3 h) and than the factory (43–94 min).

## Decision

Option A: use the reusable `extension-build.yml` once it is in Slicer/Slicer.
The measured cold job (33 min) fits its 120-minute timeout, and the cache
(0.2 GB) fits its 1 GB, so neither blocker assumed in 0002 holds.
Until then, keep option B (the pilot job) as a non-required check.

## Consequences

- A PR gets a Linux build and all 10 tests in about 8 minutes, or about
  35 minutes when the SuperBuild changes.
- Linux and Slicer `main` (Qt 5.15) only. macOS, Windows and the stable
  release remain the factory's.
- Until upstreamed, the job depends on a fork's action (pinned by commit) and
  on its rolling `nightly` release.
- The pilot did not package or load the extension. A also does those, so
  moving to A may surface failures the pilot could not see.
