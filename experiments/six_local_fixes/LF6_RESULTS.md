# LF6 results: boundary ownership diagnosis

Date: 2026-12-09

**Decision: reject removing rank protection. The new local boundary tangent
intervention is not yet implemented or validated.** The present work diagnoses
existing ownership rules, preserves the original default, and provides paired
counterexamples for subsequent changes.

## Scope and reproducibility

The earlier claim of 118 lost solid-boundary points has not been reproduced from
its original input. These are newly constructed synthetic controls, not a
replacement exact replay. The initial 12-case cube/sheet diagnostic recovered every
body and designated face point and instead exposed sheet-to-volume absorption.

The expanded suite uses seven scenes, 20 seeds, two radial-noise levels (0 and 0.08
of body lattice pitch), and three variants: **280 distinct inputs, 840 fits**.
Within each input all variants use byte-identical coordinates, truth, point order,
and fit seed. Rotation and order also match across noise levels for the same seed.
All variants use `volume_aabb=True` and `reuse_relay_geometry=True`.
LF1 fallback is disabled throughout this suite.

The main tables below are from the successful clean-commit CI run
[48270722822](https://github.com/jerry-wnag/Waveguide/actions/runs/48270722822), at
`0b9f1955d7ca84a09506fa107698ecbd1f870f7c`.
Environment: Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1.
The separate local run and its differing numeric environment are discussed below.

## Geometries and what they test

| Scene | Construction and purpose |
|---|---|
| `face45` | 11×11×11 solid cube, 142 sheet points at 45°, shared contact-line coordinates owned by the body; 121 designated face points |
| `edge45` | Same cube, sheet meets the x=5/z=5 edge; the boundary metric tracks the union of both faces |
| `concave_u45` | U-shaped solid with two walls and a base; sheet extends from the right inner wall into the cavity without reaching the opposite wall |
| `thin_slab45` | Three body layers across thickness (363 body points) plus a 45° sheet; tests baseline volume-detection limits and ownership |
| `parallel_gap2` | Sheet parallel to a cube face, gap two body pitches; a near-gap pressure control within common neighborhood-connection scale |
| `parallel_gap4` | Same arrangement with gap four; a more separated control, not a claim of separation beyond every search radius |
| `body_only` | Cube without a sheet; checks erosion of a solid under the ownership flags |

On the U-shaped right inner wall, the local solid interior is in +x, while the
global body centroid is in -x relative to the wall. This deliberately exposes the
limitation of using a global centroid as a local orientation rule. No such rule is
used in the evaluated algorithms. Strict interior truth requires all 26 surrounding
lattice positions to belong to the solid, avoiding a six-axis-neighbor mistake at
reentrant corners. Truth is used only for evaluation, never by the estimator.

## Existing-flag ablation

- `baseline`: `soft_shell=False`.
- `soft_guard`: `soft_shell=True`, retaining `rank_guard=True` and exterior witnesses.
- `soft_no_rank`: `soft_shell=True, rank_guard=False`, retaining exterior witnesses.

Each row below aggregates 40 inputs (20 seeds × two noise levels). Point counts are
observations summed across cases, not independent sampled points. Body losses are
paired increments over each case's baseline, so pre-existing missed volume is not
misreported as a new ownership failure.

| Scene | Baseline sheet→3D | Guarded sheet→3D | Guarded new body loss | No-rank sheet→3D | No-rank new body loss |
|---|---:|---:|---:|---:|---:|
| `face45` | 1,243 | 1,074 | 0 | 225 | 1,636 |
| `edge45` | 340 | 91 | 0 | 9 | 2,404 |
| `concave_u45` | 1,071 | 1,047 | 0 | 262 | 1,954 |
| `thin_slab45` | 140 | 106 | 0 | 13 | 188 |
| `parallel_gap2` | 291 | 288 | 0 | 224 | 0 |
| `parallel_gap4` | 0 | 0 | 0 | 0 | 0 |
| `body_only` | 0 | 0 | 0 | 0 | 0 |

Across all 280 inputs, guarded ownership removes **479** sheet-to-3D observations
without introducing body loss or increasing sheet-to-3D counts. Removing rank
protection removes **2,352** sheet-to-3D observations but introduces **6,182** body
losses across **121/280** inputs. This violates the no-sacrificial-recovery rule.

The losses include strictly interior body points: 832 in face contacts, 1,315 in
edge contacts, 809 additional in U-shaped contacts, and 55 additional in thin slabs.
The problem extends beyond the outermost face. A surface channel can reclaim points
along an extension into the solid when rank protection is removed.

### The face-contact case in detail

For all 40 face-contact baselines, all 1,331 body points and all 121 designated
face points belong to the volume core and are finally labeled 3D. Neither missing
core admission nor later reassignment of true face points explains this fixture.
The baseline instead assigns 1,243/5,680 sheet-point observations to 3D (21.88%).
Guarded ownership reduces this to 1,074/5,680 (18.91%) with full body recall.
No-rank ownership reduces it to 225/5,680 (3.96%) but loses 1,636 body points.
Mean ARI is 0.843697, 0.866435, and 0.808210 respectively.

The initial saved 12 cases support a more specific mechanism: all 360 erroneous
sheet observations lie in the volume core; 319 are eligible, 359 are outside the
hard core, and one is hard. `fill_volume` preserves the initial ray-supported set
and applies eligibility only to newly added points. Thus initial support and
contact-contaminated local eligibility are distinct routes into the volume core.
These observations support a targeted ownership investigation; they do not prove
that a proposed tangent estimator already fixes it.

### Baseline detection failures remain visible

One U-shaped input has no baseline volume channel and misses all 1,265 body points.
Of the 40 thin-slab inputs, 36 have no volume channel; mean baseline body recall is
only 10%. Guarded ownership leaves these detection failures unchanged. The table's
zero *new* loss does not imply that these scenes are solved. The independent LF1
retry experiment recovers some of these bodies while introducing new sheet
absorption; see [LF1 results](LF1_RESULTS.md).

## Statistical and metric conventions

The runner reports paired seed-level deltas separately by geometry and noise
level, with 4,000 percentile-bootstrap resamples within each 20-seed stratum.
The complete intervals are in `results/lf6_paired_summary.json`; no confidence
interval treats point observations or all noise levels as independent samples.
For guarded face contact, the mean ARI increments are +0.01764 (clean; 95% paired
bootstrap interval [0.00916, 0.02687]) and +0.02784 (noise; [0.01601, 0.04040]).
Zero observed body losses in these finite families is not a universal safety proof.

Use `present_macro_f1` for the displayed dimension score. The legacy `macro_f1`
includes a missing 1D class and has a 2/3 ceiling in these 2D/3D scenes. No-sheet
cases have no sheet recall; any zero-denominator precision is a bookkeeping
convention, not a meaningful sheet-quality result. Fixed variant order and process
peak RSS do not establish calibrated relative speed or per-fit peak memory.

## Cross-environment reproduction limit

The local run used Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0 / scikit-learn 1.8.0.
Its 280 input arrays and all 49 recorded source hashes match the clean CI run.
Nevertheless, only **730/840** fits have identical final labels and dimensions
across the two environments; **47/280** inputs differ in at least one variant.
There are actual dimension and partition changes, not only display rounding or
cluster-number permutations. We have not isolated a single package, compiler or
hardware cause.

| Variant | Identical final labels and dimensions / 280 |
|---|---:|
| Baseline | 248 |
| Guarded soft ownership | 249 |
| Soft ownership without rank guard | 233 |

The qualitative decisions agree. Locally, guarded ownership removes 485 sheet
errors with no new body loss; CI removes 479. No-rank ownership adds 6,172 body
losses locally and 6,182 in CI. Reports must not mix these two sets of counts.
Cross-environment pointwise reproducibility remains unresolved and belongs in the
separate ordering/numeric reproducibility investigation; no ordering change was
bundled into LF1 or LF6 here.

## Decision and next evidence needed

1. Preserve default ownership and rank protection. Reject `rank_guard=False` as a
   general fix despite its improved sheet recall.
2. Keep guarded soft ownership as a limited candidate: it helps these families,
   leaves most face-contact absorption unresolved, and has not been promoted to
   the frozen algorithm.
3. A future LF6 rule should use local solid/interior evidence to distinguish the
   external continuation of a sheet from its extension into real volume. Test the
   same concave wall, edge, slab, gap and body-only inputs before adding combinations.
4. Recover the original 118-point case before claiming that particular defect is
   reproduced or fixed. The current fixture cannot substantiate such a claim.

## Evidence

- `benchmarks/run_lf6_paired_diagnostic.py`: exact fixture, pairing and metric code.
- `results/lf6_paired_cases.csv`: 840 CI rows with coordinate and prediction hashes.
- `results/lf6_paired_summary.json`: full stratified means, deltas and intervals.
- `results/lf6_cross_environment_receipt.json`: concise provenance/comparison result.
- Raw bundle: both environments' full NPZ, metrics and manifests, plus the detailed
  cross-environment comparison and independent LF1 boundary controls.
- CI artifact `16267751995`, ZIP SHA-256
  `7c6dc84cbef1d969bb5eef14768b4a50f469a53b799af011a928eab900ae2edf`.
