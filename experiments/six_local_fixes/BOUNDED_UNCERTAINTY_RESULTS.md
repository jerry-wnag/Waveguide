# Bounded uncertainty calibration: geometry survives, ownership remains open

Date: 2026-12-09. Research branch: `exp/six-local-fixes-20261209`.

## Decision

The bounded-uncertainty audit is implemented and the full local matrix is complete:
**14 fixed base scenes × 20 paired seed/pose realizations × 5 error budgets =
1,400 input runs**. The audit has mathematical bounds for frozen candidate
geometry and finite proximity queries. It does **not** establish physical filling
or object membership, and it does not replace production segmentation.

Keep the nominal inball ratio at **1.18**, keep fallback **disabled**, and retain
abstention when the available evidence cannot support the requested claim. No
production source, `main`, or `v1.0.0` was changed in this phase.

The substantive failure mode is a mixed solid/sheet witness near a concave wall.
A valid inball and all 28 proximity queries pass although approximately **64% of
the ball lies in the concave cavity**, outside the fixture's solid. This is a
structural counterexample to interpreting finite nearby support as filled volume.
It is not an inradius-bound violation or a disagreement confined to point IDs.

## 1. What was corrected and implemented

The earlier provisional `spacing_observed + 2*U` expression was not a general
bound for the real WG spacing statistic. Its outer median can change which
neighbors supply their own pitch values. A six-point counterexample changes
spacing from 0.555 to about 1.05208 under a maximum point displacement of only
`2e-6`. The revised envelope covers every feasible outer-neighbor identity and
the possible `ChordProbe._calibrate` branch.

The independent mathematical derivation is in
[UNCERTAINTY_BOUND_DERIVATION.md](UNCERTAINTY_BOUND_DERIVATION.md). The executable
components are:

- `uncertainty_bounds.py`: adaptive spacing lower/upper bounds and tetrahedron
  geometry for fixed corresponding point identities.
- `inball_capture.py`: a scoped observer that preserves the original return
  values, native support calls, diagnostics and fit state. It records endpoint
  raw point IDs and frozen convex-combination coefficients.
- `benchmarks/run_bounded_uncertainty.py`: nominal full fits, bounded-noise audits,
  paired raw arrays, margins, overlay diagnostics and provenance.
- `benchmarks/summarize_bounded_uncertainty.py`: descriptive aggregates and paired
  seed-level intervals, without changing the original run manifest.
- `benchmarks/inspect_uncertainty_counterexample.py`: reproducible structural
  inspection of the concave-wall counterexample.

Only witnesses that the unchanged nominal run **actually tested and passed** may
be retained by the audit. A separately computed KD pass for an untested candidate
does not enter this set. The observer records all candidates arriving at
`inball_test`, but does not claim they exhaust all possible tetrahedra in the cloud.

### The local gates

For a frozen corresponding tetrahedron with observed inradius `r`, known common
Euclidean point-displacement bound `U`, and calibrated spacing envelope `[s_L,s_U]`:

1. Require `r - U > 1.18 * .94 * s_U` for radius versus scale.
2. Keep each original world-coordinate stencil query inside the common inball:
   `query_radius + U < r`. For the original stencil, `query_radius = .96*r`.
3. Require `max_observed_query_distance + U < .94 * s_L` for finite support.
4. For a corresponding target sample's containment diagnostic, require
   `distance(observed_point, observed_center) + 2*U < r`.

All comparisons include an explicit numerical margin. The inequalities have an
exact-real mathematical proof; their float64 implementation is not an interval
arithmetic or machine-verification proof.

Unknown budgets, invalid endpoint provenance and possible point coalescence
abstain. In particular, the global minimum observed separation must exceed `2*U`
before claiming that arbitrary allowed perturbations preserve the point
population seen by `np.unique`.

## 2. Experimental design and scope

The five budgets are `U/s_ref = 0, .025, .05, .10, .20`. Here `s_ref` is the median
second-other-neighbor distance of the fixed, unique clean base scene. It is a
declared **generator unit**, not an estimate of sensor noise and not necessarily
every object's local spacing. It equals 1 for the lattice controls, 4 for the CAD
cloud, approximately .834575 for the hollow sphere, and .998843 for the bent sheet.

For each seed, the clean coordinates, rotation, ordering, perturbation directions
and radial fractions are identical across all five budgets; only the multiplier
`U` changes. Every generated displacement has Euclidean norm at most `U`. Truth
labels do not select candidates, scales, bounds or thresholds.

The CAD file is the repository's 5,404-point coordinate sample. This experiment
declares the bound on **additional synthetic perturbation around that reference
cloud**. It does not claim that all error already present in a physical measurement
is known. This is a new bounded-noise design, not a replay of the archived 120 CAD
cases or the missing original 118-point boundary case.

| Family | Base scenes | Purpose |
|---|---|---|
| Solid/sheet boundaries | `face45`, `edge45`, `concave_u45`, `thin_slab45` | Contacts, corners, concavity, weak thickness |
| Separate neighbors | `parallel_gap2`, `parallel_gap4` | Nearby sheet absorption |
| Positive solids | `body_only`, `cube_corner` | Retention of ordinary volumetric witnesses |
| Surface-only negatives | `orthogonal_sheets`, `hollow_sphere`, `flat_sheet`, `bent_sheet` | Avoid equating a convex hull with a solid |
| Isolated contamination | `body_flypoints` | 40 isolated outliers added to 1,331 body points, approximately 3% |
| CAD | `cad_grid` | Mixed 1D/2D/3D reference geometry |

The 1,400 runs are not 1,400 independent physical geometries. There are 14 fixed
base clouds with repeated pose/seed/noise realizations. Candidate and point counts
below are descriptive totals, not independent statistical sample sizes.

## 3. Main local results

The run captured **3,476,513 pre-inball candidates**, including **38,254 witnesses
actually passed by the original nominal test**. The radius/scale gate retained
22,506, and the fixed finite-support gates retained 21,608.

Each table row contains 280 input runs and 316,520 true body-point observations.
"Body retained" means the intersection of the original 3D output with the audited
inball containment diagnostic. It is **not** a new claim of certified physical
membership, and it is not the recall of a modified production algorithm.

| `U/s_ref` | Original passed witnesses | Radius/scale pass | Finite-support pass | Body retained | Conditional body coverage | Non-body retained |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7,464 | 7,464 | 7,464 | 20,106 | 6.3522% | 2 |
| .025 | 7,456 | 7,347 | 7,347 | 18,238 | 5.7620% | 0 |
| .05 | 8,003 | 7,695 | 6,797 | 16,564 | 5.2332% | 0 |
| .10 | 7,762 | 0 | 0 | 0 | 0% | 0 |
| .20 | 7,569 | 0 | 0 | 0 | 0% | 0 |

The original full outputs have 1,964 / 2,078 / 2,128 / 2,650 / 3,545 non-body
observations assigned 3D across these five levels. The geometric overlay is a
subset of those outputs by construction. Its absence of **new** inclusions is
therefore a set-inclusion property, not independent evidence of a general safety
guarantee. In particular, no precision is reported when nothing is retained;
the machine-readable value is `null`, not 100%.

The low coverage has a clear scope: this audit retains only points directly inside
the bounded inballs that were actually examined. It does not propagate that
evidence through the full volume core, merges, boundary extension or final nearest
label completion. Even at zero additional noise, most nominal 3D assignments lie
outside this limited collection of audited balls.

![Local uncertainty calibration](results/bounded_uncertainty_overview.svg)

### Why the higher budgets abstain

At `.10` and `.20`, every original nominal witness has a negative radius/scale
margin. The largest margins are approximately **−0.06325** and **−0.38470**,
respectively. The radius/scale gate alone therefore removes all of them, before
the fixed-stencil conditions can determine the result.

At `.20`, 33 clouds additionally fail the population-stability sufficient condition
(20 CAD and 13 hollow-sphere clouds). This is an additional reason to withhold
the pipeline claim, not the explanation for all high-budget rejections.

The original `chord_decode` stops after a nominal success, and `inball_test` stops
after a passing batch. Later radii and later witnesses may not have been examined.
Consequently, these zero-retention results mean **the observed, actually accepted
witness set lacks the required margins**. They do not prove that no other safe
candidate exists or that the entire cloud is unidentifiable.

The original stencil also has an intrinsic common-ball requirement `U < .04*r`.
This is a design limit of frozen queries, not a universal noise threshold. At
`.05`, 898 geometry-passing witnesses fail the finite-support distance margin;
none of the geometry-passing witnesses in this run fail query containment first.

### Per-family findings

- All 400 surface-only negative inputs have zero nominal volume witnesses and
  zero full-output false 3D assignments. This is evidence for these fixed controls,
  not a universal shell/sheet exclusion theorem.
- Thin-slab contacts have only 16 original nominal witness passes across 100 runs;
  none survives the conservative gate. A thin real solid can correctly remain
  unsupported at this resolution.
- CAD retains at least one finite-support witness in 20/20 zero-budget runs,
  10/20 at `.025`, 4/20 at `.05`, and zero at the two higher budgets. The audit does
  not lower `1.18` to recover the lost cases.
- The fly-point control's original output assigns 3D to 3,551 outlier observations
  across the 100 runs. None lies in the retained supported-ball diagnostic. Most
  real body points also remain outside that diagnostic; this is not an LF5 release.
- The concave solid/sheet family exposes the physical interpretation failure
  described below, including at zero added coordinate noise.

## 4. The concave-wall counterexample is about mixed geometry

The residual non-body coverage is in `concave_u45`, seed 73105, `U=0`. The raw
case is `cases/concave_u45_s73105_u000.npz`. A responsible inball has radius
approximately 1.146, versus a nominal tolerance of .94. Its frozen endpoint
provenance is valid and the independent tetrahedron face checks agree with its
reported inradius.

However, the tetrahedron combines support from different structures: two of its
three interpolated endpoints come from sheet-to-sheet segments, and one from a
body-to-body segment; the seed lies on the solid's inner wall. The convex hull
spans part of the concave cavity.

Of the 28 fixed queries, 15 lie outside the physical solid defined by the fixture.
All still find nearby samples within .94: their nearest supports comprise 20
body samples and 8 sheet samples. The largest nearest distance is about .8123.
The inball center lies on the cavity side of the wall, and a spherical-cap
calculation puts approximately 64.06% of its volume outside the solid.

![Concave-wall mixed-support counterexample](results/bounded_uncertainty_counterexample.svg)

The geometry checks are doing what they claim: they verify a convex hull and
finite nearby support. The physical conclusion fails because the supporting
samples do not establish that one object fills that hull. Treating this diagnostic
as a final ownership rule would fail the conservative gate. The implementation
therefore leaves every `physical_ownership_state` as `unresolved`.

The counterexample receipt records the input hash, responsible candidate,
endpoint support identities, tetrahedron face distances, query membership and
the exact spherical-cap calculation in
[bounded_uncertainty_counterexample.json](results/bounded_uncertainty_counterexample.json).

## 5. Paired statistics and validation

[bounded_uncertainty_paired.json](results/bounded_uncertainty_paired.json) contains
all 70 scene/noise strata. Each interval resamples the **20 complete paired
seed rows**, 4,000 times, comparing the supported overlay with both the original
full 3D output and the nominal-ball overlay. No point or overlapping witness is
treated as an independent observation. Intervals are pointwise 95% percentile
bootstrap intervals without multiplicity adjustment and apply to this fixed-scene
seed/pose/noise design.

For `face45` at `.05`, the supported overlay loses 1.6717 percentage points of
body coverage relative to the nominal-ball overlay, with interval
`[-1.9985, -1.3449]` percentage points. This measures the additional conservative
filter on the same candidates. Comparing it with the full baseline instead gives
a much larger coverage loss because the baseline includes propagation and other
regions outside the audited balls; those quantities must not be conflated.

Validation completed:

- **26 tests passed:** 11 bound/geometry tests, 7 audit tests, 4 transparent-capture
  tests and the 4 existing LF1 state tests. Twenty-two tests are new in this phase.
- Corresponding clean vertices and inradii satisfy the derived bounds in all
  1,400 runs; the actual clean calibrated spacing lies within the envelope.
- Every fixed observed fit was audited against all five declared budgets.
  Increasing `U` never adds a retained witness. This is separate from candidate
  changes when fitting newly perturbed observations.
- Unknown-budget audits abstain in all runs. No invalid endpoint provenance was
  accepted. The tests also exercise invalid identities, non-convex weights,
  excessive reconstruction error and potential point collisions.
- All 1,400 NPZ hashes, 52 execution-source hashes and the CAD input hash were
  independently checked. Raw-mask counts and subset relations agree with all
  70 strata. The original fit predictions are preserved in every NPZ.

## 6. Publication, reproducibility and remaining boundary

Implementation commit:
[`9c37832d12b6004fc37422ace4a36772a3fffdaa`](https://github.com/jerry-wnag/Waveguide/commit/9c37832d12b6004fc37422ace4a36772a3fffdaa).
The branch-only workflow checks out the triggering SHA and pins NumPy 2.3.5,
SciPy 1.17.0 and scikit-learn 1.8.0. The local interpreter is Python 3.12.16.

[CI run 48280325371](https://github.com/jerry-wnag/Waveguide/actions/runs/48280325371)
completed the same 1,400-run matrix and all tests successfully. Its artifact is
`wg-bounded-uncertainty`, ID 16271103259. Workflow success means the stated tests
and calibration completed; it does not establish end-to-end physical purity.

The downloaded CI artifact's SHA-256 is
`10ebd1745d8b6acbf025e43b4a40fe8e5f43ff1d4fe2b0e6fa6c5345b80d7293`.
All 1,400 CI NPZ hashes verify. All 52 source hashes, declared inputs, and per-case
clean/observed input hashes match the local run. Comparing 61 non-timing CSV
fields for every case gives zero differing cells. This is a calibration-metric
agreement check; it does not assert byte-identical NPZ files or pointwise
prediction arrays. See [the validation receipt](results/bounded_uncertainty_validation.json).

The local run started from `7071c55...` with the new implementation in the working
tree. Its original manifest preserves that fact. Source-hash verification ties
the executed files to the subsequently published implementation; no receipt
rewrites the run as having started on a clean later commit.

Frozen refs remain:

- `main`: `62be5d989e3d39d7dfb66fef8896d19f55ea1706`.
- `v1.0.0`: `d9c8900c7872a5870e236983bc48337bdcf7dc74`.

This stage supplies the error envelopes and a reproducible reason to withhold
unsupported claims. The next unresolved requirement is **ownership of the
witnesses themselves and separation from competing lower-dimensional structure**.
Any later physical acceptance rule must state its sampling/contamination model,
survive the concave mixed-support counterexample, preserve explicit abstention,
and avoid reintroducing force-filled labels as if the local inball bound covered
the whole fit. No threshold relaxation is justified by this experiment.
