# WG Local Fixes — isolated experiment branch

This branch is an experimental copy rooted at the immutable `v1.0.0` commit
`d9c8900c7872a5870e236983bc48337bdcf7dc74`. It is not the paper implementation.
Do not merge this branch into `main` or retag `v1.0.0` without a separate review.

## Baseline and invariants

- Baseline tag: `v1.0.0` (commit above).
- Frozen source, published tables, and reference predictions remain untouched.
- Every experiment must run baseline and variant on byte-identical inputs, labels,
  point order, random seeds, and parameter budgets.
- Store raw per-point labels/dimensions, per-case metrics, runtime, configuration,
  and SHA-256 hashes. Report paired differences and failures, not only means.
- Each fix is first tested alone. Combinations are allowed only after individual
  effects and interactions are measured.
- A proposed fix is rejected if it improves recall by increasing false 3D
  assignments, low-dimensional absorption, or contact merges beyond the baseline.

## Work packages

| ID | Hypothesis / intervention | Primary target | Mandatory negative controls |
|---|---|---|---|
| LF1 | Pivoted-QR / max-volume candidate simplex search; separately test high-start / low-continue hysteresis | FreeCAD thickness/jitter near the existing certification threshold | tri-sheet intersection, thin sheet, 45-degree contact, seed/order permutations |
| LF2 | Reach-bounded multi-scale occupancy escalation after a single-scale miss | ABC uniform-random interior sampling | three orthogonal sheets, hollow/open structures, close separate solids, contact poses |
| LF3 | Angular-sector / orthogonal-complement neighbor supplementation for scan-line anisotropy | synthetic scan-line surfaces and LiDAR-like anisotropic clouds | isotropic clouds, curves, crossed sheets, strongly curved surfaces |
| LF4 | Curvature-adaptive probe step from local quadratic/Darboux curvature estimate | smooth arcs, rounded corners, tubes | straight filaments, sharp corners, noisy curves, close parallel curves |
| LF5 | Robust local outlier score; flagged points cannot seed or witness occupancy unless supported | 1–3% isolated fly-point contamination | legitimate rare filaments, sparse endpoints, nonuniform density, thin sheets |
| LF6 | Explicit boundary tangent estimate from local shell geometry, oriented by core evidence | 45-degree oblique sheet/body contact | concave boundaries, corners, thin slabs, nearby parallel surfaces |

## Important design constraints

1. **No presumed solvability.** The six cases are testable hypotheses, not established
   algorithmic defects. Information-theoretic separability must be demonstrated for
   each generated case and recorded as a data-generation property.
2. **LF1 is two sub-ablation factors.** Search improvement and hysteresis must not be
   bundled in the first comparison. Hysteresis can introduce path dependence and
   leak a weak candidate into a channel; test both false acceptance and recovery.
3. **LF2 is not unconstrained radius inflation.** The scale ceiling must be tied to
   an independently measured local geometric separation/reach bound. If no safe
   bound is available, mark the case unsupported rather than expanding until a
   positive occupancy result appears.
4. **LF3 must not assume the unknown tangent direction.** Use a seed-independent
   multi-directional candidate search or an explicitly measured initial direction;
   measure failure when the scan-line orientation is unknown.
5. **LF5 is witness eligibility, not point deletion.** Never remove a legitimate
   rare structure solely because it has low local density. Preserve all input points
   and report how many were barred from seeding/witnessing.
6. **LF6 needs a boundary normal, not merely a global core-centroid vector.** Estimate
   normals locally and orient them using core/interior evidence. The proposed
   centroid vector is a fallback whose concave-boundary failure must be tested.
7. **Order sensitivity is a separate engineering ablation (LF7).** Sort seed
   candidates using a rigid-motion-invariant score with deterministic tie-breaking;
   test point permutations and rotations. Do not count this as one of the six fixes.

## Evaluation protocol

For each target and negative control, run at least 20 paired seeds where stochastic
sampling is involved. Report:
- dimension macro-F1 and per-dimension precision/recall;
- instance ARI / IoU where instance truth exists;
- false-volume rate, low-dimensional-to-volume absorption, and cross-object merge rate;
- coverage / abstention, number of accepted witnesses, and shell recovery;
- wall-clock and CPU time, peak memory, and candidate-search counts;
- paired seed-level deltas and confidence intervals.

Use the exact archived CAD and ABC inputs where available. Generate separate
synthetic controls for scan-line anisotropy, curvature, and fly-point contamination.
Do not replace archived inputs or overwrite reference CSV/NPZ files.

## Status

As of 2026-12-09:

| Package | Status | Decision |
|---|---|---|
| LF1 threshold/retry | 120-case CAD pointwise parity passed; independent boundary controls failed the no-new-absorption gate | Keep default 1.18 and fallback disabled; retain retry only as an experimental CAD-domain ablation |
| LF1 QR search | Frozen code already enumerates candidate 3-cliques | No evidence justifies a QR replacement as the recall fix |
| LF1 hysteresis | The implemented whole-fit retry is not propagation hysteresis | Not validated |
| LF6 | 280 paired inputs / 840 fits; existing ownership flags diagnosed | Reject removing rank protection; a new local boundary tangent rule is not yet implemented or validated |
| Bounded uncertainty | 1,400 inputs; actual frozen witnesses audited with proven local radius/scale bounds | Retain as a geometry/support diagnostic; physical ownership remains unresolved |
| Fixed-U bounded search | 1,400 paired clouds; cheap audit, safe pruning, existing-bank search and two equal-budget supplementary controls | Existing-bank search adds 254 offline conditional witnesses; additional rays add no witness-positive clouds; retain physical abstention |
| Final clustering quality | Exact frozen replay on all 1,400 controls plus 42 published native/CAD cases | No changed final labels or dimensions; every defined ARI/NMI/F1/IoU delta is zero; previous false absorption and CAD failures remain |
| LF2–LF5, LF7 | Not implemented in this branch | No new claims |

See [LF1 results](LF1_RESULTS.md) and [LF6 results](LF6_RESULTS.md).
The complete [frozen-versus-current clustering comparison](BOUNDED_PROBE_CLUSTERING_RESULTS.md)
reports actual ARI, NMI, AMI, pairwise F1, object IoU, dimension errors, noise
absorption and coverage. The increased diagnostic witness count has not been
converted into a new label or abstention rule.
The earlier 118-point boundary-loss input has not been recovered; the synthetic
controls are explicitly a separate family.

## LF1 pilot implementation (2026-12-09)

Code inspection found that the frozen chord path already:
- enumerates every 3-clique in the observed chord-support graph (not a single greedy triple);
- computes each tetrahedron's true inradius and visits candidates in descending inradius;
- rejects candidates below the hard `1.18 * eps` threshold;
- tests a 28-direction stencil at 96% of the candidate inradius.

Therefore, a pivoted-QR selector is not yet justified as a recall fix: it would re-order or prune a candidate set that is already exhaustively enumerated under the observed graph. The first LF1 pilot instead exposes the inradius threshold as an experimental parameter and measures its effect at 1.18, 1.10, 1.00, and 0.90 times `eps`. This is a threshold-sensitivity test, not the full hysteresis proposal.

The isolated runner is `benchmarks/run_lf1_inball_ablation.py`. It pairs all thresholds on:
- the repository's FreeCAD point sample, with the existing six-trial design (three clean, three with the repository's bounded 8% jitter);
- orthogonal-sheet, cube-corner, hollow-sphere, flat-sheet, and curved-sheet controls.

The runner writes results to a temporary output directory and the branch-only GitHub Actions workflow uploads them as an artifact. The frozen source and archived reference outputs are read-only.

## LF1 decision

The historical sweep comprised **3,552 certification decisions on 888 clouds**:
456 negative clouds and 432 cube-corner positive clouds, each at four thresholds.
These are not 3,552 independent negative inputs.

Integrated retry now matches the external fresh-instance procedure pointwise on
120 archived CAD cases; 117 untriggered cases remain identical. Retry state,
rejection, exception, and mutable-RNG handling have dedicated regression checks.

However, the local independent thin-slab and concave-contact controls expose new absorption:
22 adopted retries introduce 700 additional sheet-to-3D assignments while recovering
8,888 true body-point observations. This fails the predeclared no-new-absorption
gate. A successful CAD replay does not justify general adoption. The global
threshold remains 1.18 and fallback remains disabled by default.

## Reproduction

`benchmarks/run_lf1_inball_ablation.py --acceptance-only` saves exact inputs and
raw/refined predictions for the CAD acceptance check. The full mode also runs the
threshold sweep and certification controls. The CAD archive is pinned to commit
`105ca8ed8087a399fdf8ed75ea4eb2d64280b8a1`.

`benchmarks/run_lf6_paired_diagnostic.py --trials 20` saves paired results for seven
boundary/control scenes. `benchmarks/run_lf1_boundary_controls.py` then evaluates
LF1 alone on saved cases whose high-threshold baseline formed no volume channel.
It reports experiment completion separately from the failed safety gate.

Branch-only workflows check out the triggering commit SHA, not a moving branch.
Raw predictions, inputs, manifests, and hashes are retained in the delivered
experiment bundle; compact evidence is in [results](results/).


## Numerical reproducibility limit

Same-environment LF1 pointwise acceptance passes both locally and in fixed-commit
CI. Across environments, only 112/120 CAD cases per compared arm have all four
raw/refined arrays identical; 730/840 LF6 fits have identical final labels and dimensions. CI
matches the archived CAD frozen-reference tolerances in 83/84 cases; the local run
matches 84/84 exactly. Inputs and source hashes agree, but runtime/dependency builds
differ. This remains an unresolved reproducibility issue, not evidence that the
frozen default can be changed. Experiment completion and a green workflow do not
by themselves constitute adoption or frozen-reference acceptance.

## Conservative uncertainty principle

The governing decision rule is now written in
[`CONSERVATIVE_UNCERTAINTY_PROTOCOL.md`](CONSERVATIVE_UNCERTAINTY_PROTOCOL.md):
use bounded sampling/noise/numerical uncertainty envelopes, distinguish
compatibility from certification, and abstain when admissible explanations
overlap. Prefer low contamination over nominal recall. LF1 fallback remains
disabled by default; LF6 rank-guard removal remains rejected. Do not begin
recall-oriented tuning until the conservative negative-control gate passes.

## Error-budget calibration before further algorithm changes

The current `GEOMETRIC_EPS=0.94` is a multiplier on local sampling spacing,
not a sensor-noise bound. The implemented diagnostic separates local spacing
from a declared Euclidean error bound `U`. The earlier provisional
`spacing_observed + 2*U` formula does not cover the actual adaptive outer
neighbor median; a tested counterexample and a valid replacement envelope are
now documented in [the derivation](UNCERTAINTY_BOUND_DERIVATION.md).

`benchmarks/run_bounded_uncertainty.py` captures the witnesses that an unchanged
full fit actually tested and passed. It audits their frozen endpoint
provenance, inradius versus the scale upper bound, and fixed finite queries
against the scale lower bound. A point containment diagnostic uses `r - 2*U`.
Unknown budgets and possible identity coalescence abstain. Physical ownership
is explicitly unresolved: a convex hull and nearby finite samples do not prove
that a real object fills the hull.

The completed local study comprises 14 fixed base scenes, 20 paired seed/pose
realizations and five error budgets, for 1,400 fits. These are not 1,400
independent physical geometries. See [the full results](BOUNDED_UNCERTAINTY_RESULTS.md)
and [the conservative protocol](CONSERVATIVE_UNCERTAINTY_PROTOCOL.md), Sections
7.1–7.4. No production source or frozen parameter is changed.
## Maximum worst-case error budget: completed

The global max-min search completed 1,400 paired cloud runs and 31/31 unit tests. It reports the largest U for which at least one actually accepted, provenance-valid frozen inball witness passes the radius/spacing, fixed-query common-ball, and finite-support constraints. The median U* (including zero-witness clouds) is 0.052772, but this is not a whole-object noise tolerance.

Most positive cases (730/900) are limited by the frozen 96%-radius query shell's remaining 4% radial slack; 163 are limited by the inradius/spacing gate and 7 by finite support. The concave-cavity overlay still contains two nuisance points at zero coordinate noise. Physical ownership therefore remains unresolved and the search remains audit-only.

See [`MAXMIN_ERROR_BUDGET_RESULTS.md`](MAXMIN_ERROR_BUDGET_RESULTS.md) for the full result, per-noise-ratio coverage, limits, and next experiment.

## Frozen Proposition 2 maximum-error audit: completed

The exact 28-direction covering cosine is 0.869552590401604 (delta 29.5933108211 degrees). The runner now uses the frozen support-function radius `lambda*cos(delta) - epsilon_occ - eta`, with epsilon_occ measured from the 28 actual query-to-witness distances. It only sets eta=U in an offline oracle audit when all 28 support identities belong to the same predeclared convex synthetic object; unknown/nonconvex scenes abstain.

Across 706 eligible convex-scene cases, the median Proposition 2-only error limit was 0.48838, while the combined maximum U after the frozen inball/spacing gates was 0.07717. The combined limit was set by the inradius/spacing gate in 698/706 cases and by occupancy scale in 8; Proposition 2's ball margin was not the active bottleneck. At U/reference-spacing 0.10 and 0.20, no candidate passed the robust inball/spacing gate.

See [`PROP2_MAX_ERROR_RESULTS.md`](PROP2_MAX_ERROR_RESULTS.md). The audit is not an inference-time ownership classifier; same-object membership remains unresolved without an independent eta bound.

## Cost-bounded witness search: completed

The new experiment evaluates the supplied U directly, caches its conservative
spacing envelope, prunes candidates by valid optimistic bounds, and limits both
candidate generation and additional rays. It does not optimize U online or use
the expensive interval-feasible neighbor enumeration. No production source or
frozen threshold is changed.

On 1,400 paired clouds, upper pruning preserves the same selected witnesses and
reduces fixed-audit support-query points by 91.21%. Continuing through the existing
ray bank adds 254 witnesses satisfying the offline same-seed/convex-body rule and
140 witness-positive clouds, all at the .10 error ratio. Equal-budget uniform
and directed extra-ray controls add five and six more conditional witnesses,
respectively, with no additional witness-positive cloud. The tested direction
heuristic is not established as better than the uniform control.

A newly discovered sheet seed supported by a body illustrates why these are
conditional geometry diagnostics: a valid ball in a body does not establish
ownership of the seed. All physical labels remain unchanged, and unknown
ownership remains unresolved. See [the complete results](BOUNDED_PROBE_RESULTS.md),
[the work-budget protocol](BOUNDED_PROBE_PROTOCOL.md), and the linked raw evidence
and paired timing tables in the results report.

The incremental conditional gains match case by case between local and CI runs,
but full output identity is not established: 81 cases differ in at least one
original baseline array, and 24 zero-error cases differ in witness identities.
The complete comparison and both raw runs are retained. This diagnostic does
not resolve the existing cross-environment sensitivity or approve a new
physical point classifier for production.
