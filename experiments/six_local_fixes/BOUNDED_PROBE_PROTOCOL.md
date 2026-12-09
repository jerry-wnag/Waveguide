# Fixed-budget witness search pilot

This experiment implements the three authorized mechanisms: a cached, fixed-error
margin check, conservative upper-bound pruning, and a finite number of extra
directions in difficult regions. It does not change production source, `main`,
`v1.0.0`, the 1.18 inradius ratio, rank protection, or the point-labeling policy.

## Question and scope

Can a bounded search find additional witnesses that pass the existing geometric
requirements at a supplied displacement bound U, at a useful cost? How much of
any gain comes from searching the existing ray bank, and how much from a
direction policy? The user prefers abstention over possible noise admission.

This is a prototype of conditional witness discovery. The original WG fit is
unchanged; its returned labels are checked for exact equality under observation.
A positive numerical certificate is not a new 3D label. Proposition 2 additionally
requires all supporting witnesses to lie within U of the same closed convex
object. Synthetic labels can audit that premise only after all searches finish.
They cannot choose regions, directions, candidates or stopping points.

## Fixed error and pruning

For observed tetrahedron inradius r, the conservative spacing envelope [s-,s+],
and the maximum distance e of the original 28-query stencil to observed support,
the three tested margins are

```
m_radius  = r - U - 1.18 * .94 * s+
m_support = .94 * s- - e
m_ball    = .96 * r * C28 - e - U
```

`C28` is computed from the unchanged frozen directional template. Each margin
must exceed the engineering floating-point guard. The query radius factor .96,
determinant .40, angular gate, radial stencil and bulk stencil remain unchanged.
The margin check is evaluated at the supplied U; it never bisects or optimizes
U. The inexpensive wide spacing envelope is computed once for all observed
regions at that U; interval-feasible neighbor-subset enumeration is not used.

Before measuring e, its lower bound zero gives a safe optimistic upper bound on
the latter two margins. Any nonpositive upper margin rejects the candidate
without its support-distance queries. The fixed candidate audit is also run with
pruning disabled; both arms must return exactly the same selected witnesses and
difficult regions. Query savings are reported separately from wall time.

The whole path abstains on unknown U or possible point-population coalescence.
Endpoint identities and interpolation weights are retained and verified; an
ideal direction used to prioritize a ray is never accepted as an observed
endpoint. Mathematical inequalities refer to exact arithmetic; code uses
float64 and an engineering guard, not verified interval arithmetic.

## Prespecified resource budget

At most two difficult production chord regions are selected per point cloud,
using observed optimistic margins and stable seed tie breaks. For each selected
region the total search permits at most 128 emitted candidate triples and 4096
additional geometric support-query points. These query counts cover endpoints,
chords, radial and bulk stencils, and the 28-point sphere. Ray tracing's internal
neighbor lookups are not included in that query counter; its separate bound is
the number of rays times the fixed trace horizon. Half of each allowance is reserved for the existing ray bank;
the remaining allowance is available for the additional directions. There is one
round of at most eight new rays per region. Candidate allowances are divided
across the three original scales in their original ascending order (22/21/21
for the initial 64 candidates), so the first scale cannot consume the entire
candidate budget. The fixed 18-step trace horizon is
unchanged. These are work-count limits, not a wall-clock deadline.

The old ray bank and old graph measurements are reused. Candidate generation is
bounded during iteration; it never constructs an unlimited list and truncates
afterwards. Extra candidates must contain a new endpoint. The same snapshot and
work ceilings are given to uniform and directed supplementary search. A region
stops on the first sufficient geometric witness. Exhaustion means unresolved.

## Paired arms and timing

1. Original WG: construction, fit and refinement, without capture or audit.
2. Fixed-U audit without upper pruning, on the captured nominal candidates.
3. Identical fixed-U audit with upper pruning.
4. The pruned audit plus bounded search of the already available ray banks.
5. Arm 4 plus up to eight uniform additional rays in each unresolved selected region.
6. Arm 4 plus up to eight geometry-directed additional rays under the same caps.

All arms use the same cloud and fit seed. Original and observed fits alternate
execution order across inputs. Uniform and directed arms alternate order and
restore the shared original trace caches. Enhanced end-to-end timing includes
observer overhead, cached envelope calculation and bounded search. Synthetic
truth assessment and artifact writing are excluded. Common search work is
counted once for each arm that would need it. Timings are paired observations,
not guarantees of production latency or independent repeated timing samples.

## Pilot inputs and decisions

The first pilot uses all 14 existing bounded-noise fixtures, four fixed seeds
73100--73103, and the five existing U/clean-spacing ratios
0, .025, .05, .10 and .20: 280 clouds. It includes thin solids, mixed objects,
nonconvex contact, pure surfaces, isolated flypoints and CAD. Each seed uses the
same clean pose, input ordering, noise direction and radial fraction across
error levels. Runs use one process and one BLAS thread to reduce timing
contention. Package versions and source/input hashes are recorded.

After the 280-cloud pilot completed with all parity and work-cap checks passing,
the identical algorithm and budgets were extended to the project's existing
20-seed evaluation requirement: seeds 73100--73119, 1,400 clouds. This extension
includes a fresh run of the pilot's first four seeds; it is not an independent
confirmation set. No margin, direction rule, resource limit or fixture was tuned
between the pilot and the extension. The initial pilot and extension retain
separate receipts. The CI workflow was changed only to request 20 trials and
print the correct timing-independent scientific hash field.

Report both geometric witness counts and the narrower offline same-convex-object
audit. Nonconvex and unknown-object cases remain unresolved for that theorem.
Gains are reported by error level and scene, alongside added rays, candidates,
query points, median/upper-quantile paired latency and aggregate time.

No success threshold is tuned against recall. If directed search costs more
without a material gain over the equally bounded uniform control, this pilot
does not justify adding that heuristic to production. Even a positive result
does not establish physical-label safety or identify the optimal direction policy.
