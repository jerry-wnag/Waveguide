# Fixed-U, cost-bounded witness search

Date: 2026-12-09. Branch: `exp/six-local-fixes-20261209`.

## Decision

Follow-up: the [complete final-label comparison](BOUNDED_PROBE_CLUSTERING_RESULTS.md)
replayed the exact frozen tag on all 1,400 controls and added 42 published
native/CAD cases. Final labels and dimensions are identical on all 1,442
inputs; every defined paired ARI/NMI/F1/IoU change is zero. The witness gains
below are not final clustering-quality gains.

Retain the cheap fixed-budget audit and safe upper pruning. The useful search
change is to examine a bounded number of candidates at the already available
larger shell before giving up on a conservative witness. Additional rays are
not justified as the default by this study: the uniform and geometry-directed
arms add few conditional witnesses and no additional witness-positive clouds.

This decision concerns a conditional witness generator. It does **not** approve
a new physical point classifier. The original WG labels are unchanged. A seed
can lie on a sheet while the witness ball is supported entirely by a nearby
body; the new search produced one additional example of that distinction.
Unknown object ownership must remain unresolved.

## Experimental scope

The implementation is in
[`bounded_probe.py`](bounded_probe.py) and
[`bounded_probe_capture.py`](bounded_probe_capture.py), with the prespecified
work limits in [the protocol](BOUNDED_PROBE_PROTOCOL.md).

The first pilot ran 280 clouds. The unchanged algorithm and budgets were then
run on the project's full 20-seed grid: 14 fixed scene families, seeds
73100--73119, five U/clean-spacing ratios, 1,400 clouds and six paired modes.
Each cloud has a separate unmodified fit and observed fit. The two fits alternate
execution order, as do the uniform and directed supplementary arms. The source
hashes of pilot and full experiment match; all 280 overlapping scientific
records match exactly. The extension is not an independent confirmation set.

The errors are supplied by the synthetic bounded-displacement generator. U is
not estimated from the observed sampling spacing. For CAD, this bound covers
the added perturbation, not unknown measurement errors already in the archive.

The six arms are unchanged WG; fixed-U audit without pruning; the identical
audit with pruning; bounded search of the original ray banks; the same search
plus uniform rays; and the same search plus geometry-directed rays. The fixed-U
check does not compute or bisect a maximum admissible U. The wide conservative
spacing envelope is evaluated once per cloud with observed chord regions;
the previously investigated interval-feasible neighbor enumeration is not used.

At most two unresolved production chord regions are selected using observed
geometry. Each region allows at most 128 emitted candidates, 4096 additional
support-query points, and one batch of eight extra rays. The first half of the
candidate/query allowance is used for the existing bank, with candidate quotas
22/21/21 across the original three shells. The remaining allowance is available
to the additional rays. Their internal neighbor lookups are bounded by ray
count and the fixed 18-step trace horizon, and are not part of the support-query
counter. These are work-count limits, not a wall-clock guarantee.

## What the witness count means

Each actually observed seed region returns at most its first sufficient geometric
witness. A cloud may therefore contribute several witnesses. All three fixed-U
margins must be positive, with the engineering guard, after the original chord,
determinant, radial, bulk, 1.18 radius-ratio and 28-query occupancy gates.

The narrower **offline conditional count** also requires the seed and all 28
support identities to belong to the same predeclared convex synthetic body.
This is stricter than the bare Proposition 2 support premise: that proposition
can certify a ball in the supporting convex body without certifying the seed's
membership. Truth is examined only after all searches finish and never chooses
a region, direction, candidate or stopping point.

There are 800 clouds from eight predeclared convex-body scene families. Another
600 clouds, including nonconvex contact, CAD and surface controls, do not receive
that convex-body premise. Positive geometry in an unknown/nonconvex scene is
reported separately. Baseline witness counts are not applicable because the
unchanged fit does not perform the new uncertainty audit.

## Complete numerical results

The following table uses the complete 1,400-cloud CI experiment. The local run
has the same aggregate conditional counts and the same incremental conditional
gains on every case. It does not have identical full outputs; see the detailed
cross-environment qualification below.

| Arm | Geometric witnesses | Offline conditional witnesses | Clouds with a conditional witness | Extra rays |
|---|---:|---:|---:|---:|
| Fixed-U, no pruning | 1,475 | 1,396 | 419 | 0 |
| Fixed-U, pruned | 1,475 | 1,396 | 419 | 0 |
| Pruned + existing-bank search | 1,744 | 1,650 | 559 | 0 |
| Existing-bank search + uniform rays | 1,754 | 1,655 | 559 | 4,728 |
| Existing-bank search + directed rays | 1,753 | 1,656 | 559 | 4,728 |

The existing-bank search adds 254 conditional witnesses, an 18.19% increase over
the fixed-U audit, and 140 witness-positive clouds. Uniform rays add another five
conditional witnesses; directed rays add six. Neither adds a witness-positive
cloud beyond the existing-bank search. The paired seed-block bootstrap interval
for directed minus uniform conditional witnesses is [-2, 5], around a difference
of one. This does not establish an advantage for the tested direction heuristic.

### Error levels

| U / clean reference spacing | Fixed-U conditional witnesses | Existing-bank search | Uniform | Directed | Conditional witness-positive clouds, existing-bank search |
|---|---:|---:|---:|---:|---:|
| 0 | 456 | 456 | 456 | 456 | 140 |
| .025 | 453 | 453 | 453 | 453 | 139 |
| .05 | 487 | 487 | 487 | 487 | 140 |
| .10 | 0 | 254 | 259 | 260 | 140 |
| .20 | 0 | 0 | 0 | 0 | 0 |

Every error level contains 280 clouds, of which 160 have the predeclared
convex-body scene premise. The newly retained conditional witnesses all occur
at .10. At .20, all tested arms abstain; this is not a proof that no sufficient
witness exists outside this finite search.

### Where the gain came from

Independent verification of the local evidence reconstructed all 287 unique new geometric witnesses
across the search arms and all their original gates. Among them, 265 unique
witnesses pass the stricter offline seed/body rule: 254 from the existing bank,
five unique additions from uniform rays and six from directed rays.

All 265 occur at the existing 8.25-spacing shell. Replaying the local original decode
for their 140 clouds showed that every corresponding original region visited
only the 4.25 and 6.25 shells, then stopped after a nominal success. For all 254
reuse witnesses, the endpoint identities and interpolation weights were recovered
from the same original bank, without a new ray. Thus the main result is a change
in the stopping criterion for searching available evidence: nominal success at
the smaller shell does not imply sufficient fixed-U margin there.

The three minimum positive margins over the 265 unique conditional additions
are 0.0006152324, 0.0002170195 and 0.3634689591. Verification recomputed parents,
weights, all nominal stencils, exact nearest distances and the fixed-U margins.
The largest endpoint reconstruction residual is 5.69e-14. This remains ordinary
float64 with an engineering guard, not formally verified interval arithmetic.

The independent verifier was also run on the downloaded CI records. It checked
all 288 unique new geometric witnesses there, including the one extra
unknown-convexity witness, and again verified 265 unique conditional additions.
The positive-U witness identities and conditional results agree; original-scale
fit replay was performed on the local records only.

### Search work and pruning

The fixed-U audit considers the same candidates in the same order with and
without pruning, and returns exactly the same witnesses and difficult regions
on every cloud. Upper pruning reduces its support-query points from 471,912 to
41,468, a 91.21% reduction. It does not remove the once-per-cloud spacing-envelope
work, so its end-to-end speed gain is much smaller than that percentage.

In CI, the existing-bank arm evaluates 42,339 bounded candidates; 31,360 are excluded
by geometric upper bounds before their support queries. The uniform arm totals
65,800 candidate evaluations and the directed arm 64,148. Directed selection
also evaluates 226,176 hypothetical replacement tetrahedra to prioritize rays.
Those predictions are not accepted as observed geometry.

Across all arms every declared work limit holds. In CI additional rays occur in 591
unresolved selected regions, eight rays in each arm for each region. This is why
the two supplementary arms each spend 4,728 rays for only five or six further
conditional witnesses in already witness-positive clouds.

## Timing and reproducibility receipts

Local measurements include construction, fit, refinement, observer overhead,
the fixed-U audit and the bounded searches. Relative to unchanged WG, total
prototype time is +2.62% without pruning, +2.43% with pruning, +6.03% with
existing-bank search, +8.92% with uniform rays and +8.94% with directed rays.

The local run overlapped briefly with an independent pilot replay, so it must
not be presented as an exclusive-CPU measurement. Independent CI timings are
reported below and used as the primary timing evidence. Both runs use one worker and one BLAS
thread. Timings describe these fixed fixtures and machines, not a universal
latency bound.

| Arm | CI total time / baseline | Extra total time | Paired 95% interval for extra total time | 90th percentile of per-cloud time ratios |
|---|---:|---:|---:|---:|
| Fixed-U, no pruning | 1.02836 | +2.84% | +2.63% to +3.05% | 1.0666 |
| Fixed-U, pruned | 1.02639 | +2.64% | +2.43% to +2.85% | 1.0645 |
| Pruned + existing-bank search | 1.06957 | +6.96% | +6.73% to +7.20% | 1.2230 |
| Existing-bank search + uniform rays | 1.10394 | +10.39% | +10.02% to +10.75% | 1.3408 |
| Existing-bank search + directed rays | 1.10391 | +10.39% | +10.04% to +10.72% | 1.3413 |

The total baseline time in CI is 324.651 seconds, or 231.894 ms per cloud on
average. The pruned audit is 238.013 ms per cloud, existing-bank search 248.026
ms, and directed supplementation 255.989 ms. The 90th-percentile ratios show why
the aggregate overhead must not be read as a per-cloud ceiling. The largest
query-count reduction saves only about 0.19% of the unpruned full pipeline time
here; cached envelope and original fit costs remain.

![CI cost versus conditional witness yield](results/bounded_probe_cost_yield.svg)

Confidence intervals use 4,000 paired bootstrap resamples of the 20 whole seed
blocks. Each block retains all fixed scenes, error levels and modes. The intervals
describe seed variation within this scene family; 1,400 clouds are not treated
as 1,400 independent physical geometries. Intervals are pointwise, without a
multiple-comparison adjustment.

The pilot passed 56 tests and independent CI run
[48305564787](https://github.com/jerry-wnag/Waveguide/actions/runs/48305564787).
Its local and CI scientific-array hash is
`21858d4a3525cf402a66df11815bab9be9e9f947e1a49910e43ee1577508c8e8`.

The complete local run executed clean commit
`8a5796b1eb1389bd09f21b578b428a2aa79ef189`, with 56 executed-source hashes and
scientific-array hash
`419f741a809b0549f131e1775d5768fdd0ec6aa096520f10ae9c8e8b5e716ff1`.
The full CI workflow is pinned to
`2e148352fe14473b358717752538b3638eabf0e7`; the experiment source is identical,
and that commit changes only the workflow trial count/receipt and protocol.

Full CI run
[48306432372](https://github.com/jerry-wnag/Waveguide/actions/runs/48306432372)
passed all 56 tests and completed all 1,400 clouds. Its scientific-array hash is
`900bab47db30e0346d6188d534ec701c9d13cd2e171b2cdd30b12f1dbd2dde7a`;
it is not byte-identical to the complete local result. The 111,951,071-byte
artifact `16286477486` was downloaded and verified against SHA256
`c9bdd5d05cdc2fcf54c6e08c8ba23369c38fb3ce6d4cf2b4bf4bfd3edb339005`.
Detailed numerical differences are retained in the reproducibility receipt.
The complete local raw run was also retained separately: 112,842,861 bytes,
SHA256 `f38e2a9a641012c6a51cc4924797d2510b4636b476369a68e96894a840634f63`.

### Cross-environment limits

The comparison independently rehashed every one of the 1,400 local and 1,400 CI
NPZ archives, scientific-array records, and clean/observed inputs. All stored
hashes validate, all 56 source hashes match, and all input arrays are bitwise
identical. NPZ records also match their own CSV rows.

Full output identity does **not** follow. Of 1,400 cases, 773 have identical
scientific arrays and 627 differ. Among the latter, 527 have only floating-array
differences, at most 5.68435e-14. Another 100 have discrete differences. The
original baseline differs in at least one output array on 81 cases: 72 at U=0
and nine at positive U. Labels differ on 77 cases, dimensions on 48,
nominal-certified masks on 29, and covered masks on one. Raw cluster-label ID
changes must not be interpreted directly as classification errors; four cases
are only global label renamings. The exact cause of these cross-environment
changes has not been isolated.

Witness identities/support identities or premise masks differ on 24 cases, all
at U=0. Eight zero-error cases have differing conditional witness counts whose
increments and decrements cancel in the aggregate. Some coordinate differences
therefore reflect selecting a different witness, rather than numerical roundoff
of the same witness. The maximum coordinate-wise floating difference across
all compared arrays is 9.88; it must not be described as a rounding residual.

The main incremental finding is narrower and does reproduce: every case/mode has
the same conditional witness-positive status and the same incremental conditional
gain relative to the cheap audit. All 1,120 positive-U clouds have identical
discrete witness fields, and the .10-level additions remain 254/259/260 for
reuse/uniform/directed. The local directed arm has 1,752 geometric witnesses
and spends 4,712 rays; CI has 1,753 geometric witnesses and spends 4,728 rays.
The additional geometric contribution is in an unknown-convexity zero-error
case and does not change the conditional conclusions.

Within each environment, baseline/capture labels and dimensions were independently
rechecked and match on every case. Same-environment covered/certified parity is
supported by the runner's successful assertions; a second copy of those arrays
was not stored in NPZ. This experiment does not fix the original pipeline's
cross-environment output sensitivity. It remains an experimental diagnostic,
with no claim of full point-label reproducibility or approval for production adoption.

## Geometry does not establish seed ownership

The fixed-U audit returns five known-scene witnesses that fail the stricter
same-seed/body rule; the existing-bank search adds one more. In all six cases,
the 28 supporting points belong to one body, while the seed belongs to a sheet.
They are **not** examples of mixed support identities. Proposition 2 can still
describe a ball inside that supporting convex body; it cannot assign the seed
to the body.

The additional example is `face45_s73109_u100.npz`, seed 247. Its three margins
are [0.1173393, 0.0863888, 0.5486102], but the sheet seed is 4.4270166 units from
the ball center, while the conditional ball radius is only 0.5486102. Treating
that ball as a seed-ownership certificate would be wrong. The same-seed audit
excludes it from the reported 254 additions, but this audit uses offline truth
and is not an operational ownership test for unknown data.

Another 88 existing-bank witnesses have an unresolved convexity premise, versus
74 in the cheap audit; the CI uniform and directed arms have 93 and 91 respectively
(the local directed arm has 90).
Purely geometric positivity must not silently promote any of these cases to
physical 3D membership. No production labels were changed in this experiment;
zero new assignments is a construction property, not a validation of a new
classifier's false-positive rate.

## Resulting policy

1. Keep fixed-U scalar margins, cached spacing bounds and safe upper pruning.
2. Under an independently justified object premise, use bounded continuation
   through existing ray evidence when the first nominal success lacks margin.
3. Keep the tested eight-ray supplementary policy disabled by default; preserve
   it as an experimental ablation. It provides no additional witness-positive
   clouds here, and directed selection is not established as superior to uniform.
4. When the required ownership/convexity premise cannot be justified, retain
   an unresolved physical result even if numerical margins are positive.

No production file, frozen threshold, `main` ref or `v1.0.0` tag is changed.

## Reproduction and evidence

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m benchmarks.run_bounded_probe --trials 20 --jobs 1 --out /tmp/wg-bounded-probe

python -m benchmarks.verify_bounded_probe --input /tmp/wg-bounded-probe \
  --output /tmp/wg-bounded-probe-verification.json --replay-original-scales

python -m benchmarks.summarize_bounded_probe --run /tmp/wg-bounded-probe \
  --out /tmp/wg-bounded-probe-paired.json
```

See the [local paired analysis](results/bounded_probe_local_paired.json),
[local numerical table](results/bounded_probe_local_table.csv),
[CI paired analysis](results/bounded_probe_ci_paired.json),
[CI numerical table](results/bounded_probe_ci_table.csv),
[complete independent verification](results/bounded_probe_verification.json),
[CI witness verification](results/bounded_probe_ci_verification.json),
[seed-ownership cases](results/bounded_probe_seed_ownership.json), and
[pilot CI receipt](results/bounded_probe_pilot_ci_receipt.json),
[full CI receipt](results/bounded_probe_ci_receipt.json), and
[cross-environment comparison](results/bounded_probe_reproducibility.json).
