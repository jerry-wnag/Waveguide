# Clustering-quality comparison against frozen Waveguide v1.0.0

Date: 2026-12-09. Experiment branch: `exp/six-local-fixes-20261209`.

## Decision and correction of the previous interpretation

**The current bounded-probe work has zero demonstrated improvement in final
clustering quality.** All 1,442 paired inputs have identical final instance
labels and dimensions in the exact frozen implementation and the current
production path. Consequently every defined paired ARI, NMI, AMI, pairwise F1,
object IoU, dimension score, and assignment/coverage score is unchanged.

The earlier increase in conditional geometric witnesses must not be presented
as an increase in ARI, point recall, noise rejection, or physical-object
accuracy. The three proposed mechanisms currently produce diagnostic witnesses;
there is no implemented mapping from those witnesses to new production labels
or explicit point-level abstentions. This comparison fills the missing
end-to-end quality evaluation. It does not establish that a future label rule
using the witnesses would be ineffective.

Retain this work as an experimental witness generator. It is not justified as a
clustering-quality upgrade to the frozen release. A further experiment must
first define an observed-data-only ownership/abstention rule, produce final
labels with that rule, and measure the resulting quality and false-acceptance
tradeoff. No such rule was invented during this evaluation.

## Exact baseline and comparison scope

The exact frozen tag is `v1.0.0`, commit
`d9c8900c7872a5870e236983bc48337bdcf7dc74`. Frozen `main` remains
`62be5d989e3d39d7dfb66fef8896d19f55ea1706`. Their complete `waveguide` source
trees are identical: `45235c0343ce88da85739da6b9fc89c8494dd3d6`.

The 1,400-control replay loaded only modules from a clean detached checkout of
the exact tag and compiled its own native kernels. It reused the saved input
coordinates, point ordering, fit seeds, and production options. Truth never
entered fitting. This is stronger than treating the experiment branch's
default path as if it were the exact frozen source.

| Evaluation scope | Cases | Point observations | Comparison |
|---|---:|---:|---|
| 14 control families × 20 seeds × 5 bounded-error levels | 1,400 | 2,199,200 | Exact frozen replay versus saved local baseline/capture outputs |
| Original native development cases | 12 | Included below | Exact frozen and current defaults, separate source processes |
| Original native validation cases | 6 | Included below | Exact frozen and current defaults, separate source processes |
| CAD: 2 sampling variants × 2 poses × 6 trials | 24 | Included below | Exact frozen and current defaults, including tangent contact |
| Published native/CAD regression subtotal | 42 | 163,788 | Both sources freshly executed |
| **Total paired quality cases** | **1,442** | **2,362,988** | **No changed final labels or dimensions** |

Point observations are repeated measurements over fixed scene families, not
2.36 million independent physical objects. The 18 original cases retain their
12-development/6-validation distinction; they are not a new holdout set.

The saved local bounded-probe run executed commit
`8a5796b1eb1389bd09f21b578b428a2aa79ef189`; the release regression compared the
tag with experiment head `e9ceb963e7114a2a5562268fa63aab5b849cdbf3`. The executed
production source is unchanged between those experiment commits. The older
LF1 parameter/diagnostic additions remain at their frozen defaults, with radius
ratio 1.18 and retry disabled.

The five diagnostic arms—unpruned audit, pruned audit, reuse search, uniform
extra rays, and directed extra rays—all reference the same captured production
labels. They are not five separately implemented label predictors. The 42-case
release regression evaluates the current production path; it does not pretend
that all five witness searches were separately executed on those 42 inputs.

ABC, HD, Hopkins, simulated LiDAR, cosmology, and scalability benchmarks were
not rerun. This is a full comparison of the current control matrix plus the
published native clustering/CAD cases, not a claim about every repository
benchmark or unknown real scans.

## Output equality

For the 1,400 controls, the exact frozen replay and saved local baseline have
zero differing points in final `labels`, `dimensions`, `covered`, and
`nominal_certified`, and zero non-equivalent partitions. The independently
stored capture `labels` and `dimensions` also match on every point.

The capture copies of `covered` and `nominal_certified` were not separately
archived. Their equality is supported by the original runner's in-memory
pointwise assertions; this evaluator uses the saved baseline arrays for those
two capture scores. It does not claim to have independently recovered missing
capture arrays.

All six stored arrays in the 42-case release replay—four final arrays plus the
two stored raw label/dimension arrays—match between sources. Every defined
metric has zero per-case difference. ARI win/tie/loss counts are **0/1,442/0**.
No improvement cancels a regression in these totals: there are no changed
final predictions.

## Metric definitions

- ARI, NMI, and AMI score the actual output partitions. NMI and AMI use
  arithmetic normalization. Negative labels, if any, retain ordinary partition
  semantics; explicit rejection is reported separately.
- Foreground means `true_dimensions > 0`. In `body_flypoints`, noise has
  dimension 0 but a distinct positive truth ID per flypoint. Testing `truth >= 0`
  would incorrectly classify those flypoints as foreground.
- Both all-point and foreground scores are reported. Foreground scoring is an
  additional diagnostic subset, not a replacement prediction or a way to hide
  noise absorption. No truth-based filtering creates a new output label set.
- Pairwise precision and recall use unordered distinct point pairs. Pairwise
  F1 is `2 TP / (predicted-same pairs + truth-same pairs)`. A zero denominator
  makes precision/recall undefined; F1 is 1 when both partitions contain no
  same-cluster pair. Undefined values remain null with eligible counts.
- The main object IoU uses one-to-one Hungarian matching of foreground truth
  objects to nonnegative predicted clusters. Unmatched objects score 0.
  Predicted cluster sizes include absorbed noise. The published release
  line/sheet/body IoUs retain their original dominant-cluster definition and
  are separately named.
- The main per-case dimension macro-F1 averages the foreground dimension
  classes actually present in that case. The fixed-class pooled 1/2/3 score is
  reported separately; a one-class control is not artificially capped at 1/3.
- Means in the quality tables weight cases equally. Error-count tables pool
  point counts and state their denominators. The two aggregation conventions
  should not be interchanged.
- Original `covered` records execution coverage, while `nominal_certified`
  records the original WG flag. Neither is a bounded-noise physical-membership
  certificate. All assigned labels do not imply all points are conservatively
  identified.

## Main quality results: 1,400 controls

All values below are equal in the frozen and current outputs. The multi-object
subset contains 700 cases with at least two foreground truth objects and is
especially useful for evaluating instance separation.

| Metric | Frozen, all 1,400 | Current, all 1,400 | Paired change | Multi-object 700, both versions |
|---|---:|---:|---:|---:|
| All-point ARI | 0.764001 | 0.764001 | 0 | 0.786461 |
| Foreground ARI | 0.821802 | 0.821802 | 0 | 0.786461 |
| All-point NMI | 0.740290 | 0.740290 | 0 | 0.742972 |
| All-point AMI | 0.739285 | 0.739285 | 0 | 0.741521 |
| Pairwise precision | 0.960089 | 0.960089 | 0 | 0.927509 |
| Pairwise recall | 0.945133 | 0.945133 | 0 | 0.985294 |
| Pairwise F1 | 0.937624 | 0.937624 | 0 | 0.950310 |
| Hungarian object IoU | 0.877019 | 0.877019 | 0 | 0.850961 |
| Dimension present-class macro-F1 | 0.925810 | 0.925810 | 0 | 0.851915 |

The all-point ARI absolute-value 95% interval is [0.758371, 0.769995]; for the
700 multi-object cases it is [0.775584, 0.797671]. These describe performance
variation across the selected seeds. They are not improvement intervals.
Every defined paired difference and its interval is exactly 0.

### Error-budget strata

Each row contains 280 cases, including 140 multi-object cases. U is the imposed
coordinate-displacement bound; the table reports U divided by the fixed clean
reference spacing. U is not an estimate of unknown measurement error.

| U / reference spacing | Frozen ARI | Current ARI | Multi-object ARI, both | NMI, both | Pairwise F1, both | Dimension F1, both |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.759739 | 0.759739 | 0.774572 | 0.739319 | 0.933272 | 0.916528 |
| 0.025 | 0.775207 | 0.775207 | 0.805508 | 0.751638 | 0.938555 | 0.928944 |
| 0.05 | 0.766298 | 0.766298 | 0.788953 | 0.743137 | 0.936341 | 0.924141 |
| 0.10 | 0.769148 | 0.769148 | 0.801055 | 0.743811 | 0.940727 | 0.935114 |
| 0.20 | 0.749613 | 0.749613 | 0.762217 | 0.723546 | 0.939225 | 0.924324 |

The additional conditional witnesses previously found at U/reference spacing
0.10 do not change the ARI in that stratum. Likewise, absence of a retained
diagnostic witness at 0.20 does not trigger label abstention in the current
production path. These are different outputs.

### Scene strata

Every scene row averages 100 cases. Frozen and current scores are identical.

| Scene | All-point ARI | Foreground ARI | NMI | Pairwise F1 | Hungarian IoU | Dimension F1 |
|---|---:|---:|---:|---:|---:|---:|
| face45 | 0.849768 | 0.849768 | 0.747142 | 0.976342 | 0.881998 | 0.935015 |
| edge45 | 0.958084 | 0.958084 | 0.907977 | 0.993004 | 0.963499 | 0.982446 |
| concave_u45 | 0.789195 | 0.789195 | 0.703679 | 0.955195 | 0.846126 | 0.873097 |
| thin_slab45 | 0.084599 | 0.084599 | 0.093680 | 0.752592 | 0.418545 | 0.282861 |
| parallel_gap2 | 0.841945 | 0.841945 | 0.780854 | 0.984324 | 0.873946 | 0.913740 |
| parallel_gap4 | 0.999868 | 0.999868 | 0.997935 | 0.999980 | 0.998760 | 0.999377 |
| body_only | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| orthogonal_sheets | 0.000000 | 0.000000 | 0.000000 | 0.500906 | 0.347528 | 0.997933 |
| hollow_sphere | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| flat_sheet | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| bent_sheet | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| cube_corner | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| body_flypoints | 0.190786 | 1.000000 | 0.163261 | 0.973663 | 0.974016 | 1.000000 |
| cad_grid | 0.981769 | 0.981769 | 0.969535 | 0.990731 | 0.973851 | 0.976873 |

The `orthogonal_sheets` generator assigns one truth object ID to the entire
control. ARI is therefore 0 when the predicted partition has several clusters.
This does not evaluate whether individual intersecting planes were separated
correctly; the required plane-instance truth is absent. Its high dimension F1
and lack of false 3D assignments answer a different, useful control question.
This annotation limitation is one reason to report the multi-object subset.

For `body_flypoints`, foreground ARI and foreground dimension F1 are 1 while
all-point ARI is only 0.190786. Excluding noise from a headline metric would
conceal most of the failure relevant to conservative processing.

## False acceptance, missed volume, and abstention

The following counts are unchanged between the two versions.

| Point-level outcome | Numerator / denominator | Rate |
|---|---:|---:|
| True 3D correctly predicted 3D | 1,533,051 / 1,582,600 | 96.8691% |
| Predicted 3D actually true 3D | 1,533,051 / 1,545,416 | 99.1999% |
| True 2D predicted 3D | 8,814 / 602,300 | 1.4634% |
| True 3D not predicted 3D | 49,549 / 1,582,600 | 3.1309% |
| Noise flypoints predicted 3D | 3,551 / 4,000 | 88.7750% |
| Noise flypoints in a cluster containing foreground | 3,551 / 4,000 | 88.7750% |
| Noise flypoints with any nonnegative instance label | 4,000 / 4,000 | 100.0000% |
| Unassigned instance labels | 0 / 2,199,200 | 0.0000% |
| Original execution coverage | 2,195,460 / 2,199,200 | 99.8299% |
| Original nominal-certified flag | 2,189,496 / 2,199,200 | 99.5587% |

The 449 remaining flypoint observations are predicted dimension 1; none is
explicitly rejected. The current final-label path therefore does not implement
the desired conservative policy of leaving ambiguous/noise points unresolved.
The additional diagnostic witnesses neither cause nor repair these existing
assignments in this study.

Global rates also conceal harder scene-specific failures:

| Scene | Unchanged error / recall |
|---|---:|
| face45 | 21.0845% of sheet observations predicted 3D |
| concave_u45 | 17.7394% of sheet observations predicted 3D |
| parallel_gap2 | 17.7851% of sheet observations predicted 3D |
| edge45 | 6.0423% of sheet observations predicted 3D |
| thin_slab45 | Only 9.0000% body 3D recall; 91.0000% missed as 3D |

The full true-row/predicted-column dimension confusion matrix is:

| True dimension | Predicted 0 | Predicted 1 | Predicted 2 | Predicted 3 |
|---|---:|---:|---:|---:|
| 0, noise | 0 | 449 | 0 | 3,551 |
| 1 | 0 | 10,300 | 0 | 0 |
| 2 | 0 | 952 | 592,534 | 8,814 |
| 3 | 0 | 1,473 | 48,076 | 1,533,051 |

The machine summary additionally includes marked-contact-face and strict
interior recalls. `body_boundary` marks the generator's selected face(s), not
all geometric boundary points. It must not be advertised as exhaustive
boundary coverage.

## Published native and CAD regression

Both sources were rerun on all 42 inputs using the official `v1_indexed`
configuration. Both agree with the archived historical ARI, dimension F1, and
line/sheet/body IoUs on all 42 inputs to absolute tolerance 1e-12. These scores
are kept separate from the new 1,400-case control matrix.

All points in these 42 inputs are foreground, so all-point and foreground ARI
are equal. Each row below has zero frozen-to-current change.

| Group | Cases | ARI mean, both | ARI minimum, both | Dimension F1, both | Published line IoU, both | Published body IoU, both |
|---|---:|---:|---:|---:|---:|---:|
| Native development | 12 | 0.999359 | 0.997667 | 0.998782 | 0.922022 | 1.000000 |
| Native validation | 6 | 0.999394 | 0.997811 | 0.998037 | 0.989316 | 1.000000 |
| CAD grid, separated | 6 | 0.985646 | 0.985324 | 0.987040 | 1.000000 | 0.991253 |
| CAD grid, tangent contact | 6 | 0.915630 | 0.565113 | 0.886377 | 0.948236 | 0.911284 |
| CAD with contact samples, separated | 6 | 0.986692 | 0.985805 | 0.985744 | 0.943910 | 0.991929 |
| CAD with contact samples, tangent contact | 6 | 0.973442 | 0.914538 | 0.882204 | 0.821520 | 0.983665 |

Here "with contact samples" is the original CAD data variant that adds two
sample points. It does not mean the new diagnostic geometric witnesses.

Two unchanged failures deserve explicit reporting:

- `cad_grid_contact_4`: ARI 0.5651130121, body 3D recall 0, body IoU/LCR
  0.5109573241.
- `cad_contact_witnesses_contact_5`: ARI 0.9145379618, body 3D recall 0, body
  IoU/LCR 0.9463822427.

The second case shows why ARI alone is insufficient: an instance partition can
remain relatively good while the entire body receives the wrong dimension.
No existing failure is repaired by the currently diagnostic-only mechanisms.

## Statistical and cross-environment qualifications

The control summary uses 4,000 bootstrap draws of the 20 complete seed blocks,
retaining all scenes and noise levels together within each resampled seed.
Intervals are pointwise 95% percentile intervals, without multiplicity
correction. They describe pose/noise variation for these fixed scene families.
They do not imply performance on unseen geometry or a distribution-free
false-acceptance guarantee.

All defined local paired metric differences are exactly zero at the individual
case level; their bootstrap intervals are [0, 0] because outputs are identical.
This is an observed equality under the stated protocol, not a universal
equivalence theorem for all machines and inputs.

CI absolute results are reported independently. For example, CI all-point ARI
is 0.764668273624 versus local 0.764000981943. This approximately 0.000667
difference is the previously documented cross-environment variation of the
production fit, not an algorithmic gain. Exact frozen replay is paired only
with the local data in the same environment. See the detailed earlier
[cross-environment audit](BOUNDED_PROBE_RESULTS.md).

This task did not measure a new paired speed result. The frozen replay and the
42-case regression elapsed times only establish that the runs completed; they
should not replace the earlier bounded-search cost experiment.

## Evidence, checks, and reproduction

Scripts:

- [`replay_bounded_probe_frozen.py`](../../benchmarks/replay_bounded_probe_frozen.py)
- [`evaluate_bounded_probe_clustering.py`](../../benchmarks/evaluate_bounded_probe_clustering.py)
- [`replay_bounded_probe_release_regression.py`](../../benchmarks/replay_bounded_probe_release_regression.py)

Machine results:

- [`bounded_probe_clustering_cases.csv`](results/bounded_probe_clustering_cases.csv):
  7,000 real source/variant metric rows; local frozen/baseline/capture and CI
  baseline/capture, 1,400 each. These are metric rows, not 7,000 independent
  clouds or five new label algorithms.
- [`bounded_probe_clustering_summary.json`](results/bounded_probe_clustering_summary.json):
  all 14 scene, 5 noise, 70 scene/noise, object-count, and overall summaries;
  complete counts, absolute intervals, paired differences, and source hashes.
- [`bounded_probe_frozen_replay_receipt.json`](results/bounded_probe_frozen_replay_receipt.json):
  independent 1,400-output verification and frozen-source receipt.
- [`bounded_probe_release_regression.json`](results/bounded_probe_release_regression.json)
  and [its per-case table](results/bounded_probe_release_regression.csv): 42-case
  source-isolated release replay, historical reference checks, minima and failures.

The evaluator checks completed manifests, full declared case matrices, every
input/output NPZ SHA, exact frozen identity, observed-coordinate hashes,
scene/seed/noise identity, and local/CI executed source hashes. The frozen
source remained clean and all imported WG modules were checked against the
frozen checkout. Independent review also checked pair metrics by explicit pair
enumeration, Hungarian IoU by exhaustive small assignments, and bootstrap
weights against a hand-computed seed-block example.

The standalone evidence archive adds all 1,400 raw frozen outputs, the full
frozen manifest, the 42 release inputs and both output sets, and the exact
executed release-script snapshot. Its name, size, and SHA256 are recorded in
[`bounded_probe_clustering_archive_receipt.json`](results/bounded_probe_clustering_archive_receipt.json).
The original bounded-probe local and CI raw archives remain
the inputs for reproducing the full 1,400-case score calculation.

Example commands, from the experiment repository:

```bash
git worktree add --detach /tmp/wg-frozen-clustering-d9c8900 d9c8900c7872a5870e236983bc48337bdcf7dc74
python benchmarks/replay_bounded_probe_frozen.py --frozen-root /tmp/wg-frozen-clustering-d9c8900 --inputs /tmp/wg-bounded-probe-full --out /tmp/wg-bounded-probe-frozen-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/evaluate_bounded_probe_clustering.py --local /tmp/wg-bounded-probe-full --ci /tmp/wg-bounded-probe-ci --frozen /tmp/wg-bounded-probe-frozen-replay
python benchmarks/replay_bounded_probe_release_regression.py --help
```

Use fresh output directories for the replay commands. Preserve all original
raw inputs, the frozen tag, `main`, and published reference tables.
