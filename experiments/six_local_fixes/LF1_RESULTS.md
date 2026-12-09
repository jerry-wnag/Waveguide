# LF1 results: inball threshold and conditional retry

Date: 2026-12-09

**Current decision: engineering acceptance passed on the archived CAD cohort;
general adoption rejected by independent boundary controls.** The default is
1.18 with fallback disabled. This document retains the original CAD results and
adds the stronger acceptance and counterexample evidence below.

## Scope and reproducibility

- Base: `v1.0.0`, commit `d9c8900c7872a5870e236983bc48337bdcf7dc74`.
- Branch: `exp/six-local-fixes-20261209`.
- Inputs: 84 evaluation cases plus 36 independently generated validation cases from the archived FreeCAD jitter audit (120 total).
- All reconstructed point-cloud SHA-256 hashes matched the archived manifests. The four saved evaluation NPZ files and the saved validation NPZ were also checked array-for-array.
- The 84-case frozen replay matched the archived reference for both ARI and body 3D recall in 84/84 cases.
- Four thresholds were paired on identical points, labels, point order, seeds, and model settings: 1.18, 1.10, 1.00, 0.90 times `eps`.

## Code audit

The frozen chord path does not use a single greedy simplex choice:
1. `indexed_triangles` enumerates all 3-cliques in the observed chord-support graph.
2. `fill_test` orders candidate triangles by its normalized determinant score and applies the existing radial/bulk-occupancy gates.
3. `inball_test` computes each tetrahedron's actual inradius, sorts candidates by descending inradius, and applies a 28-direction occupancy stencil.
4. The hard pre-screen is `radius >= 1.18 * eps`.

Thus, pivoted QR is not currently supported as the explanation for the observed failures. The three reproduced failures already had candidate tetrahedra and were rejected at the fixed inradius threshold. The tested intervention was therefore threshold sensitivity, not QR replacement.

## Full 120-case threshold sweep

| Metric | 1.18 (baseline) | 0.90 (global) |
|---|---:|---:|
| Mean ARI | 0.97880 | 0.98534 |
| Mean dimension macro-F1 | 0.96583 | 0.97861 |
| Mean body 3D recall | 0.96637 | 0.99112 |
| Mean body IoU | 0.98485 | 0.99112 |

The 0.90 global threshold improves aggregate recall, but it also changes some otherwise successful clean cases. It should not be adopted globally on this evidence alone.

### The 8% jitter stratum

| Split | Metric | 1.18 | 0.90 |
|---|---|---:|---:|
| Evaluation (12 cases) | Body 3D recall | 82.58% | 99.08% |
| Evaluation (12 cases) | ARI | 0.9442 | 0.9848 |
| Validation (12 cases) | Body 3D recall | 90.83% | 99.08% |
| Validation (12 cases) | ARI | 0.9602 | 0.9848 |

## Conditional high-first fallback

A more conservative policy was tested externally:

1. Run the frozen 1.18 threshold.
2. Retry at 0.90 only if no 3D volume channel was formed, at least one chord check occurred, and every chord check was rejected.
3. Adopt the retry only if it creates a 3D volume channel; otherwise retain the first result.

The policy triggered on 3/120 cases and adopted all 3 retries. All three were 8% jitter cases:

| Case | Baseline body 3D recall | Retry body 3D recall | Baseline ARI | Retry ARI |
|---|---:|---:|---:|---:|
| `grid_4_j08` | 0% | 99.135% | 0.5651 | 0.9858 |
| `contact_witnesses_5_j08` | 0% | 98.818% | 0.9145 | 0.9806 |
| `contact_witnesses_11_j08` | 0% | 98.991% | 0.6885 | 0.9834 |

Across all 120 cases, the fallback policy:
- raised mean body 3D recall from 96.637% to 99.111%;
- raised mean ARI from 0.97880 to 0.98532;
- introduced no additional non-body 3D assignments;
- caused no rod/base main-cluster merges;
- retried only 3 cases; the original external-wrapper run measured about 2.3% added time. This is a single-run descriptive timing, not a calibrated performance guarantee.

## Negative controls

The threshold sweep made 3,552 geometric certification decisions across 888 fixed control clouds:
- 216 uniform and 216 jittered rotations of orthogonal three-sheet controls;
- 216 uniform and 216 jittered rotations of cube-corner positive controls;
- hollow-sphere, flat-sheet, and bent-sheet controls.

Across all four thresholds, there were zero false-solid decisions on the negative controls and zero missed-solid decisions on the cube-corner positives.

These controls are finite geometric families, not a proof of universal false-positive safety.

## Decision

**Retain 1.18 as the default and leave fallback disabled. Keep the high-first 0.90 retry only for explicitly scoped experimental ablations; it fails the current general-adoption gate.**

The threshold issue is supported by exact replay and paired validation. The proposed QR search is not justified as a recall fix for this implementation because the observed candidate set is already exhaustively enumerated over the support graph and ordered by inradius.

The integrated `WaveguideV1(inball_fallback_ratio=0.90)` procedure has now passed
pointwise CAD acceptance. This validates its implementation against the external
reference, not its safety on all geometries. The independent counterexamples below
prevent promotion to a general fix.

## Artifacts

The raw CSV/JSON outputs are retained in the GitHub Actions artifact `wg-lf1-inball-ablation` for run `48264574324` (120-case sweep and extended controls).


## Completed integrated acceptance

Source implementation: `0b9f1955d7ca84a09506fa107698ecbd1f870f7c`.
The first 120-case integrated run (`48266466438`) checked aggregate metrics only.
The new runner also stores and compares four arrays with `np.array_equal`:
raw labels, raw dimensions, refined labels, and refined dimensions. It does not
relabel clusters or substitute score equality for pointwise equality.
The following acceptance table is from the local run (Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, scikit-learn 1.8.0); the fixed-commit CI is an independent run.

| Check | Result |
|---|---:|
| Reconstructed coordinates match archived SHA-256 | 120/120 |
| Frozen ARI and body-recall reference match exactly | 84/84 |
| Independently repeated high pass matches this run's baseline | 120/120 |
| Integrated retry matches external fresh-instance procedure, raw and refined | 120/120 |
| Untriggered integrated cases match baseline pointwise | 117/117 |
| Retried / adopted | 3 / 3 |
| Mean body recall, baseline → fallback | 0.966367529 → 0.991112872 |
| Mean ARI, baseline → fallback | 0.978803046 → 0.985317553 |
| Mean dimension macro-F1, baseline → fallback | 0.965833129 → 0.980731081 |
| Additional non-body 3D assignments on CAD | 0 |
| Total non-body 3D assignments on CAD | 1 pre-existing assignment |
| Rod/body main-cluster merges on CAD | 0 |

The 120 cases span six evaluation seeds and six separate validation seeds, with
multiple noise levels and sampling conditions per seed. They are not 120
independent random draws. These are complete archived-cohort results rather than
a population confidence claim.

### State bug found during acceptance

The first integrated version retried on the same model and restored only volume
masks after a rejected attempt. It left channel/relay state from the retry and
accumulated native/frame counters. A caller-supplied NumPy Generator also advanced
again, changing the retry's seed ordering. In a real tri-sheet rejection case,
frame rays doubled from 987 to 1,974, frame steps from 2,446 to 4,892, and native
fallbacks from 2 to 4 despite returning the high-threshold prediction.

The correction reconstructs a separate retry instance with the original point
order, duplicates, options, and RNG initial state. Rejection or exceptions preserve
the high-pass model. Adoption takes the low-pass channels, geometry, masks and
counters together while keeping the public high/fallback configuration. The caller's
RNG is consumed only by the first pass. Retry timing includes instance construction.

Four targeted regression tests cover accepted, rejected, exceptional and untriggered
paths, including duplicate/reordered input and nondefault constructor options. All
four pass; the old implementation fails the three retry-path tests. The three real
CAD trigger cases also match fresh low-pass models pointwise and in masks/counters.
This change does not redefine repeated independent calls to `fit()` on one estimator.

## Independent boundary controls: adoption gate failed

These LF1 controls were run locally on the saved local LF6 cohort, using Python
3.12.16, NumPy 2.3.5, SciPy 1.17.0, and scikit-learn 1.8.0. The counts below belong
to this local run and must not be combined with the clean-commit CI LF6 counts.
The actual engine source hashes match the published implementation.

The seven-scene LF6 suite contains 280 saved inputs (20 seeds × two noise levels ×
seven geometries). Of these, 243 baseline cases already have volume channels and
cannot satisfy the retry predicate. We reran the other 37 exact saved inputs with
LF1 alone: `soft_shell=False`, high=1.18, retry=0.90. Their baseline arrays, coverage,
and masks all reproduced exactly.

| Selected scene | Cases | Retry attempted | Retry adopted | Newly recovered true body points | Additional sheet→3D points |
|---|---:|---:|---:|---:|---:|
| Concave U-shaped inner-wall contact | 1 | 1 | 1 | 1,265 | 26 |
| Three-layer slab with 45° sheet contact | 36 | 25 | 21 | 7,623 | 674 |
| Total | 37 | 26 | 22 | 8,888 | **700** |

All 22 adopted attempts increase sheet-to-3D assignment. All 700 newly wrong
assignments lie in the volume core; 583 pass the eligibility flag and 11 enter the
hard core. The 15 unadopted cases preserve the saved high-pass outputs and masks.
There are no new main-cluster merges, but that does not eliminate partial absorption.
One slab case's ARI also decreases (0.7409216523 → 0.7384723763).

These scenes contain real solids. The failure is the assignment of neighboring
sheet points to 3D after volume recovery; it is not a claim that the empty tri-sheet
negative control was falsely certified as a solid. Seed certification controls and
whole-pipeline ownership controls test different properties.

Under the branch's predeclared rule, improvement in body recall accompanied by new
low-dimensional absorption is a failed adoption gate. No extra threshold or
truth-dependent gate was added to conceal these failures. The appropriate next
question is how local core/boundary evidence can protect ownership while permitting
external sheets, with these exact cases retained as controls.

## New evidence and reproduction

- `results/lf1_acceptance_summary.json`: 120-case pointwise acceptance totals.
- `results/lf1_boundary_controls_summary.json` and `results/lf1_boundary_controls.csv`:
  complete selected-control results and the failed adoption gate.
- `tests/test_lf1_fallback.py`: observable-state and RNG regression tests.
- `benchmarks/run_lf1_boundary_controls.py`: the independent selected-control runner.
- GitHub Actions run `48270722741` completed successfully at the fixed commit.
  It passed four state/RNG tests, 120/120 same-environment pointwise comparisons,
  117/117 untriggered checks, and all 3,552 geometric certification decisions.
  This execution success is distinct from the frozen-reference and adoption gates below.

The delivered raw bundle contains inputs, all prediction arms, configuration,
source/input hashes and dependency versions. Local working-tree manifests retain
their original Git identifier and dirty status; per-source SHA-256 identifies the
exact tested files and matches the published implementation. Timings come from
sequential fixed-order runs and are descriptive only.


## Fixed-commit CI and numerical reproducibility

The fixed-commit CI uses Python 3.11.18 / NumPy 2.4.6 / SciPy 1.17.1 /
scikit-learn 1.9.1, with a different Python/compiler build from the local run.
Its same-environment integrated-vs-external comparison passes in all 120 cases.
The three trigger cases and their four prediction arrays agree across environments.
CI mean body recall is 0.9663627244 → 0.9911080673, ARI
0.9787952692 → 0.9853097760, and macro-F1 0.9659481398 → 0.9808460916.

However, CI reproduces the archived frozen reference within its declared tolerances
in **83/84 cases**, not 84/84. `contact_witnesses_3_j00` exceeds tolerance: ARI
absolute difference 0.000933244230023611 and body-recall absolute difference
0.0005765350245027223. The local 84/84 exact result above must not be substituted
for this CI outcome.

Across local and CI, all 120 ordered input arrays, recorded source hashes and
prediction configurations agree. For each of the high-threshold, external-final
and integrated arms, only 112/120 cases have all four raw/refined arrays identical;
117/120 have identical dimensions. Fifteen dimension differences occur in three
cases, and eight cases have actual partition differences as well as some label
renumbering. No isolated cause has been established among runtime, dependencies,
compiler, or numerical libraries.

Therefore, the current claims are **same-environment implementation parity** and
**CAD-domain benefit on three reproduced failures**. Cross-environment exact
reproduction and general no-absorption acceptance have not passed. No tolerance
was loosened in this turn. See `results/lf1_ci_acceptance_receipt.json` and the full
comparison records in the raw bundle. CI artifact ZIP SHA-256:
`7f2cdab54c09884185e914b7071730761aa11b6ed0d478da985a64774c29bea4`.
