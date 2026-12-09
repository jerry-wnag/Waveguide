# LF1 results: inball threshold and conditional retry

Date: 2026-12-09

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
- retried only 3 cases, with about 2.3% average runtime overhead.

## Negative controls

The threshold sweep made 3,552 geometric certification decisions across 888 fixed control clouds:
- 216 uniform and 216 jittered rotations of orthogonal three-sheet controls;
- 216 uniform and 216 jittered rotations of cube-corner positive controls;
- hollow-sphere, flat-sheet, and bent-sheet controls.

Across all four thresholds, there were zero false-solid decisions on the negative controls and zero missed-solid decisions on the cube-corner positives.

These controls are finite geometric families, not a proof of universal false-positive safety.

## Decision

**Retain 1.18 as the default. Keep the high-first 0.90 retry as an opt-in experimental policy.**

The threshold issue is supported by exact replay and paired validation. The proposed QR search is not justified as a recall fix for this implementation because the observed candidate set is already exhaustively enumerated over the support graph and ordered by inradius.

The external retry has been tested. An integrated `WaveguideV1(inball_fallback_ratio=0.90)` implementation is being checked separately for exact parity with the external two-pass procedure before it is considered usable.

## Artifacts

The raw CSV/JSON outputs are retained in the GitHub Actions artifact `wg-lf1-inball-ablation` for run `48264574324` (120-case sweep and extended controls).
