# Maximum worst-case error budget: 1,400-case result

Date: 2026-12-09
Branch: `exp/six-local-fixes-20261209`
Commit tested: `6d77cccb269031564a4466c3679c785875cb6201`
Workflow: [WG bounded uncertainty calibration](https://github.com/jerry-wnag/Waveguide/actions/runs/48287988276)

## Scope

The experiment evaluates the maximum admissible displacement budget of the best **actually accepted and provenance-valid frozen inball witness** in each observed fit. It does not search every mathematically possible simplex, rerun Waveguide under every perturbed cloud, certify physical object membership, or change production labels.

Each candidate must satisfy all three strict worst-case margins:

1. Inradius versus upper local-spacing envelope: `r_obs - U > 1.18 * 0.94 * s_upper(U)`.
2. Fixed 28-query stencil remains inside the common eroded tetrahedron: `max_query_radius + U < r_obs`.
3. Fixed queries retain support under the lower local-spacing envelope: `max_query_distance + U < 0.94 * s_lower(U)`.

The search maximizes U over all actually accepted candidates. A cloud with no eligible accepted witness reports U*=0 and no candidate. A positive U* means at least one captured witness satisfies these geometric and finite-support conditions up to that budget; it is not a whole-object noise tolerance.

## Execution and regression verification

- 14 scenes × 20 paired seeds × 5 bounded-noise ratios = **1,400 completed cloud runs**.
- All corresponding-point displacement checks passed.
- All fixed-observation budget sweeps were monotone: increasing U never introduced a newly retained witness.
- Unknown error budgets abstained in every case.
- **31/31 unit tests passed**: 18 uncertainty-bound/audit tests, 5 max-min selection tests, 4 transparent capture tests, and 4 LF1 fallback state tests.
- Production algorithm and labels were not modified by the audit.
- Runtime for the complete 1,400-cloud run: approximately 235.56 seconds in the recorded CI environment.

## Maximum witness error budget

| Statistic | Result |
|---|---:|
| Clouds | 1,400 |
| Clouds with positive U* | 900 (64.29%) |
| Median U* across all clouds, including no-witness zeros | 0.052772 |
| 10th percentile U* | 0 |
| 90th percentile U* | 0.054633 |
| Median U*/reference spacing | 0.051591 |

At the actual synthetic error budgets, at least one witness survived in:

| Actual U / reference spacing | Clouds with supported witnesses | Supported witnesses | Body points in supported-ball overlay | Nuisance points in overlay |
|---:|---:|---:|---:|---:|
| 0 | 175/280 | 7,464 | 20,106 | 2 |
| 0.025 | 163/280 | 7,347 | 18,238 | 0 |
| 0.05 | 147/280 | 6,797 | 16,564 | 0 |
| 0.10 | 0/280 | 0 | 0 | 0 |
| 0.20 | 0/280 | 0 | 0 | 0 |

The overlay counts are local inner-ball coverage only, not total object recall. Even at zero coordinate perturbation, only 20,106 of 316,520 body points were inside the audited supported-ball overlay. The method deliberately leaves the rest unassigned by this audit.

## Which constraint limits U*?

Among the 900 clouds with a positive U*, the active limiting margin for the reported best witness was:

| Limiting condition | Clouds | Share of positive-U* clouds |
|---|---:|---:|
| Fixed query stencil remains inside the common ball | 730 | 81.11% |
| Inradius versus local-spacing upper bound | 163 | 18.11% |
| Finite query support | 7 | 0.78% |

Thus, for most positive cases, the maximum error budget is capped by the frozen 96%-radius query shell: it leaves only about 4% of the observed inradius as radial uncertainty slack. This is a real restriction of the combined frozen witness test, but it must not be mistaken for the intrinsic maximum error tolerance of the inball geometry alone.

The next diagnostic should therefore report separate quantities for (a) robust inball-versus-spacing tolerance, (b) fixed-query common-ball tolerance, and (c) finite-support tolerance. They must not be collapsed into a single number when comparing geometric improvements. Moving the query shell inward would be a separate algorithm variant and must be tested against hollow structures, concave cavities, thin slabs, and sheet/body contacts; it is not authorized by this result.

## Remaining counterexample and limits

- The concave U-wall scene still has **2 nuisance points** in the supported-ball overlay at zero coordinate noise. This shows that a geometrically robust local witness plus finite nearby support still does not establish semantic ownership.
- At positive ratios 0.025 and 0.05, no nuisance points were included in these overlays, but this finite synthetic result is not a universal false-acceptance guarantee.
- `physical_ownership_certified` remains zero for all points; every point is recorded as unresolved by this audit.
- The mathematical bounds are exact-real statements for fixed corresponding point identities and frozen endpoint interpolation. The implementation uses float64 and engineering guards, not verified interval arithmetic.
- Fresh perturbed Waveguide fits may change candidate identities, graph topology, endpoints, and labels. The monotonicity claim applies to a fixed captured observed fit.

## Implementation comparison

The global vectorized max-min search and the earlier per-seed search returned exactly the same scalar U* for all 1,400 paired cases, and the same geometry/support witness counts. The global implementation removes repeated full-cloud spacing-envelope rebuilds by evaluating all candidate seeds together. The final tested commit also includes deterministic candidate selection and regression coverage.

## Decision

1. Keep the maximum-worst-case witness search as an **audit-only diagnostic**.
2. Do not enable LF1 low-threshold fallback or alter the frozen 1.18 default.
3. Do not interpret U* as whole-object robustness or point ownership.
4. In the next stage, decompose the three error tolerances and investigate the 96% query-shell bottleneck without moving the shell or relaxing acceptance until the negative controls justify it.
5. Keep `main`, `v1.0.0`, paper outputs, and archived reference data read-only.

## Evidence

- [CI run and uploaded raw artifact](https://github.com/jerry-wnag/Waveguide/actions/runs/48287988276)
- [Experiment branch](https://github.com/jerry-wnag/Waveguide/tree/exp/six-local-fixes-20261209)
- Artifact SHA-256: `cf0734cf64473000a575fc46b9653a68f5431875456133095f78ae95c307591d`
- Artifact: `wg-bounded-uncertainty`, run `48287988276` (raw 1,400-case NPZ/CSV/JSON evidence).

## Important scope correction: this is not the frozen Proposition 2 maximum-error result

The reported U* above includes the extra fixed-query common-ball containment condition and a conservative support-distance perturbation. It is an auxiliary tetrahedron/query audit. The frozen Proposition 2 criterion is instead

\[
R_{P2}(U)=\lambda\cos\delta-\epsilon_{\mathrm{occ}}-\eta,
\qquad \lambda=0.96\rho,\quad \cos\delta=0.869552590401604.
\]

Here epsilon_occ is the measured maximum distance from the 28 query locations to their observed witnesses, and eta must bound the distance of every witness to the same closed convex object. The exact Proposition 2 audit is being implemented separately. Synthetic object labels may audit this same-object premise but cannot be used as an inference-time certificate.

Do not cite the U* values in this report as Proposition 2 error tolerances. See CONSERVATIVE_UNCERTAINTY_PROTOCOL.md, Section 8.