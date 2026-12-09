# Frozen Proposition 2: maximum-error audit results

Date: 2026-12-09
Tested code commit: `7d930875d6e1f92468b889617952527875aa129d`
Report branch head: `6652149b641aebb5573ff6e74a66350b162147cc`
Workflow: [WG bounded uncertainty calibration](https://github.com/jerry-wnag/Waveguide/actions/runs/48293484810)

## 1. The exact frozen criterion

For the frozen 28-direction template, the spherical covering calculation gives

\[
\cos\delta=0.869552590401604,\qquad \delta=29.5933108211^\circ.
\]

With the frozen query radius `lambda = 0.96 * rho`, Proposition 2 gives

\[
R_{P2}=\lambda\cos\delta-\epsilon_{occ}-\eta,
\]

where epsilon_occ is the **measured maximum distance** from the 28 query positions to their observed support witnesses, and eta bounds the distance of every witness to the same closed convex object K. For a required ball radius r_min, the maximum allowed eta is

\[
\eta_{max}=\lambda\cos\delta-\epsilon_{occ}-r_{min}.
\]

The 0.94*s local query tolerance is an acceptance threshold; it is not substituted for the measured epsilon_occ. The implementation uses the maximum of the 28 actual nearest-support distances.

## 2. What was actually certified in this experiment

The synthetic perturbation generator supplies a known displacement bound U. For a support witness whose clean corresponding point lies in one known convex body K, its distance to K is at most U, so eta=U is justified. The runner uses synthetic truth labels **only to audit this premise**: all 28 support identities must have the seed's same object label and 3D dimension, and the scene must have a predeclared convex K.

This is an oracle validation of Proposition 2's same-object premise, not an inference-time classifier. If object membership or convexity is unknown, eta is not established and the method abstains. The nonconvex U-shaped cavity and scenes with unknown convexity are not given a global convex-K certificate.

## 3. Experiment and test completion

- 14 scenes x 20 paired seeds x 5 bounded-noise ratios = **1,400 completed cloud runs**.
- 8 predeclared convex synthetic scene families were eligible for the oracle premise (800 cloud/ratio cases); the other 600 cases were excluded from global convex-K certification.
- 706/800 convex-scene cases contained at least one actually accepted, provenance-valid candidate whose 28 nearest support identities all belonged to the same known convex object.
- 39/39 unit tests passed: 18 uncertainty-bound/audit tests, 7 max-worst-case and Proposition 2 candidate tests, 6 Proposition 2 formula/rotation tests, 4 capture tests, and 4 LF1 fallback state tests.
- The 28-direction covering cosine passed 12 random-rotation invariance tests.
- No production fit, label, default threshold, or fallback setting was changed.
- CI runtime: approximately 298.42 seconds.

## 4. Proposition 2 error budget versus the full candidate-chain budget

Across the 706 convex-scene cases with an eligible same-object witness:

| Quantity | Median | 10th percentile | 90th percentile |
|---|---:|---:|---:|
| Proposition 2-only positive-ball error limit, `lambda*cos(delta)-epsilon_occ` | 0.48838 | 0.43832 | 0.54170 |
| Combined maximum U after robust inball-scale and occupancy-scale gates | 0.07717 | 0.07077 | 0.07941 |
| Earlier auxiliary fixed-query/tetrahedron budget | 0.05410 | — | — |

The combined Proposition 2 budget is about **42.9% higher** at the median than the earlier auxiliary budget. The earlier budget had imposed the extra requirement that the 96%-radius query shell remain inside every perturbed tetrahedron, and had added U again to the fixed observed query-to-witness distance. Those are not terms in Proposition 2's support-function proof.

The combined maximum U is defined by the following separate conditions:

\[
\rho_{obs}-U>1.18\times0.94\,s_U,
\]
\[
\epsilon_{occ}<0.94\,s_L(U),
\]
\[
\lambda\cos\delta-\epsilon_{occ}-U>0,
\]

plus fixed-population stability. The query-shell-inside-tetrahedron condition is reported separately; it is not folded into the Proposition 2 maximum.

## 5. Which condition actually limits the combined budget?

Among the 706 cases with a valid same-object Proposition 2 candidate, the active constraint at the reported combined maximum was:

| Active constraint | Cases |
|---|---:|
| Robust inradius versus local-spacing upper bound | 698 |
| Occupancy distance versus local-spacing lower bound | 8 |
| Proposition 2 ball radius itself | 0 |

This is the main result: **the directional-covering ball in Proposition 2 is not the bottleneck in these convex synthetic cases. The frozen candidate-simplex pre-screen is.** The theorem-only error limit is much larger, but the candidate must still survive the 1.18 inradius/spacing gate.

## 6. Actual noise-ratio results

| U / reference spacing | Convex cases with same-object candidate | Same-object candidates passing all robust gates | Cases with at least one passing candidate |
|---:|---:|---:|---:|
| 0 | 140/160 | 7,295 | 140 |
| 0.025 | 139/160 | 7,242 | 139 |
| 0.05 | 140/160 | 7,597 | 140 |
| 0.10 | 143/160 | 0 | 0 |
| 0.20 | 144/160 | 0 | 0 |

At U/s=0.10 and 0.20, the Proposition 2 formula can still give a positive ball radius for many selected same-object witnesses. However, no candidate passes the robust inradius/spacing gate at those budgets. This is not a contradiction: the theorem's support-function margin and the candidate-simplex pre-screen are separate requirements.

The selected candidate's theorem-only ball-radius field is conditional on the oracle same-object premise; it must not be read as a full-pipeline certificate when the supported-candidate count is zero.

## 7. Mixed-support rejection

Among 709 convex-scene cases where the earlier auxiliary search selected a best witness, 10 selected witnesses had at least one of their 28 nearest support identities from a different truth object. The Proposition 2 oracle gate rejects such candidates because eta<=U is not justified for a mixed-object witness set.

This is exactly why the same-K premise cannot be silently assumed. In real unsupervised data, the truth labels used here are unavailable. Unless an independent geometric or sensor-derived bound establishes that all witnesses lie within eta of the same convex object, the correct output remains ambiguous/abstain.

## 8. Decision

1. Keep the exact Proposition 2 calculation as an audit-only certificate.
2. Keep the 1.18 inball pre-screen and LF1 fallback disabled by default.
3. Do not infer same-object support from query proximity alone.
4. Treat nonconvex/unknown-K cases as uncertified unless a valid local convex region and eta bound are established.
5. Next investigate the inradius-versus-local-spacing gate, since it limited 698/706 valid cases; do not lower it merely to recover recall.
6. Keep `main`, `v1.0.0`, paper outputs, and archived reference data read-only.

## Evidence

- [CI run and raw artifact](https://github.com/jerry-wnag/Waveguide/actions/runs/48293484810)
- [Frozen Proposition 2 source](https://github.com/jerry-wnag/Waveguide/blob/v1.0.0/docs/propositions.md)
- [Conservative uncertainty protocol](CONSERVATIVE_UNCERTAINTY_PROTOCOL.md)
- Artifact name: `wg-bounded-uncertainty`
- Artifact SHA-256: `52efcf56aaa821e1ba16cfe4fdaf24d223d2843773f8b38d98ad60f1cfc645e1`
