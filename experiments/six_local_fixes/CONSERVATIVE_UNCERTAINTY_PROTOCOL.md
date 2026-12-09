# Conservative geometric certification under bounded uncertainty

Date: 2026-12-09  
Scope: research protocol for the isolated branch `exp/six-local-fixes-20261209`.

## Governing principle

The algorithm must prefer **not assigning an ambiguous observation** over admitting a point that may be noise. Recovering every nominally true point is not the primary objective. The primary objective is to prevent unsupported geometric claims under realistic sampling error, measurement deviation, noise, and numerical uncertainty. Coverage/recall is optimized only after the conservative acceptance constraints are satisfied.

An abstained point is not deleted from the input. It remains in the residual/unassigned set and cannot act as a seed, an interior witness, or a certified core point unless it later obtains independent robust support.

## 1. Bounded-error model

For a one-dimensional line \(L=\{(t,2):t\in\mathbb R\}\), let the observed vertical coordinate be

\[
z_i=2+e_{s,i}+e_{n,i}+e_{num,i},
\]

where the terms denote sampling/quantization error, physical noise, and numerical error. If these are hard absolute bounds,

\[
|e_{s,i}|\le x,\qquad |e_{n,i}|\le y,\qquad
|e_{num,i}|\le \nu,
\]

then the admissible observation interval is

\[
\boxed{z_i\in[2-(x+y+\nu),\;2+(x+y+\nu)]}.
\]

If numerical error is negligible or already included in the stated precision budget, set \(\nu=0\). The sum is a worst-case bound; it is not the correct combination rule for standard deviations or arbitrary probabilistic error summaries.

For a candidate geometric set/manifold \(M\), define its admissible observation tube

\[
\mathcal T_U(M)=\{q:\operatorname{dist}(q,M)\le U\},
\qquad U=\delta_s+\eta_n+\nu.
\]

For two competing explanations \(M_1,M_2\), points in
\(\mathcal T_U(M_1)\cap\mathcal T_U(M_2)\) are pointwise ambiguous. If the noise/background process is unconstrained and may reproduce the same point set, no point-only algorithm can guarantee which explanation generated those observations.

This is a statement about identifiability, not a claim that every point in a band is always impossible to classify from the **whole point cloud**. A coherent collective pattern may supply additional evidence if the noise model imposes restrictions. Such restrictions must be stated and tested, not silently assumed.

## 2. What may be inferred from the point cloud

- A point outside a candidate's admissible tube is inconsistent with that candidate under the declared error bounds.
- A point inside one candidate's tube is merely compatible with it; compatibility is not proof of membership.
- If competing admissible explanations overlap, the point is marked **ambiguous** unless robust collective evidence separates them.
- A set-level decision is allowed only when its support remains valid under the declared perturbation budget and against the tested nuisance alternatives.
- If the error/noise bound cannot be identified from instrument metadata or from the point set without additional assumptions, the method must report the bound as unknown and avoid claiming a certified separation. It must not manufacture a precise noise radius from the same data.

## 3. Three-way decision, not forced binary labeling

Every candidate point/region receives one of three states:

1. **Certified** — the intended geometric explanation remains valid for all perturbations in the declared admissible set, and competing tested explanations are separated by a positive robust margin.
2. **Ambiguous / abstain** — more than one explanation remains admissible, or the robust margin is non-positive/unknown. Keep the point in the residual set; do not use it as a seed or witness and do not force a dimension/instance label.
3. **Rejected for this candidate** — the candidate is inconsistent with the point/region under the declared bounds. This does not automatically prove another candidate owns it.

This makes abstention explicit. A point can be geometrically real but still not be safely attributable from the available observations.

## 4. Consequences for Waveguide

### 4.1 Inball and simplex certification

The existing nominal condition `r_in >= 1.18 * eps` is not sufficient when candidate vertices are uncertain. For a candidate simplex \(S\), use a conservative lower bound

\[
r_{\mathrm{LB}}(S)=
\inf_{\Delta p_j\in\mathcal U_j}
r_{\mathrm{in}}\bigl(\operatorname{conv}\{p_j+\Delta p_j\}\bigr).
\]

Only certify the volume witness when

\[
r_{\mathrm{LB}}(S)>1.18\,\epsilon
\]

and the interior-occupancy evidence also survives the same perturbation model. A nominal inradius that passes while its robust lower bound fails is ambiguous, not a reason to lower the threshold. If a tractable conservative lower bound is unavailable, abstain rather than substitute a point estimate.

### 4.2 Occupancy witnesses

A single point inside a nominal query ball is not enough. Witnesses must:
- be eligible under their own local support/uncertainty test;
- provide the required independent directional support;
- remain interior witnesses under admissible perturbations;
- not be explainable solely by a competing lower-dimensional sheet or nearby structure.

If the available point set cannot establish these conditions, the occupancy query returns **unknown/abstain**, not a permissive positive.

### 4.3 Boundary ownership

For a point near a solid/sheet contact, compare robust residual intervals, not just nominal residuals. If candidate A has residual interval \([r_A^-,r_A^+]\) and candidate B has \([r_B^-,r_B^+]\), assign to A only when its worst admissible residual is separated from B's best admissible residual by a positive margin, e.g.

\[
r_A^+ + m < r_B^-.
\]

If the intervals overlap, do not force the point into the solid or the sheet. Keep it unassigned. A local boundary frame may help estimate the intervals, but it cannot erase overlap or certify an ownership claim by itself.

### 4.4 Threshold fallback

The LF1 low-threshold retry may propose a candidate for diagnostic purposes, but it must not automatically authorize a new 3D core or absorb adjacent low-dimensional points. Given the observed 700 additional sheet-to-3D assignments in the boundary counterexamples, the integrated fallback remains **disabled by default**. The high threshold remains 1.18 until a robust uncertainty/ownership gate passes the negative controls.

### 4.5 Local tangent and boundary frame

The LF6 global-centroid normal and the no-rank-guard variant are not acceptable as general ownership rules. Local frames may be used to construct competing geometric hypotheses, but final ownership must be based on conservative residual separation. Concave walls, edges, thin slabs, and parallel sheets remain mandatory controls.

## 5. Evaluation objective and acceptance gate

Use a lexicographic objective:

1. Minimize unsupported inclusion / false 3D assignment / cross-object absorption under the declared uncertainty model.
2. Preserve the geometric certification constraints and negative-control behavior.
3. Among methods satisfying 1 and 2, maximize certified coverage and recall.
4. Report abstention/coverage and runtime alongside ARI, IoU, precision, and recall.

A method fails the conservative gate if it increases unsupported low-dimensional-to-3D assignments, even when aggregate ARI or body recall improves. Report per-scene and per-seed paired results; do not let a large easy subset hide a small but systematic contamination mode.

Required reporting:
- declared sampling, noise, and numerical uncertainty bounds and how they were obtained;
- certified / ambiguous / rejected counts;
- robust inradius and occupancy margins;
- false 3D assignments, low-dimensional absorption, cross-object merges, and body-point abstentions;
- coverage-risk curves and per-dimension precision/recall;
- exact input, source, environment, and prediction hashes.

## 6. Immediate experimental decisions

- Keep `v1.0.0`, `main`, archived paper outputs, and reference data read-only.
- Keep the nominal 1.18 threshold as the default; keep LF1 fallback disabled by default.
- Do not implement global threshold relaxation, unconditional multi-scale occupancy escalation, or rank-guard removal.
- Before coding a new LF6 boundary rule, recover the original 118-point input and express its sampling/noise uncertainty budget. The synthetic LF6 family is a separate control, not a substitute for that original case.
- For LF2–LF5, begin with uncertainty envelopes and negative controls; do not optimize recall until the conservative gate is satisfied.
- If the admissible tubes overlap and no point-set-only collective evidence separates them, explicitly abstain. This is a correct algorithmic outcome, not a defect to be tuned away.

## Interpretation limit

“Only use the point cloud” does not make arbitrary noise identifiable. A hard error bound can rule out points outside a candidate tube, but it cannot prove that every point inside the tube belongs to the candidate. Estimating a noise bound from the point cloud itself requires assumptions (e.g. contamination fraction, smoothness, or a noise distribution). Those assumptions must be exposed as model conditions and stress-tested. Without them, the conservative output is an ambiguity set, not a fabricated certainty.

## 7. Mapping the protocol to the current frozen implementation

A read-only source audit of `v1.0.0` establishes the following:

- `waveguide/_engine/chords.py` defines `GEOMETRIC_EPS = 0.94`.
- `ChordProbe._calibrate` may recalibrate local `spacing` from the outer ring of a near-coincident packet; otherwise the inherited local spacing estimate is used.
- `chord_decode` sets the local query tolerance to `eps = GEOMETRIC_EPS * model.spacing[seed]`.
- `inball_test` currently applies the nominal gate `r_in >= 1.18 * eps`, then tests a 28-direction stencil at `0.96 * r_in`.
- The source does not currently carry a separately calibrated per-point measurement/noise bound (U_i). Therefore `eps` must not be described as a measured noise bound.

This distinction matters: local point spacing is a geometric sampling scale; it is not, by itself, an estimate or upper bound on sensor noise.

### 7.1 Corrected bound for the actual adaptive spacing implementation

Assume each observed vertex \(p_j\) differs from its unknown true position by at most \(U\) in Euclidean norm:

\[
\|p_j-p_j^*\|_2\le U.
\]

The observed convex hull eroded by a radius-\(U\) ball lies inside every feasible corresponding true convex hull. Thus a conservative inradius bound is

\[
r_{\mathrm{true}}\ge r_{\mathrm{LB}}=\max(0,r_{\mathrm{obs}}-U).
\]

For \(r_{\mathrm{obs}}\ge U\), the ball with the **observed fixed center** and radius \(r_{\mathrm{obs}}-U\) lies in every corresponding true hull. If \(r_{\mathrm{obs}}<U\), clipping the radius to zero does not certify the center.

The earlier provisional expression `spacing_observed + 2*U` is **not a valid general bound for the actual WG spacing**. Each fixed point's ranked neighbor distance has a \(2U\) bound, but the outer median chooses an adaptive set of neighboring points. A tested six-point example changes spacing from 0.555 to approximately 1.05208 under a maximum displacement of only \(2\times10^{-6}\). The old formula is retained only as a special case when the outer support is proved fixed; it is not used by the implemented audit.

Let \(a_j\) denote each point's observed second-other-neighbor distance, and \(R_i\) the seed's third-other-neighbor distance. Every feasible outer neighbor belongs to

\[
C_i(U)=\{i\}\cup\{j:\|p_j-p_i\|\le R_i+4U\}.
\]

Take the three largest \(a_j+2U\) from \(C_i(U)\setminus\{i\}\), include the mandatory seed value \(a_i+2U\), and take their median to obtain \(s^{\rm UB}_{i,\rm base}\). The analogous three smallest \(\max(0,a_j-2U)\) give a lower bound. For fewer than four points, use the actual outer-neighbor count.

If ChordProbe calibration cannot be excluded, use

\[
s_i^{\rm UB}=\max(s^{\rm UB}_{i,\rm base},d_{i,(8)}+2U).
\]

The base lower bound remains valid because calibration can only increase spacing. At \(U=0\), return the actual observed calibrated scale. The implementation covers possible neighbor changes and only uses the tighter base upper bound when a necessary calibration condition is proved impossible.

The sufficient radius-versus-scale gate is therefore

\[
\boxed{r_{\mathrm{obs}}-U >1.18\times0.94\,s_i^{\rm UB}.}
\]

The actual endpoints are adaptive ray/sphere interpolations, not original sample points. The audit records their two raw point identities and observed coefficient \(t\), then freezes this construction. Since \((1-t)p_a+tp_b\) with \(0\le t\le1\) has displacement at most \(U\), the bound applies to these corresponding vertices. It does **not** assert that rerunning the trace finds the same endpoint or candidate.

The input has fixed, distinct identities. If the observed minimum separation is not strictly greater than \(2U\), possible coalescence under `np.unique` makes this pipeline claim uncertain and the audit abstains. Unknown error budgets and invalid endpoint provenance also abstain.

Full proofs, the counterexample and scope conditions are in [the bound derivation](UNCERTAINTY_BOUND_DERIVATION.md). These statements concern geometry in exact real arithmetic. The executable uses float64 with an explicit engineering margin; it is not a verified interval-arithmetic implementation.

### 7.2 The uncertainty bound must have provenance

The algorithm must not infer a hard maximum error from the observed point cloud alone without assumptions. For every experiment record one of:

- `externally_bounded`: a sensor/quantization/calibration specification gives a defensible upper bound;
- `synthetic_bounded`: the generator explicitly samples perturbations from a bounded set and records the true bound;
- `estimated_under_assumptions`: a statistical estimate is used, with its distribution/contamination assumptions and confidence level stated; it is not called a hard guarantee;
- `unknown`: no defensible bound is available; robust certification is withheld or the result is explicitly exploratory.

Do not silently convert RMS error, standard deviation, median absolute deviation, or a percentile into a worst-case bound.

### 7.3 Fixed finite-query support is weaker than physical occupancy

The implemented diagnostic freezes the original 28 world-coordinate query locations; it does not silently move a query to find a more convenient witness. A query at distance \(d\) from an observed support point stays within \(d+U\) of its true corresponding point. Require

\[
d+U<0.94\,s_i^{\rm LB}.
\]

The query must also lie inside the common shrunken inball. For the original stencil at \(0.96r_{\rm obs}\), this requires

\[
0.96r_{\rm obs}+U<r_{\rm obs}.
\]

The support comparison uses the scale **lower** bound, whereas the radius gate uses the scale **upper** bound. Both gates have explicit numerical margins. Passing them proves only these finite geometric proximity statements. It does not establish continuous filling of the ball, absence of an unrelated sheet, or common physical object membership.

For the corresponding position of an uncertain target sample to lie in the common ball, the coverage diagnostic requires \(\|p_{\rm obs}-c_{\rm obs}\|+2U<r_{\rm obs}\). Merely testing the observed target against \(r-U\) would omit its own uncertainty.

No permissive multi-scale expansion is authorized by this protocol. Increasing the query radius can make an unrelated sheet or noise point become a witness.

### 7.4 Completed calibration and adoption boundary

`benchmarks/run_bounded_uncertainty.py` implements the bounded perturbation study on 14 fixed base scenes, 20 paired seed/pose realizations and five budgets \(U/s_{\rm ref}\in\{0,.025,.05,.10,.20\}\). The reference unit is the median second-other-neighbor distance of the fixed unique clean scene; the generator declares \(U\) before fitting. Truth is used only for evaluation.

The audit observes actual full fits and retains only inballs that the original fit actually tested and passed. It separates the radius/scale gate, fixed query containment, finite support margin and conditional point coverage. Nominal predictions remain available unchanged. All physical ownership states stay `unresolved`.

See [the calibration results](BOUNDED_UNCERTAINTY_RESULTS.md). Finite experiments falsify implementation errors and measure conservatism; the proofs establish the stated local all-perturbation bounds. They do not upgrade a finite set of controls into a universal noise model, and a filter's lack of new inclusions is not an independent safety result.

This phase does not change the production implementation, nominal threshold, fallback default, or forced-label behavior. The diagnostic masks are not an alternative released segmentation algorithm.

## 8. Frozen Proposition 2: the actual maximum-error ball

The frozen theorem is stronger and more specific than the auxiliary inradius-contraction audit. For the 28 fixed unit directions D={u_i}, let

\[
\delta=\max_{w\in\mathbb S^2}\min_i\angle(w,u_i),
\qquad \cos\delta=0.869552590401604,
\qquad \delta\approx29.5933108211^\circ.
\]

The value is computed from the centered inradius of the convex hull of the 28 directions and is rotation invariant. The frozen query radius is \(\lambda=0.96\rho\). If every query \(y_i=c+\lambda u_i\) has an observed witness \(x_i\) with

\[
\epsilon_{\mathrm{occ}}=\max_i\|x_i-y_i\|_2,
\]

and all witnesses lie within \(\eta\) of the same closed convex object K, then

\[
\boxed{B(c,\lambda\cos\delta-\epsilon_{\mathrm{occ}}-\eta)\subseteq K.}
\]

For a required certified radius \(r_{\min}\), the largest allowed witness-to-object deviation is

\[
\boxed{\eta_{\max}=\lambda\cos\delta-\epsilon_{\mathrm{occ}}-r_{\min}.}
\]

This is the frozen Proposition 2 maximum-error criterion. The finite query tolerance \(0.94s_i\) is an acceptance threshold; the theorem's \(\epsilon_{\mathrm{occ}}\) is the actual maximum query-to-witness distance, not automatically the full threshold.

### 8.1 Coordinate uncertainty and the same-object premise

If the 28 observed witnesses correspond to clean points in one known convex object and every observed point is within displacement U of its clean counterpart, then \(\eta\le U\). The guaranteed radius is at least

\[
R_{P2}(U)=0.96\rho_{\mathrm{obs}}\cos\delta-\epsilon_{\mathrm{occ}}-U.
\]

Thus the Proposition 2-only positive-radius limit is

\[
U_{P2}^{*}=0.96\rho_{\mathrm{obs}}\cos\delta-\epsilon_{\mathrm{occ}}-r_{\min}.
\]

This conclusion is conditional on all 28 witnesses belonging to the same convex object. If a query is supported by a neighbouring sheet, an outlier, or another instance, the premise \(\eta\le U\) is not established. The algorithm must abstain unless an independent bound on that witness's distance to the same K is available.

Synthetic labels may be used to audit whether this premise held in a generated case. They must not be used to select candidates or as an inference-time ownership oracle. Nonconvex scenes, including the U-shaped cavity, do not receive a global convex-K certificate.

### 8.2 Keep three different budgets separate

The following are distinct and must be reported separately:

1. Proposition 2 ball budget: \(U_{P2}^{*}\), from \(\lambda\cos\delta-\epsilon_{\mathrm{occ}}-\eta\).
2. Candidate-simplex budget: the largest U for which \(\rho_{\mathrm{obs}}-U>1.18\times0.94s_U\).
3. Frozen query-shell containment budget: if one additionally insists that the fixed \(0.96\rho\) query shell remain inside every corresponding perturbed tetrahedron, \(U<0.04\rho_{\mathrm{obs}}\).

The third condition is an extra preservation condition for the original query placement; it is not a term in Proposition 2's support-function proof. The earlier best-witness budget audit included this extra containment condition and a more conservative support-distance perturbation. It must therefore be described as an auxiliary fixed-query/tetrahedron audit, not as the frozen Proposition 2 maximum-error result.

### 8.3 Implementation and inference-time restriction

The experimental helper prop2_uncertainty.py computes the exact 28-direction covering cosine and the Proposition 2 radius. The paired runner separately audits whether the 28 nearest support identities share the seed's known convex synthetic object. It reports an oracle-only Proposition 2 budget for those cases and abstains for unknown/nonconvex scenes. This is an evaluation of the theorem's premise, not a deployable unsupervised ownership test.

The production algorithm, default 1.18 threshold, and frozen tag remain unchanged.