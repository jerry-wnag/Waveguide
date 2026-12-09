# Conservative geometric certification under bounded uncertainty

Date: 2026-12-09  
Scope: research protocol for the isolated branch `exp/six-local-fixes-20261209`.

## Governing principle

The algorithm must prefer **not assigning an ambiguous observation** over admitting a point that may be noise. Recovering every nominally true point is not the primary objective. The primary objective is to prevent unsupported geometric claims under realistic sampling error, measurement deviation, noise, and numerical uncertainty. Coverage/recall is optimized only after the conservative acceptance constraints are satisfied.

An abstained point is not deleted from the input. It remains in the residual/unassigned set and cannot act as a seed, an interior witness, or a certified core point unless it later obtains independent robust support.

## 1. Bounded-error model

For a one-dimensional line (L=\{(t,2):t\in\mathbb R\}), let the observed vertical coordinate be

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

### 7.1 A first conservative perturbation bound

Assume each observed vertex (p_j) differs from its unknown true position by at most (U) in Euclidean norm:

\[
\|p_j-p_j^*\|_2\le U.
\]

The convex hulls of the observed and true vertices are then within Hausdorff distance at most (U). Since the inradius is 1-Lipschitz under Hausdorff perturbation of compact convex bodies, a conservative lower bound is

\[
r_{\mathrm{LB}}\ge\max(0,r_{\mathrm{obs}}-U).
\]

This bound is deliberately conservative and may be loose; it is preferable to using the nominal inradius as if the vertices were exact.

The local spacing estimate is also uncertain. If each point has coordinate error at most (U), each pairwise distance changes by at most (2U). Consequently, a fixed order statistic such as a nearest-neighbor distance or its median has a worst-case perturbation of at most (2U), provided point identities/order in the statistic are held fixed. Under that limited model, an upper bound for the scale-based threshold is

\[
\epsilon_{\mathrm{UB}}=0.94(\hat s_i+2U).
\]

A provisional sufficient inball gate is therefore

\[
\boxed{r_{\mathrm{obs}}-U >
1.18\times0.94(\hat s_i+2U).}
\]

This is a derived worst-case sufficient condition for the inradius-vs-scale part only. It does **not** certify the 28-direction occupancy stencil, the seed identity, the chord graph, or the ownership of nearby points. Those steps require their own uncertainty propagation. The condition may reject many valid but weakly sampled structures; that is consistent with the conservative objective.

If the error is anisotropic or point-specific, replace the single (U) by per-point sets (mathcal U_j). The scalar bound above is not valid unless a common Euclidean upper bound really holds.

### 7.2 The uncertainty bound must have provenance

The algorithm must not infer a hard maximum error from the observed point cloud alone without assumptions. For every experiment record one of:

- `externally_bounded`: a sensor/quantization/calibration specification gives a defensible upper bound;
- `synthetic_bounded`: the generator explicitly samples perturbations from a bounded set and records the true bound;
- `estimated_under_assumptions`: a statistical estimate is used, with its distribution/contamination assumptions and confidence level stated; it is not called a hard guarantee;
- `unknown`: no defensible bound is available; robust certification is withheld or the result is explicitly exploratory.

Do not silently convert RMS error, standard deviation, median absolute deviation, or a percentile into a worst-case bound.

### 7.3 Occupancy query uncertainty remains open

The current stencil query asks whether all 28 nominal query locations have nearby observed support within `eps`. Under vertex/query uncertainty, a nominal pass is not a robust pass. Each stencil location must be propagated to an admissible region, and support must remain present under the declared perturbation and nuisance model. If only nominal nearest-neighbor support is available, the occupancy result is `compatible`, not `certified`.

No permissive multi-scale expansion is authorized by this protocol. Increasing the query radius can make an unrelated sheet or noise point become a witness.

### 7.4 Required next experiment

Before changing the inball gate, run a bounded synthetic perturbation study on the existing paired CAD and geometric controls:

- fix the clean base cloud and its point ordering;
- generate bounded perturbations at known (U/s_i) ratios, including zero and values that approach the available inball margin;
- compare nominal (r_{in}), the conservative lower bound (r_{in}-U), and the provisional sufficient gate above;
- separately record candidate-simplex rejection, occupancy rejection, 3D false acceptance, low-dimensional absorption, and abstention;
- include sheet/body contacts, orthogonal sheets, hollow surfaces, thin slabs, and isolated outliers;
- do not tune (U) from the test labels or choose it retrospectively to rescue recall.

The experiment is a calibration of a conservative sufficient condition, not an attempt to maximize recovered points. No source implementation or frozen parameter is changed by this protocol addition.
