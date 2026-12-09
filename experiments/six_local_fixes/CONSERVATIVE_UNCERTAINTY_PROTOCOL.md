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
