# Bounds for frozen geometric witnesses under bounded displacement

Date: 2026-12-09  
Scope: the isolated experiment on `exp/six-local-fixes-20261209`.

This note derives the bounds used by `uncertainty_bounds.py`,
`inball_capture.py`, and `benchmarks/run_bounded_uncertainty.py`. The conclusions
concern convex hulls, corresponding point identities, and finitely many fixed
distance queries. They do not establish that a physical object fills a hull,
that a sample belongs to an object, or that a fresh Waveguide run returns the
same candidates or labels.

The arguments below are statements in exact real arithmetic. The implementation
uses float64 and numerical margins; it is not a verified interval implementation.

## 1. Model, notation, and external mathematical tools

Let the observed, distinct point identities be

\[
\widehat P=(\widehat p_1,\ldots,\widehat p_n),\qquad n\ge3.
\]

An admissible corresponding point set satisfies

\[
P^*=(p_1^*,\ldots,p_n^*),\qquad
\|p_j^*-\widehat p_j\|_2\le U\quad\text{for every }j.
\]

Here \(U\ge0\) is a known common Euclidean displacement bound. It does not denote
sampling spacing, an RMS error, a percentile, or an estimate extracted from this
same point cloud without assumptions. The mathematical uncertainty family allows
every joint displacement satisfying these per-point bounds, including a common
translation of all points by any vector of norm at most \(U\).

Write \(B_U=\{u:\|u\|_2\le U\}\) and \(B(c,r)=c+B_r\) for a closed Euclidean
ball. For a nonempty compact convex set \(K\), its support function is

\[
h_K(a)=\sup_{x\in K}a^Tx.
\]

The background tools are the separating/supporting hyperplane framework and the
characterization of containment by support functions: for closed convex \(B\),
\(A\subseteq B\) iff \(h_A(a)\le h_B(a)\) for every \(a\). See Stephen Boyd and
Lieven Vandenberghe, *Convex Optimization*, section 2.5 and exercise 3.35(d), in
the [authors' original book PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).
The Waveguide-specific envelopes and acceptance conditions below are derived
here; they are not attributed to that book.

All geometric claims below remain conditional on the stated error model. A
sample marked as an outlier can have an exact, known coordinate and still have
unknown physical ownership. Coordinate uncertainty and semantic contamination
are different uncertainties.

## 2. Corresponding vertices, support functions, and the inradius bound

Let observed vertices \(\widehat v_1,\ldots,\widehat v_m\) and corresponding
vertices \(v_1^*,\ldots,v_m^*\) obey
\(\|v_j^*-\widehat v_j\|_2\le U\). Define

\[
\widehat K=\operatorname{conv}\{\widehat v_j\},\qquad
K^*=\operatorname{conv}\{v_j^*\}.
\]

For any direction \(a\), the Cauchy--Schwarz inequality gives

\[
|a^Tv_j^*-a^T\widehat v_j|\le U\|a\|_2.
\]

Taking maxima over corresponding vertices yields

\[
h_{\widehat K}(a)-U\|a\|_2
\le h_{K^*}(a)
\le h_{\widehat K}(a)+U\|a\|_2.
\tag{1}
\]

One can also see the Hausdorff bound directly: use the same convex coefficients
to pair any point of one hull with a point of the other. The paired displacement
is at most \(U\). Thus \(d_H(\widehat K,K^*)\le U\).

Suppose \(B(\widehat c,\widehat r)\subseteq\widehat K\), where
\(\widehat r\ge U\). The ball's support function and (1) imply

\[
\begin{aligned}
h_{B(\widehat c,\widehat r-U)}(a)
&=a^T\widehat c+(\widehat r-U)\|a\|_2\\
&\le h_{\widehat K}(a)-U\|a\|_2\\
&\le h_{K^*}(a).
\end{aligned}
\]

Therefore the **same fixed observed center** satisfies

\[
\boxed{B(\widehat c,\widehat r-U)\subseteq K^*\quad
\text{for every admissible corresponding hull, if }\widehat r\ge U.}
\tag{2}
\]

Taking an observed maximum inscribed ball gives the scalar bound

\[
\boxed{r_{\rm in}(K^*)\ge\max(0,r_{\rm in}(\widehat K)-U).}
\tag{3}
\]

Interchanging the two hulls also gives
\(|r_{\rm in}(K^*)-r_{\rm in}(\widehat K)|\le U\). Inradius is taken in the
fixed ambient space: a lower-dimensional hull has inradius zero.

### 2.1 A zero lower bound does not certify the old center

When \(\widehat r<U\), the truncation in (3) says only that the unknown inradius
is nonnegative. It does **not** assert
\(\widehat c\in K^*\), nor does it justify calling \(\{\widehat c\}\) a common
safe ball.

For example, the right tetrahedron with vertices
\(0,e_1,e_2,e_3\) has incenter \((r,r,r)\), where
\(r=1/(3+\sqrt3)\). Translate every vertex by \((U,0,0)\), with \(U>r\).
Every displacement is allowed, but the translated hull lies in \(x\ge U\)
and the old incenter does not. The implementation consequently abstains when
the required positive margins are absent; a degenerate tetrahedron's placeholder
center carries no membership claim.

## 3. The common geometric core is an erosion

Define the erosion of the observed hull by the error ball as

\[
\widehat K\ominus B_U
=\{x:x+B_U\subseteq\widehat K\}.
\]

Under the full displacement family in section 1, the intersection of all
corresponding hulls is exactly

\[
\boxed{\bigcap_{P^*\ \mathrm{admissible}}K^*
=\widehat K\ominus B_U.}
\tag{4}
\]

For the first inclusion, if \(x+B_U\subseteq\widehat K\), support functions give
\(a^Tx+U\|a\|_2\le h_{\widehat K}(a)\). Combining with (1) gives
\(a^Tx\le h_{K^*}(a)\) for every direction, so \(x\in K^*\) for every
admissible hull.

For the other inclusion, let \(x\notin\widehat K\ominus B_U\). There is a
vector \(b\in B_U\) such that \(x+b\notin\widehat K\). Translating all
underlying points by \(-b\) is admissible and produces the hull
\(\widehat K-b\), which excludes \(x\). Hence \(x\) is not in the common
intersection.

The equality also applies to the frozen convex-combination construction below:
common translation of all underlying points translates every frozen vertex by
the same vector. If a different uncertainty model excludes some translations,
the erosion remains a sufficient common core, but equality need not hold.

Equation (2) provides a convenient inner approximation to (4): a ball of radius
\(\widehat r-U\) at the observed incenter. It does not require the incenter of
each perturbed tetrahedron to remain fixed.

## 4. Frozen endpoint interpolation preserves the vertex budget

The production `chords.endpoints` function traces adaptive paths, selects the
first segment crossing a scale-dependent sphere, solves an intersection, and
deduplicates directions. Repeating these operations on perturbed input can change
the segment identities, interpolation weights, and number of endpoints. No
\(U\)-bound on those freshly recomputed endpoints follows from the input bound.

The capture experiment instead saves the observed raw-point identities \(a,b\)
and coefficient \(t\), with \(0\le t\le1\), and defines the corresponding
frozen construction

\[
\widehat v=(1-t)\widehat p_a+t\widehat p_b,
\qquad v^*=(1-t)p_a^*+tp_b^*.
\]

Then

\[
\|v^*-\widehat v\|_2
\le(1-t)\|p_a^*-\widehat p_a\|_2+t\|p_b^*-\widehat p_b\|_2
\le U.
\tag{5}
\]

The seed itself is another corresponding raw point. Thus the captured seed and
three frozen endpoints satisfy the vertex hypothesis of sections 2--3. Shared
raw parents and correlations between vertex displacements do not invalidate the
bound. Any nonnegative convex combination with weights summing to one has the
same property.

Weights outside \([0,1]\), nonfinite weights, and invalid parent identities are
not repaired by clipping. Their provenance is invalid and cannot authorize the
audit's retained witness. In floating-point arithmetic, evaluating the same
affine combination in different orders can give slightly different coordinates;
the capture records this reconstruction residual for the numerical checks in
section 9.

## 5. An envelope for the actual nested local-spacing statistic

### 5.1 Individual ranked distances are stable; the nested statistic is different

For each fixed pair of identities,

\[
\left|\|p_i^*-p_j^*\|_2-\|\widehat p_i-\widehat p_j\|_2\right|\le2U.
\tag{6}
\]

If corresponding entries of two finite lists differ by at most \(2U\), each
ranked value differs by at most \(2U\): at least \(k\) observed entries are
no larger than the observed \(k\)-th value, so their corresponding values are
no larger than that value plus \(2U\), and the reverse inequality follows by
interchanging the lists. The identities occupying a rank need not be fixed.

Let \(\widehat d_{i,k}\) be the observed distance to the \(k\)-th *other*
point and set \(\widehat q_i=\widehat d_{i,2}\). The base implementation uses

\[
\widehat s_i^{\rm base}
=\operatorname{median}\{\widehat q_j:j\in\widehat N_i\},
\]

where \(\widehat N_i\) consists of the seed and its nearest
\(\min(3,n-1)\) other points. Although every fixed identity's \(q_i\) obeys a
\(2U\) bound, the outer set \(N_i\) can change. The nested statistic does not
inherit a \(2U\) bound.

### 5.2 A concrete counterexample used in the tests

Take these six observed points, with the first as seed:

\[
(0,0,0),\ (0.8,0,0),\ (0,0.9,0),\ (1,0,0),\
(-1.000001,0,0),\ (1.01,0,0).
\]

Move only the fifth point to \((-0.999999,0,0)\), so \(U=2\times10^{-6}\).
The outer-neighbor set switches from indices \([0,1,2,3]\) to \([0,1,2,4]\).
The resulting base spacing changes from \(0.555\) to approximately
\(1.05207972894\), far more than \(2U\). There are fewer than nine points,
so `ChordProbe` calibration does not intervene. This is a counterexample for
the actual base statistic, not an artificial replacement statistic.

### 5.3 A superset of every possible outer-neighbor set

Let \(k=\min(3,n-1)\), \(\widehat R_i=\widehat d_{i,k}\), and

\[
C_i(U)=\{j\ne i:\|\widehat p_j-\widehat p_i\|_2
\le\widehat R_i+4U\}.
\tag{7}
\]

If \(j\) is an actual outer neighbor in an admissible set, then

\[
\|\widehat p_j-\widehat p_i\|_2
\le\|p_j^*-p_i^*\|_2+2U
\le d_{i,k}^*+2U
\le\widehat R_i+4U.
\]

Thus every possible choice of the \(k\) other outer neighbors is contained in
\(C_i(U)\), including choices made by distance ties.

For each identity define

\[
L_j=\max(0,\widehat q_j-2U),\qquad H_j=\widehat q_j+2U.
\]

Take the \(k\) smallest \(L_j\) over \(j\in C_i(U)\), and the \(k\) largest
\(H_j\) over the same set. Let these lists be \(L_{i,\min}\) and
\(H_{i,\max}\), respectively. A valid envelope is

\[
\boxed{
s_{i,L}^{\rm base}
=\operatorname{median}(L_i,L_{i,\min})
\le s_i^{\rm base,*}
\le\operatorname{median}(H_i,H_{i,\max})
=s_{i,H}^{\rm base}.}
\tag{8}
\]

The proof uses monotonicity of the median in its arguments. Among all subsets of
\(k\) entries, the smallest \(k\) lower bounds minimize each ranked lower
bound, and the largest \(k\) upper bounds maximize each ranked upper bound.
The seed is always included separately. Ignoring correlations between different
pitch values may loosen (8), but cannot invalidate it.

### 5.4 Covering the near-coincident-packet calibration

For \(n\ge9\), `ChordProbe._calibrate` examines the seed and eight nearest other
points. A distance is called small when it is at most \(0.23d_{i,8}\).
Calibration requires at least three small entries, a separation condition between
the small and outer entries, and

\[
s_i^{\rm base}<0.40\,\mathrm{first}_i.
\]

When calibration occurs, its replacement \(\mathrm{first}_i\) is therefore
larger than the base spacing and no larger than \(d_{i,8}\). Consequently

\[
s_{i,L}=s_{i,L}^{\rm base},\qquad
s_{i,H}=\max(s_{i,H}^{\rm base},\widehat d_{i,8}+2U)
\tag{9}
\]

is valid without predicting the calibration branch.

A useful sufficient condition to exclude that branch is

\[
\max(0,\widehat d_{i,2}-2U)
>0.23(\widehat d_{i,8}+2U).
\tag{10}
\]

Under (10), the actual second-other distance is greater than the actual small
threshold. At most the seed and one other point can be small, so the required
count of three is impossible. Then \(s_{i,H}=s_{i,H}^{\rm base}\) suffices.
For \(n<9\), calibration is absent. The implementation uses (9) only where
(10) does not exclude calibration; it makes no stronger claim about the other
branch conditions.

At \(U=0\), the implementation explicitly returns the exact observed calibrated
spacing as both bounds. Its input must use the production model's actual unique
point order to reproduce choices among tied neighbors.

### 5.5 Point-population stability is a separate prerequisite

The preceding bounds concern a fixed population of corresponding identities.
Waveguide applies `np.unique` before constructing its spatial graph. The
sufficient condition

\[
\boxed{\min_{i\ne j}\|\widehat p_i-\widehat p_j\|_2>2U}
\tag{11}
\]

prevents any two corresponding points from coinciding under the full error
model. If (11) fails, an allowed motion can bring a pair together, changing the
population seen after deduplication. The experiment marks this situation as
possible point coalescence and abstains. Fixed-population envelopes may still be
computed for diagnostics, but are not then described as bounds on the deduplicated
pipeline. Clean duplicate inputs are removed before establishing experimental
identities; perturbation never creates new identities by splitting duplicates.

## 6. Three separate local acceptance margins

Let \(s_{i,L}\le s_i^*\le s_{i,H}\) be the calibrated envelope for the captured
seed, \(\widehat r\) the observed tetrahedron's inradius, and
\(\widehat c\) its observed incenter. All candidate identities, endpoint
weights, and query locations in this section are frozen from one observed run.

### 6.1 Inradius relative to local sampling scale

A sufficient strict margin for the existing radius-to-scale condition is

\[
\boxed{\widehat r-U>1.18\times0.94\,s_{i,H}.}
\tag{12}
\]

Equation (3) and the scale upper bound imply that the corresponding tetrahedron's
inradius is greater than \(1.18\times0.94\,s_i^*\) for every allowed perturbation.
This retains the nominal coefficients and makes no claim that \(0.94s_i\) is a
measurement-error bound.

### 6.2 Keeping the original 28 queries inside every corresponding hull

The production stencil has 28 observed world-coordinate query positions
\(z_\ell\). In exact arithmetic, their distance from \(\widehat c\) is
\(0.96\widehat r\). The experiment keeps those positions fixed and requires

\[
\boxed{\max_\ell\|z_\ell-\widehat c\|_2+U<\widehat r.}
\tag{13}
\]

By (2), every query then lies in every corresponding hull. For the ideal
stencil, (13) is \(0.96\widehat r+U<\widehat r\), equivalently
\(U<0.04\widehat r\). This is deliberately restrictive. The experiment does
not move a query inward or replace its support merely to obtain a pass.

The implementation uses the actual captured query radii rather than assuming
their floating-point norm is exactly \(0.96\widehat r\). It does not claim
that a freshly recomputed perturbed incenter or frame is close to the observed
one.

### 6.3 Preserving finite support distances

For a fixed query \(z_\ell\), let
\(\widehat d_\ell=\min_j\|z_\ell-\widehat p_j\|_2\). Choose one observed
nearest identity \(j\). Even if it is no longer nearest after perturbation,

\[
\operatorname{dist}(z_\ell,P^*)
\le\|z_\ell-p_j^*\|_2
\le\widehat d_\ell+U.
\]

A sufficient strict support margin is therefore

\[
\boxed{\max_\ell\widehat d_\ell+U<0.94\,s_{i,L}.}
\tag{14}
\]

The scale **lower** bound is required in (14), while the **upper** bound is
required in (12). Using an upper bound for the support tolerance would make
support easier to obtain and would not prove the intended inequality for every
admissible local scale.

The single \(U\) in (14) is correct because the queries stay at fixed world
coordinates. If queries instead moved by up to \(U\), the triangle bound for
query-to-point distance would be \(\widehat d_\ell+2U\). That is a different
query model and is not silently substituted here.

The conjunction of (12)--(14), valid provenance, and population stability proves
only a radius margin plus these finite support statements. It does not prove that
all interior locations are supported, that the hull contains a physical solid,
or that the supporting points belong to one object.

## 7. Corresponding-point coverage uses another subtraction of U

A diagnostic may ask which observed point identities remain geometrically inside
the common ball. The point itself can move by \(U\), in addition to the first
\(U\) lost when shrinking the observed ball. Thus

\[
\|\widehat p_j-\widehat c\|_2<\widehat r-2U
\quad\Longrightarrow\quad
\|p_j^*-\widehat c\|_2<\widehat r-U
\quad\Longrightarrow\quad p_j^*\in K^*.
\tag{15}
\]

The observed coverage radius is therefore \(\widehat r-2U\), not
\(\widehat r-U\). If it is nonpositive, the strict coverage set is empty.
Taking the union over retained witnesses preserves the same conditional
containment statement for each covered identity.

Equation (15) is a geometric coverage diagnostic. It does not authorize the
algorithm to change that point's physical object label or dimension. A nearby
sheet or an outlier may lie inside a convex hull of points from another structure;
being inside a hull does not resolve that ambiguity.

## 8. What the capture and comparisons do, and what they do not prove

`InballCapture` observes the existing production functions without changing their
return values or diagnostics. It records every candidate passed to the actual
`inball_test`, after the existing chord, determinant, radial, and bulk tests.
The later audit retains only candidates that the original inball invocation
actually tested and whose original support oracle passed. The independent
KD-tree evaluation of all candidates is recorded separately; it cannot promote
an untested candidate into this nominal-pass set.

For one fixed observed fit, increasing the declared budget expands the possible
neighbor set, weakens the scale lower bound, enlarges its upper bound, shrinks the
common ball, and tightens the fixed-query support condition. The acceptance masks
can only lose candidates. This monotonicity is about that fixed observed fit.
Fresh fits on different noisy inputs may choose different seeds, paths, graphs,
tetrahedra, channels, and point labels.

Reconstructing the known synthetic clean counterpart with the saved parent IDs
and weights can detect an implementation error or a violated model condition.
Repeated random perturbation checks can find counterexamples. Neither finite
check proves a universal bound; the universal statements are the exact-arithmetic
derivations above, within their stated assumptions.

An unknown budget produces abstention, not a numerical estimate manufactured
from spacing. When a local test abstains, the original observation remains in the
input. Abstention is not a declaration that the observation is noise.

## 9. Numerical implementation boundary

The current audit uses a coordinate-scale float64 margin, rejects invalid frozen
provenance, checks affine reconstruction residuals, and requires strictly positive
margins. `spacing_envelope` rounds the candidate search radius outward and
explicitly includes the originally selected neighbors to avoid dropping a boundary
neighbor solely because two distance routines round differently.

These measures reduce ordinary numerical boundary sensitivity. They do not bound
every floating-point operation, prove the accuracy of a KD-tree query or an
eigendecomposition, or constitute verified interval arithmetic. In particular,
accepting a reconstruction residual below an engineering guard is not the same as
a formal outward-rounded proof that the stored float64 vertices satisfy (5).
The exact statements and the empirical float64 implementation must be reported
separately.

No conclusion in this note certifies all production labels. The current production
fit includes other adaptive decisions and eventual nearest-label completion;
neither is covered by the frozen-witness argument. A future physical ownership
certificate needs additional assumptions and evidence that distinguish the
candidate object from lower-dimensional structures and contamination.

## 10. A tighter but still conservative nested-spacing envelope

The original envelope includes every identity in C_i(U) and allows any size-k subset of that set to be the outer-neighbor set. This is safe but can be loose because some subsets cannot be the k nearest neighbors even under the allowed distance intervals.

For each other point j, the seed-to-point distance obeys

\[
L_{ij}=\max(0,\widehat d_{ij}-2U)\le d_{ij}^{*}
\le H_{ij}=\widehat d_{ij}+2U.
\]

Let C_i(U) be the possible-neighbor superset from equation (7), and let S be a candidate subset of size k=min(3,n-1). If S is the actual k-nearest-neighbor set, then every selected distance is no larger than every nonselected distance. Necessarily

\[
\boxed{\max_{j\in S}L_{ij}\le\min_{\ell\in C_i(U)\setminus S}H_{i\ell}.}
\tag{15}
\]

Points outside C_i(U) cannot be selected: their observed distance exceeds R_hat+4U, so their upper interval endpoint exceeds R_hat+6U. Every selected neighbor's lower endpoint is at most R_hat+2U. Thus an outside point cannot be the minimum nonselected upper endpoint in equation (15), and it does not tighten the feasibility test.

Define F_i(U) as all size-k subsets of C_i(U) satisfying (15). Every realizable perturbed neighbor set is in F_i(U). For each point j, retain the safe second-neighbor interval L_j=max(0,d_hat_{j,2}-2U), H_j=d_hat_{j,2}+2U. Then a tighter safe nested-median envelope is

\[
s_{i,L}^{tight}=\min_{S\in F_i(U)}\operatorname{median}\bigl(L_i,\{L_j:j\in S\}\bigr),
\]
\[
s_{i,H}^{tight}=\max_{S\in F_i(U)}\operatorname{median}\bigl(H_i,\{H_j:j\in S\}\bigr).
\]

The proof is direct: the actual neighbor set belongs to F_i(U), and the median is coordinatewise monotone. The intervals L_j,H_j independently relax correlations between a point's seed distance and its own second-neighbor distance, so this remains an outer bound rather than an exact joint optimizer. Since F_i(U) is a subset of all size-k subsets of C_i(U), the tightened lower bound cannot be smaller than the original lower bound, and the tightened upper bound cannot be larger than the original upper bound.

ChordProbe's near-coincident-packet calibration is handled as before: the lower bound remains the base-spacing lower bound; when calibration cannot be excluded, the upper bound is max(base upper, d_hat_{i,8}+2U). If the possible-neighbor superset contains more than 24 candidates, the implementation falls back to the original wider bound to cap combinatorial cost. Numerical interval crossing also falls back to the wider bound.

This tightening is accepted only if tests confirm: (i) containment within the original proven envelope, (ii) random bounded-perturbation coverage, (iii) the explicit neighbor-switch counterexample, and (iv) monotonicity as U increases. It does not change production spacing or classification.