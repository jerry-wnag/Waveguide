# CAD contact jitter and observation-error audits

These paired experiments use the FreeCAD assembly and the frozen Waveguide v1.0.0 commit `d9c8900c7872a5870e236983bc48337bdcf7dc74`. The conditional scale retry and the observation-error guard are opt-in research configurations. [Frozen source](https://github.com/jerry-wnag/Waveguide/tree/d9c8900c7872a5870e236983bc48337bdcf7dc74)

| Archive | Contents |
| --- | --- |
| [Waveguide_CAD_Jitter_Audit.zip](Waveguide_CAD_Jitter_Audit.zip) | Jitter sweep, comparison runs, failed-candidate replays, CAD samples and input manifests, raw CSV results, and vector figure |
| [Waveguide_Observation_Noise_Audit.zip](Waveguide_Observation_Noise_Audit.zip) | Observation-error guard, input manifests, matched comparison runs, raw CSV results, and execution logs |

Extract each archive into its own directory and follow its `README_CN.md`. These guides include the dependencies, source revision, and benchmark commands. Both archives include the reproduction scripts.

## CAD coordinate jitter

The experiment varies coordinate jitter with the same assembly, point ordering, and matched fitting seeds. The conditional retry adds the `5.775h` query scale when all checked volume candidates were rejected and the first pass created no volume channel. It retains the existing occupancy and inball checks.

| Original 12 contacts, mixing 0% and 8% jitter | Mean instance ARI | Base 3D recall | Rod and base share the dominant label |
| --- | ---: | ---: | ---: |
| Frozen Waveguide v1.0.0 | 0.9445 | 82.60% | 0/12 |
| Conditional scale retry | 0.9851 | 99.10% | 0/12 |
| HDBSCAN | 0.9506 | — | 12/12 |

Across 84 jitter-sweep inputs and 36 additional validation inputs from this assembly, the conditional retry had higher paired ARI than HDBSCAN on all 120 inputs, with 0/120 rod–base dominant-label merges.

## Conservative observation-error budget

The guard keeps the occupancy tolerance at `0.94h` and uses the same conditional scale retry at each budget. Under the shared local-convex-body witness assumption, it requires a positive lower bound `lambda * cos(delta) - e_max - eta_hat`, using the measured maximum nearest-witness residual `e_max` and the assumed observation-error bound `eta_hat`.

On 12 matched inputs at 8% jitter, observation budgets of 0.32, 0.48, and 0.64 mm each gave mean ARI 0.9847 and base 3D recall 99.07%. On the 24% jitter validation inputs, raising the budget from 0.96 to 1.44 mm reduced base recall from 99.15% to 33.08%. The inputs and witnesses are held fixed when interpreting the error budget’s effect on the certificate.

## Archive SHA-256

- `Waveguide_CAD_Jitter_Audit.zip` `7c561bf62da4c3f77fb6189c78791d63371bb91e5aef651bc4a92f2ec667671d`
- `Waveguide_Observation_Noise_Audit.zip` `0fbc0570154ecfb68e8f9bc4a5581c4e2ca4c394e25b3190b467bf5c896317de`
