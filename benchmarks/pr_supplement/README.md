# Waveguide paper supplement and replay archives

Companion material for *Waveguide Clustering of Mixed-Dimensional Point Clouds*. The native experiments use the fixed `v1.0.0` revision `d9c8900c7872a5870e236983bc48337bdcf7dc74`. [Frozen source](https://github.com/jerry-wnag/Waveguide/tree/d9c8900c7872a5870e236983bc48337bdcf7dc74)

| File | Contents |
| --- | --- |
| [Waveguide_PR_Supplement.pdf](Waveguide_PR_Supplement.pdf) | Figure S1 and Tables S1–S3, covering the five-objective ABC comparison, cumulative native volume checks, and matched annular-graph replay |
| [Waveguide_Innovation_Audit.zip](Waveguide_Innovation_Audit.zip) | Matched input arrays, native interventions, independent C++/Python annular-graph replay, 190 run records, and a separate runner for the authors’ MATLAB code |
| [Waveguide_Plugin_Trial.zip](Waveguide_Plugin_Trial.zip) | The separate continuation study, its paired 20D/50D cases, regression records, and reproduction scripts |

Each archive includes its own run instructions and maps its inputs to the archived results. The paper reports the independently replayed annular-graph settings with the reference instance count. The MATLAB runner is provided for a separate reproduction.

The fixed-coordinate seed replays in Section 5.3 are recorded in `results/seed_sensitivity.csv` and the frozen rows of `results/volume_gates.csv`. [CAD perturbation audit](https://github.com/jerry-wnag/Waveguide/tree/audit/cad-jitter-noise/benchmarks/cad_jitter_noise)

## Reproduce the paper

[Reproduction code and commands](reproduce/) cover the extended ABC comparison,
the paired FreeCAD failure replay, native and portable operator interventions,
serial timings, the coarse-proxy comparison, and manuscript tables and vector
figures.

## SHA-256

- `Waveguide_Innovation_Audit.zip` `75862ac0d76fe3e755b5e00a794e4943ec2019bdfb1443c6f00ca4be7ee93635`
- `Waveguide_Plugin_Trial.zip` `89ebc2466cc1f95129112b4b03e9376f7fd840b48a5219603f3e703a826c2691`
- `Waveguide_PR_Supplement.pdf` `896d95dc1f0ef54f71d4f8e90523a55ed96cff1c4a9218638bfdb2bb984d36ce`
