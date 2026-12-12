# Waveguide parameter sensitivity

Both experiments use the [frozen implementation](https://github.com/jerry-wnag/Waveguide/tree/62be5d989e3d39d7dfb66fef8896d19f55ea1706). The archives include replay scripts, parameter draws, per-point predictions and scoring tables. Extract each archive in its own directory and follow the enclosed README. Verify downloaded files with `sha256sum -c SHA256SUMS` from this directory.

## Joint perturbations

[Full experiment archive](joint/WG_joint_evidence.zip) · [Workbook](joint/WG_joint.xlsx) · [Distributions](joint/summary.csv) · [Baseline comparisons](joint/wins.csv) · [Parameter draws](joint/parameters.csv) · [Per-input results](joint/scores.csv)

For each engine, 40 configurations were sampled independently at each relative range. Native varies five settings and portable HD varies six. The local neighbor count is rounded to the nearest integer. Each configuration uses the same inputs and seeds as its default. There are 1,800 perturbed fits, 15 default fits and 78 baseline fits. The six FreeCAD inputs are transformations of one assembly. The three 50D inputs are noisy dynamics simulations with 30% clutter.

Each entry below is the median across configurations of the group mean ARI / 1D instance IoU. The default column uses a single frozen configuration. HD uses foreground ARI.

| Group | Default | ±5% | ±10% | ±20% |
|---|---|---|---|---|
| Six synthetic validation inputs | 0.9994 / 0.9893 | 0.9994 / 0.9893 | 0.9990 / 0.9551 | 0.9993 / 0.9690 |
| Six FreeCAD contact trials | 0.9156 / 0.9482 | 0.9856 / 0.9482 | 0.9855 / 0.9466 | 0.9855 / 0.8722 |
| Three 50D seeds | 0.9452 / 0.9891 | 0.9452 / 0.9891 | 0.9452 / 0.9891 | 0.9515 / 0.9891 |

The lowest four FreeCAD configuration means at ±20% average 0.7424 ARI. On this assembly, SMCE obtains 0.9741 rod IoU and 0.2013 ARI, while HDBSCAN obtains 0.0288 rod IoU and 0.9508 ARI. See [paired scores](joint/comparison.csv) and [simultaneous wins](joint/joint_wins.csv). Each win rate describes the specified draws on these inputs. The two-objective [non-dominance check](joint/pareto.csv) compares against individual fixed baselines only.

## Initial sweep

[Full pilot archive](pilot/WG_sensitivity.zip) · [Configuration means](pilot/means.csv) · [Paired scores](pilot/paired.csv) · [FreeCAD components](pilot/cad_detail.csv)

The 516 records cover one-at-a-time changes, exploratory local sweeps, default fits and 12 joint configurations per engine. The pilot uses different perturbation intervals. Keep its results separate from the larger joint experiment.
